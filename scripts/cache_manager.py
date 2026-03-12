#!/usr/bin/env python3
"""
Parquet Cache Manager for /dev/shm
自动管理parquet文件在共享内存中的缓存，避免CephFS并发读取问题
"""

import os
import shutil
import time
import psutil
import logging
from pathlib import Path
from typing import List, Optional
import subprocess

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class CacheManager:
    """管理parquet文件在/dev/shm中的缓存"""

    def __init__(
        self,
        shm_base_dir: str = "/dev/shm/uav_parquet_cache",
        max_memory_gb: int = 400,
        wait_interval: int = 60,
    ):
        """
        Args:
            shm_base_dir: /dev/shm中的缓存基础目录
            max_memory_gb: 最大允许的总内存使用（GB）
            wait_interval: 内存不足时的等待间隔（秒）
        """
        self.shm_base_dir = Path(shm_base_dir)
        self.max_memory_gb = max_memory_gb
        self.wait_interval = wait_interval

    def get_memory_usage_gb(self) -> float:
        """获取当前系统内存使用（GB）"""
        mem = psutil.virtual_memory()
        used_gb = mem.used / (1024 ** 3)
        return used_gb

    def get_shm_usage_gb(self) -> float:
        """获取/dev/shm使用量（GB）"""
        try:
            result = subprocess.run(
                ["df", "-BG", "/dev/shm"],
                capture_output=True,
                text=True,
                check=True
            )
            lines = result.stdout.strip().split('\n')
            if len(lines) >= 2:
                parts = lines[1].split()
                used_str = parts[2].rstrip('G')
                return float(used_str)
        except Exception as e:
            logger.warning(f"Failed to get /dev/shm usage: {e}")
        return 0.0

    def get_shm_available_gb(self) -> float:
        """获取/dev/shm可用空间（GB）"""
        try:
            result = subprocess.run(
                ["df", "-BG", "/dev/shm"],
                capture_output=True,
                text=True,
                check=True
            )
            lines = result.stdout.strip().split('\n')
            if len(lines) >= 2:
                parts = lines[1].split()
                avail_str = parts[3].rstrip('G')
                return float(avail_str)
        except Exception as e:
            logger.warning(f"Failed to get /dev/shm available: {e}")
        return 0.0

    def get_directory_size_gb(self, path: Path) -> float:
        """获取目录大小（GB）"""
        total_size = 0
        for dirpath, dirnames, filenames in os.walk(path):
            for filename in filenames:
                filepath = os.path.join(dirpath, filename)
                if os.path.exists(filepath):
                    total_size += os.path.getsize(filepath)
        return total_size / (1024 ** 3)

    def wait_for_memory_available(self, required_gb: float):
        """等待直到有足够的内存可用"""
        while True:
            mem = psutil.virtual_memory()
            available_gb = mem.available / (1024 ** 3)
            used_gb = mem.used / (1024 ** 3)

            if available_gb >= required_gb:
                logger.info(f"Memory available: {available_gb:.1f}GB >= {required_gb:.1f}GB required (used: {used_gb:.1f}GB)")
                break

            logger.warning(
                f"Insufficient memory: {available_gb:.1f}GB available < {required_gb:.1f}GB required "
                f"(used: {used_gb:.1f}GB). Waiting {self.wait_interval}s..."
            )
            time.sleep(self.wait_interval)

    def copy_to_shm(
        self,
        source_dir: str,
        cache_name: str,
        file_patterns: Optional[List[str]] = None,
        file_list: Optional[List[str]] = None
    ) -> Path:
        """
        将parquet文件复制到/dev/shm

        Args:
            source_dir: 源目录（CephFS）
            cache_name: 缓存名称（用于创建子目录）
            file_patterns: 文件模式列表（如 ["*.parquet"]），None表示复制所有文件
            file_list: 指定要复制的文件名列表（优先级高于file_patterns）

        Returns:
            缓存目录路径
        """
        source_path = Path(source_dir)
        if not source_path.exists():
            raise FileNotFoundError(f"Source directory not found: {source_dir}")

        # 创建缓存目录
        cache_dir = self.shm_base_dir / cache_name
        cache_dir.mkdir(parents=True, exist_ok=True)

        # 获取需要复制的文件列表
        if file_list is not None:
            # 使用指定的文件列表
            files_to_copy = [source_path / f for f in file_list if (source_path / f).exists()]
            if len(files_to_copy) != len(file_list):
                missing = set(file_list) - set(f.name for f in files_to_copy)
                logger.warning(f"Some files not found: {missing}")
        elif file_patterns is None:
            files_to_copy = list(source_path.rglob("*"))
            files_to_copy = [f for f in files_to_copy if f.is_file()]
        else:
            files_to_copy = []
            for pattern in file_patterns:
                files_to_copy.extend(source_path.rglob(pattern))

        if not files_to_copy:
            logger.warning(f"No files found in {source_dir} matching patterns {file_patterns}")
            return cache_dir

        # 计算总大小
        total_size_gb = sum(f.stat().st_size for f in files_to_copy) / (1024 ** 3)
        logger.info(f"Found {len(files_to_copy)} files, total size: {total_size_gb:.2f}GB")

        # 检查/dev/shm可用空间
        shm_available = self.get_shm_available_gb()
        if shm_available < total_size_gb:
            raise RuntimeError(
                f"Insufficient /dev/shm space: {shm_available:.1f}GB available, "
                f"{total_size_gb:.1f}GB required"
            )

        # 等待内存可用
        self.wait_for_memory_available(total_size_gb + 10)  # 额外10GB缓冲

        # 复制文件
        logger.info(f"Copying {len(files_to_copy)} files to {cache_dir}...")
        start_time = time.time()

        for i, src_file in enumerate(files_to_copy, 1):
            # 保持相对路径结构
            rel_path = src_file.relative_to(source_path)
            dst_file = cache_dir / rel_path
            dst_file.parent.mkdir(parents=True, exist_ok=True)

            # 复制文件
            shutil.copy2(src_file, dst_file)

            if i % 10 == 0 or i == len(files_to_copy):
                elapsed = time.time() - start_time
                speed = (i / elapsed) if elapsed > 0 else 0
                logger.info(f"Progress: {i}/{len(files_to_copy)} files ({speed:.1f} files/s)")

        elapsed = time.time() - start_time
        logger.info(f"Copy completed in {elapsed:.1f}s ({total_size_gb/elapsed:.2f} GB/s)")

        # 验证缓存大小
        cached_size = self.get_directory_size_gb(cache_dir)
        logger.info(f"Cache created: {cache_dir} ({cached_size:.2f}GB)")

        return cache_dir

    def cleanup_cache(self, cache_name: str):
        """清理指定的缓存"""
        cache_dir = self.shm_base_dir / cache_name
        if cache_dir.exists():
            size_gb = self.get_directory_size_gb(cache_dir)
            logger.info(f"Cleaning up cache: {cache_dir} ({size_gb:.2f}GB)")
            shutil.rmtree(cache_dir)
            logger.info(f"Cache cleaned up successfully")
        else:
            logger.warning(f"Cache not found: {cache_dir}")

    def cleanup_all_caches(self):
        """清理所有缓存"""
        if self.shm_base_dir.exists():
            size_gb = self.get_directory_size_gb(self.shm_base_dir)
            logger.info(f"Cleaning up all caches: {self.shm_base_dir} ({size_gb:.2f}GB)")
            shutil.rmtree(self.shm_base_dir)
            logger.info(f"All caches cleaned up successfully")

    def list_caches(self) -> List[dict]:
        """列出所有缓存"""
        if not self.shm_base_dir.exists():
            return []

        caches = []
        for cache_dir in self.shm_base_dir.iterdir():
            if cache_dir.is_dir():
                size_gb = self.get_directory_size_gb(cache_dir)
                caches.append({
                    "name": cache_dir.name,
                    "path": str(cache_dir),
                    "size_gb": size_gb
                })
        return caches


class CacheContext:
    """缓存上下文管理器，自动管理缓存生命周期"""

    def __init__(
        self,
        source_dir: str,
        cache_name: str,
        file_patterns: Optional[List[str]] = None,
        file_list: Optional[List[str]] = None,
        max_memory_gb: int = 400,
        auto_cleanup: bool = True
    ):
        """
        Args:
            source_dir: 源目录（CephFS）
            cache_name: 缓存名称
            file_patterns: 文件模式列表
            file_list: 指定要复制的文件名列表（优先级高于file_patterns）
            max_memory_gb: 最大内存使用
            auto_cleanup: 是否自动清理缓存
        """
        self.source_dir = source_dir
        self.cache_name = cache_name
        self.file_patterns = file_patterns
        self.file_list = file_list
        self.max_memory_gb = max_memory_gb
        self.auto_cleanup = auto_cleanup
        self.cache_manager = CacheManager(max_memory_gb=max_memory_gb)
        self.cache_dir = None

    def __enter__(self) -> Path:
        """进入上下文，创建缓存"""
        logger.info(f"Creating cache for {self.source_dir}")
        self.cache_dir = self.cache_manager.copy_to_shm(
            self.source_dir,
            self.cache_name,
            self.file_patterns,
            self.file_list
        )
        return self.cache_dir

    def __exit__(self, exc_type, exc_val, exc_tb):
        """退出上下文，清理缓存"""
        if self.auto_cleanup and self.cache_dir:
            logger.info(f"Auto-cleaning cache: {self.cache_name}")
            self.cache_manager.cleanup_cache(self.cache_name)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Parquet Cache Manager")
    parser.add_argument("command", choices=["copy", "cleanup", "list", "test"])
    parser.add_argument("--source", help="Source directory (for copy)")
    parser.add_argument("--cache-name", help="Cache name")
    parser.add_argument("--max-memory", type=int, default=400, help="Max memory GB")

    args = parser.parse_args()

    manager = CacheManager(max_memory_gb=args.max_memory)

    if args.command == "copy":
        if not args.source or not args.cache_name:
            parser.error("--source and --cache-name required for copy")
        cache_dir = manager.copy_to_shm(
            args.source,
            args.cache_name,
            file_patterns=["*.parquet"]
        )
        print(f"Cache created: {cache_dir}")

    elif args.command == "cleanup":
        if args.cache_name:
            manager.cleanup_cache(args.cache_name)
        else:
            manager.cleanup_all_caches()

    elif args.command == "list":
        caches = manager.list_caches()
        if caches:
            print(f"Found {len(caches)} caches:")
            for cache in caches:
                print(f"  - {cache['name']}: {cache['size_gb']:.2f}GB at {cache['path']}")
        else:
            print("No caches found")

    elif args.command == "test":
        print(f"Memory usage: {manager.get_memory_usage_gb():.1f}GB")
        print(f"/dev/shm usage: {manager.get_shm_usage_gb():.1f}GB")
        print(f"/dev/shm available: {manager.get_shm_available_gb():.1f}GB")

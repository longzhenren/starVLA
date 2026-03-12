#!/usr/bin/env python3
"""
分片训练脚本
使用数据集分片进行训练，每次只加载一个分片到/dev/shm
"""

import os
import sys
import json
import argparse
import logging
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))
from cache_manager import CacheContext
from train_with_cache import TrainingLauncher

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_shard_config(shard_id: str, shards_dir: str = "/root/starVLA/scripts/dataset_shards") -> dict:
    """加载分片配置"""
    config_file = Path(shards_dir) / f"{shard_id}.json"

    if not config_file.exists():
        raise FileNotFoundError(f"Shard config not found: {config_file}")

    with open(config_file, 'r') as f:
        config = json.load(f)

    logger.info(f"Loaded shard config: {shard_id}")
    logger.info(f"  Files: {config['num_files']}")
    logger.info(f"  Size: {config['total_size_gb']:.2f}GB")

    return config


def train_shard(
    config_path: str,
    shard_id: str,
    shards_dir: str = "/root/starVLA/scripts/dataset_shards",
    max_memory_gb: int = 400,
    auto_cleanup: bool = True
):
    """训练指定的数据分片"""

    logger.info("=" * 80)
    logger.info(f"Training with Shard: {shard_id}")
    logger.info("=" * 80)

    # 加载分片配置
    shard_config = load_shard_config(shard_id, shards_dir)

    # 创建训练启动器
    launcher = TrainingLauncher(
        config_path=config_path,
        max_memory_gb=max_memory_gb,
        auto_cleanup=auto_cleanup
    )

    # 修改缓存名称，包含分片信息
    cache_name = f"{launcher.cache_name}_{shard_id}"

    logger.info(f"Cache name: {cache_name}")
    logger.info(f"Source data: {launcher.source_data_dir}")
    logger.info(f"Files to load: {shard_config['num_files']}")
    logger.info(f"Shard size: {shard_config['total_size_gb']:.2f}GB")

    # 使用缓存上下文管理器，只加载分片中的文件
    with CacheContext(
        source_dir=launcher.source_data_dir,
        cache_name=cache_name,
        file_list=shard_config['files'],  # 只加载分片中的文件
        max_memory_gb=max_memory_gb,
        auto_cleanup=auto_cleanup
    ) as cache_dir:

        # 创建修改后的配置文件
        modified_config_path = launcher.create_modified_config(cache_dir)

        try:
            # 运行训练
            exit_code = launcher.run_training(modified_config_path)

            if exit_code == 0:
                logger.info(f"✓ Shard {shard_id} training completed successfully")
            else:
                logger.error(f"✗ Shard {shard_id} training failed with exit code {exit_code}")

            return exit_code

        finally:
            # 清理临时配置文件
            if modified_config_path.exists():
                modified_config_path.unlink()
                logger.info(f"Cleaned up temporary config: {modified_config_path}")

    logger.info(f"Shard {shard_id} training finished")
    return 0


def main():
    parser = argparse.ArgumentParser(
        description="Train with a specific dataset shard"
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to experiment config file"
    )
    parser.add_argument(
        "--shard-id",
        required=True,
        help="Shard ID (e.g., shard_1_of_3)"
    )
    parser.add_argument(
        "--shards-dir",
        default="/root/starVLA/scripts/dataset_shards",
        help="Directory containing shard configs"
    )
    parser.add_argument(
        "--max-memory",
        type=int,
        default=400,
        help="Maximum memory usage in GB (default: 400)"
    )
    parser.add_argument(
        "--no-cleanup",
        action="store_true",
        help="Do not cleanup cache after training"
    )

    args = parser.parse_args()

    # 训练分片
    exit_code = train_shard(
        config_path=args.config,
        shard_id=args.shard_id,
        shards_dir=args.shards_dir,
        max_memory_gb=args.max_memory,
        auto_cleanup=not args.no_cleanup
    )

    sys.exit(exit_code)


if __name__ == "__main__":
    main()

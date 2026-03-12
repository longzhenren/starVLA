#!/usr/bin/env python3
"""
Training launcher with automatic cache management
使用缓存管理器自动预加载数据到/dev/shm并启动训练
"""

import os
import sys
import yaml
import subprocess
import logging
from pathlib import Path
from typing import Optional
import tempfile
import shutil

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))
from cache_manager import CacheContext, CacheManager

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class TrainingLauncher:
    """带缓存管理的训练启动器"""

    def __init__(
        self,
        config_path: str,
        max_memory_gb: int = 400,
        auto_cleanup: bool = True
    ):
        """
        Args:
            config_path: 实验配置文件路径
            max_memory_gb: 最大内存使用
            auto_cleanup: 训练完成后是否自动清理缓存
        """
        self.config_path = Path(config_path)
        self.max_memory_gb = max_memory_gb
        self.auto_cleanup = auto_cleanup

        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")

        # 加载配置
        with open(self.config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        # 提取数据路径（尝试多个可能的位置）
        self.source_data_dir = None

        # 优先级1: data.data_root_dir
        if 'data' in self.config and 'data_root_dir' in self.config['data']:
            self.source_data_dir = self.config['data']['data_root_dir']

        # 优先级2: datasets.vla_data.data_dir
        elif 'datasets' in self.config and 'vla_data' in self.config['datasets']:
            self.source_data_dir = self.config['datasets']['vla_data'].get('data_dir')

        # 优先级3: data.data_dir
        elif 'data' in self.config:
            self.source_data_dir = self.config['data'].get('data_dir')

        if not self.source_data_dir:
            raise ValueError(
                "Data directory not found in config. "
                "Expected one of: data.data_root_dir, datasets.vla_data.data_dir, data.data_dir"
            )

        # 生成缓存名称（基于实验名称）
        # 尝试多个可能的位置
        exp_name = None
        if 'experiment' in self.config and 'name' in self.config['experiment']:
            exp_name = self.config['experiment']['name']
        elif 'run_id' in self.config:
            exp_name = self.config['run_id']
        else:
            exp_name = self.config_path.stem

        self.cache_name = f"exp_{exp_name}"

        logger.info(f"Experiment: {exp_name}")
        logger.info(f"Source data: {self.source_data_dir}")
        logger.info(f"Cache name: {self.cache_name}")

    def create_modified_config(self, cache_dir: Path) -> Path:
        """创建修改后的配置文件（数据路径指向缓存）"""
        import copy
        # 深拷贝配置
        modified_config = copy.deepcopy(self.config)

        # 修改数据路径（更新所有可能的位置）
        if 'data' in modified_config:
            if 'data_root_dir' in modified_config['data']:
                modified_config['data']['data_root_dir'] = str(cache_dir)
            if 'data_dir' in modified_config['data']:
                modified_config['data']['data_dir'] = str(cache_dir)

        if 'datasets' in modified_config and 'vla_data' in modified_config['datasets']:
            modified_config['datasets']['vla_data']['data_dir'] = str(cache_dir)
            # 关闭streaming模式
            modified_config['datasets']['vla_data']['streaming'] = False

        # 保存到临时文件
        temp_config = tempfile.NamedTemporaryFile(
            mode='w',
            suffix='.yaml',
            delete=False,
            dir='/tmp'
        )
        yaml.dump(modified_config, temp_config, default_flow_style=False)
        temp_config.close()

        logger.info(f"Modified config saved to: {temp_config.name}")
        logger.info(f"  - data.data_dir: {cache_dir}")
        logger.info(f"  - data.streaming: False")

        return Path(temp_config.name)

    def run_training(self, config_path: Path) -> int:
        """运行训练"""
        # 构建训练命令
        cmd = [
            sys.executable,
            "-m", "starVLA.training.train_uav_vla_hydra",
            f"--config-path={config_path.parent}",
            f"--config-name={config_path.stem}"
        ]

        logger.info(f"Starting training: {' '.join(cmd)}")

        # 运行训练
        try:
            result = subprocess.run(
                cmd,
                cwd="/root/starVLA",
                check=True
            )
            return result.returncode
        except subprocess.CalledProcessError as e:
            logger.error(f"Training failed with exit code {e.returncode}")
            return e.returncode

    def launch(self) -> int:
        """启动训练（带缓存管理）"""
        logger.info("=" * 80)
        logger.info("Training Launcher with Cache Management")
        logger.info("=" * 80)

        # 使用缓存上下文管理器
        with CacheContext(
            source_dir=self.source_data_dir,
            cache_name=self.cache_name,
            file_patterns=["*.parquet"],
            max_memory_gb=self.max_memory_gb,
            auto_cleanup=self.auto_cleanup
        ) as cache_dir:

            # 创建修改后的配置文件
            modified_config_path = self.create_modified_config(cache_dir)

            try:
                # 运行训练
                exit_code = self.run_training(modified_config_path)

                if exit_code == 0:
                    logger.info("Training completed successfully")
                else:
                    logger.error(f"Training failed with exit code {exit_code}")

                return exit_code

            finally:
                # 清理临时配置文件
                if modified_config_path.exists():
                    modified_config_path.unlink()
                    logger.info(f"Cleaned up temporary config: {modified_config_path}")

        # 缓存会在退出上下文时自动清理（如果auto_cleanup=True）
        logger.info("Training launcher finished")
        return 0


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Training launcher with automatic cache management"
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to experiment config file"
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
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only setup cache, do not run training"
    )

    args = parser.parse_args()

    # 创建启动器
    launcher = TrainingLauncher(
        config_path=args.config,
        max_memory_gb=args.max_memory,
        auto_cleanup=not args.no_cleanup
    )

    if args.dry_run:
        logger.info("Dry run mode - setting up cache only")
        cache_manager = CacheManager(max_memory_gb=args.max_memory)
        cache_dir = cache_manager.copy_to_shm(
            launcher.source_data_dir,
            launcher.cache_name,
            file_patterns=["*.parquet"]
        )
        logger.info(f"Cache created at: {cache_dir}")
        logger.info("Dry run complete - cache NOT cleaned up")
        return 0

    # 启动训练
    exit_code = launcher.launch()
    sys.exit(exit_code)


if __name__ == "__main__":
    main()

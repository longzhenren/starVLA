#!/usr/bin/env python3
"""
分片训练脚本（无缓存版本）
直接从CephFS读取分片数据，不使用/dev/shm缓存
适用于多GPU并行训练场景
"""

import os
import sys
import json
import argparse
import logging
import subprocess
from pathlib import Path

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


def create_shard_symlink_dir(shard_config: dict, source_dir: str, target_base: str) -> Path:
    """
    为分片创建符号链接目录
    只包含该分片的文件
    """
    shard_id = shard_config['shard_id']
    target_dir = Path(target_base) / shard_id

    # 清理旧的符号链接目录
    if target_dir.exists():
        import shutil
        shutil.rmtree(target_dir)

    target_dir.mkdir(parents=True, exist_ok=True)

    # 创建符号链接
    source_path = Path(source_dir)
    for filename in shard_config['files']:
        src_file = source_path / filename
        dst_file = target_dir / filename

        if src_file.exists():
            dst_file.symlink_to(src_file)
        else:
            logger.warning(f"Source file not found: {src_file}")

    logger.info(f"Created symlink directory: {target_dir}")
    logger.info(f"  Linked {len(shard_config['files'])} files")

    return target_dir


def train_shard_no_cache(
    config_path: str,
    shard_id: str,
    shards_dir: str = "/root/starVLA/scripts/dataset_shards",
    symlink_base: str = "/tmp/uav_shard_links"
):
    """训练指定的数据分片（无缓存版本）"""

    logger.info("=" * 80)
    logger.info(f"Training with Shard (No Cache): {shard_id}")
    logger.info("=" * 80)

    # 加载分片配置
    shard_config = load_shard_config(shard_id, shards_dir)

    # 读取训练配置
    import yaml
    with open(config_path, 'r') as f:
        train_config = yaml.safe_load(f)

    # 获取源数据目录
    source_data_dir = train_config.get('data', {}).get('data_root_dir') or \
                      train_config.get('datasets', {}).get('vla_data', {}).get('data_dir')

    if not source_data_dir:
        raise ValueError("Cannot find data directory in config")

    logger.info(f"Source data: {source_data_dir}")
    logger.info(f"Files to use: {shard_config['num_files']}")
    logger.info(f"Shard size: {shard_config['total_size_gb']:.2f}GB")

    # 创建符号链接目录
    shard_data_dir = create_shard_symlink_dir(shard_config, source_data_dir, symlink_base)

    # 创建修改后的配置文件
    modified_config = train_config.copy()

    # 更新数据目录为符号链接目录
    if 'data' in modified_config and 'data_root_dir' in modified_config['data']:
        modified_config['data']['data_root_dir'] = str(shard_data_dir)
    if 'datasets' in modified_config and 'vla_data' in modified_config['datasets']:
        modified_config['datasets']['vla_data']['data_dir'] = str(shard_data_dir)

    # 确保使用streaming模式
    if 'datasets' in modified_config and 'vla_data' in modified_config['datasets']:
        modified_config['datasets']['vla_data']['streaming'] = True

    # 保存修改后的配置
    config_stem = Path(config_path).stem
    modified_config_path = Path(f"/tmp/{config_stem}_{shard_id}.yaml")

    with open(modified_config_path, 'w') as f:
        yaml.dump(modified_config, f)

    logger.info(f"Modified config saved: {modified_config_path}")
    logger.info(f"Data directory: {shard_data_dir}")

    # 运行训练
    logger.info("Starting training...")
    python_path = "/root/miniconda3/envs/uav-vla-clean/bin/python"
    cmd = [
        python_path, "-m", "starVLA.training.train_uav_vla",
        "--config_yaml", str(modified_config_path)
    ]

    exit_code = subprocess.call(cmd)

    # 清理
    logger.info("Cleaning up symlink directory...")
    import shutil
    if shard_data_dir.exists():
        shutil.rmtree(shard_data_dir)

    if modified_config_path.exists():
        modified_config_path.unlink()

    if exit_code == 0:
        logger.info(f"✓ Shard {shard_id} training completed successfully")
    else:
        logger.error(f"✗ Shard {shard_id} training failed with exit code {exit_code}")

    return exit_code


def main():
    parser = argparse.ArgumentParser(
        description="Train with a specific dataset shard (no cache version)"
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to experiment config file"
    )
    parser.add_argument(
        "--shard-id",
        required=True,
        help="Shard ID (e.g., shard_1_of_4)"
    )
    parser.add_argument(
        "--shards-dir",
        default="/root/starVLA/scripts/dataset_shards",
        help="Directory containing shard configs"
    )
    parser.add_argument(
        "--symlink-base",
        default="/tmp/uav_shard_links",
        help="Base directory for symlink directories"
    )

    args = parser.parse_args()

    # 训练分片
    exit_code = train_shard_no_cache(
        config_path=args.config,
        shard_id=args.shard_id,
        shards_dir=args.shards_dir,
        symlink_base=args.symlink_base
    )

    sys.exit(exit_code)


if __name__ == "__main__":
    main()

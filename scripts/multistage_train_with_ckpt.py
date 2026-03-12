#!/usr/bin/env python3
"""
多段训练 + Checkpoint管理
每个分片独立训练，使用streaming=false，训练完后保存checkpoint
下一个分片从checkpoint恢复继续训练
"""

import os
import sys
import json
import time
import subprocess
import shutil
import logging
import hashlib
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 配置
PYTHON_PATH = "/root/miniconda3/envs/uav-vla-clean/bin/python"
SHARDS_DIR = "/root/starVLA/scripts/dataset_shards"
SHARED_DATA_DIR = "/dev/shm/uav_shard_data"
SOURCE_DATA_DIR = "/root/shared-nvme/zhangzhibo/uav-flow3/data/"
LOG_DIR = "/root/exp/multistage_training_logs"
CHECKPOINT_BASE_DIR = "/root/exp/multistage_checkpoints"

EXPERIMENTS = [
    {"name": "exp005", "config": "/root/starVLA/starVLA/config/training/experiment_matrix_2026/exp005.yaml", "gpu": 0},
    {"name": "exp006", "config": "/root/starVLA/starVLA/config/training/experiment_matrix_2026/exp006.yaml", "gpu": 1},
    {"name": "exp007", "config": "/root/starVLA/starVLA/config/training/experiment_matrix_2026/exp007.yaml", "gpu": 2},
    {"name": "exp008", "config": "/root/starVLA/starVLA/config/training/experiment_matrix_2026/exp008.yaml", "gpu": 3},
]

# 使用6个分片（每个约82GB，4个进程共享Arrow cache）
SHARDS = ["shard_1_of_6", "shard_2_of_6", "shard_3_of_6", "shard_4_of_6", "shard_5_of_6", "shard_6_of_6"]


def verify_file_integrity(file_path):
    """校验文件完整性"""
    if not file_path.exists():
        return False

    # 检查文件大小
    size = file_path.stat().st_size
    if size == 0:
        logger.error(f"File is empty: {file_path}")
        return False

    return True


def load_shard_config(shard_id):
    """加载分片配置"""
    config_file = Path(SHARDS_DIR) / f"{shard_id}.json"

    if not config_file.exists():
        logger.info(f"Creating 6 shards...")
        subprocess.run([
            "python", "scripts/create_dataset_shards.py",
            "--num-shards", "6", "--seed", "42"
        ], check=True)

    with open(config_file, 'r') as f:
        return json.load(f)


def copy_shard_with_verification(shard_id):
    """复制分片并校验完整性"""
    logger.info("=" * 80)
    logger.info(f"Copying and verifying {shard_id}")
    logger.info("=" * 80)

    shard_config = load_shard_config(shard_id)
    source_path = Path(SOURCE_DATA_DIR)
    shared_path = Path(SHARED_DATA_DIR)

    # 清理旧数据
    if shared_path.exists():
        logger.info("Cleaning old shard data...")
        shutil.rmtree(shared_path)

    shared_path.mkdir(parents=True, exist_ok=True)

    logger.info(f"Files to copy: {shard_config['num_files']}")
    logger.info(f"Total size: {shard_config['total_size_gb']:.2f}GB")

    start_time = time.time()
    copied = 0
    failed = []

    for filename in shard_config['files']:
        src_file = source_path / filename
        dst_file = shared_path / filename

        if not src_file.exists():
            logger.error(f"Source file not found: {filename}")
            failed.append(filename)
            continue

        # 复制文件
        shutil.copy2(src_file, dst_file)

        # 校验完整性
        if not verify_file_integrity(dst_file):
            logger.error(f"Integrity check failed: {filename}")
            failed.append(filename)
            dst_file.unlink()
            continue

        # 校验大小
        if src_file.stat().st_size != dst_file.stat().st_size:
            logger.error(f"Size mismatch: {filename}")
            failed.append(filename)
            dst_file.unlink()
            continue

        copied += 1

        if copied % 5 == 0:
            elapsed = time.time() - start_time
            speed = copied / elapsed if elapsed > 0 else 0
            logger.info(f"  Progress: {copied}/{shard_config['num_files']} files ({speed:.1f} files/s)")

    elapsed = time.time() - start_time
    logger.info(f"Copy completed in {elapsed:.1f}s")
    logger.info(f"Copied: {copied}, Failed: {len(failed)}")

    if failed:
        raise RuntimeError(f"Failed to copy {len(failed)} files: {failed}")

    logger.info("")


def create_modified_config(exp, stage_idx, checkpoint_path=None):
    """创建修改后的配置文件"""
    import yaml

    with open(exp['config'], 'r') as f:
        config = yaml.safe_load(f)

    # 修改数据目录为/dev/shm
    if 'data' in config:
        config['data']['data_root_dir'] = SHARED_DATA_DIR
    if 'datasets' in config and 'vla_data' in config['datasets']:
        config['datasets']['vla_data']['data_dir'] = SHARED_DATA_DIR
        config['datasets']['vla_data']['streaming'] = False  # 禁用streaming

    # 如果有checkpoint，设置resume
    if checkpoint_path and Path(checkpoint_path).exists():
        if 'trainer' not in config:
            config['trainer'] = {}
        config['trainer']['resume_from_checkpoint'] = str(checkpoint_path)
        logger.info(f"  Resume from: {checkpoint_path}")

    # 保存修改后的配置
    temp_config = Path(f"/tmp/{exp['name']}_stage{stage_idx}.yaml")
    with open(temp_config, 'w') as f:
        yaml.dump(config, f)

    return temp_config


def train_shard(exp, stage_idx, checkpoint_path=None):
    """训练单个分片"""
    log_file = Path(LOG_DIR) / f"{exp['name']}_stage{stage_idx}_{time.strftime('%Y%m%d_%H%M%S')}.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)

    # 创建修改后的配置
    temp_config = create_modified_config(exp, stage_idx, checkpoint_path)

    # 启动训练
    cmd = [
        PYTHON_PATH, "-m", "starVLA.training.train_uav_vla",
        "--config_yaml", str(temp_config)
    ]

    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(exp['gpu'])
    env['PYTHONPATH'] = '/root/starVLA'

    logger.info(f"Starting {exp['name']} on GPU {exp['gpu']}")
    logger.info(f"  Log: {log_file}")

    with open(log_file, 'w') as f:
        proc = subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)

    return proc, temp_config


def save_checkpoint(exp, stage_idx):
    """保存checkpoint"""
    # Checkpoint会自动保存到run_root_dir
    # 这里只需要记录checkpoint路径
    checkpoint_dir = Path(f"/root/shared-nvme/zhangzhibo/vla_ckpt/{exp['name']}/checkpoints")

    if checkpoint_dir.exists():
        # 找到最新的checkpoint
        checkpoints = list(checkpoint_dir.glob("checkpoint-*"))
        if checkpoints:
            latest_ckpt = max(checkpoints, key=lambda p: p.stat().st_mtime)
            logger.info(f"Latest checkpoint for {exp['name']}: {latest_ckpt}")
            return str(latest_ckpt)

    return None


def main():
    logger.info("=" * 80)
    logger.info("Multi-Stage Training with Checkpoint Management")
    logger.info("=" * 80)
    logger.info(f"Experiments: {len(EXPERIMENTS)}")
    logger.info(f"Stages: {len(SHARDS)}")
    logger.info(f"Data dir: {SHARED_DATA_DIR}")
    logger.info(f"Streaming: False (禁用)")
    logger.info("")

    for stage_idx, shard_id in enumerate(SHARDS, 1):
        logger.info("=" * 80)
        logger.info(f"STAGE {stage_idx}/{len(SHARDS)}: {shard_id}")
        logger.info("=" * 80)

        # 复制分片并校验
        copy_shard_with_verification(shard_id)

        # 启动所有实验
        all_procs = []
        all_configs = []

        logger.info("Starting all 4 experiments...")
        logger.info("")

        for exp in EXPERIMENTS:
            # 获取checkpoint路径（如果不是第一个阶段）
            checkpoint_path = None
            if stage_idx > 1:
                checkpoint_path = save_checkpoint(exp, stage_idx - 1)

            proc, config = train_shard(exp, stage_idx, checkpoint_path)
            all_procs.append((exp['name'], proc))
            all_configs.append(config)
            time.sleep(2)

        logger.info("All experiments started!")
        logger.info("")

        # 等待所有实验完成
        logger.info("Waiting for all experiments to complete...")
        failed_experiments = []
        for exp_name, proc in all_procs:
            proc.wait()
            if proc.returncode != 0:
                logger.error(f"✗ {exp_name} FAILED with exit code {proc.returncode}")
                failed_experiments.append(exp_name)
            else:
                logger.info(f"✓ {exp_name} completed successfully")

        # 如果有实验失败，停止整个流程
        if failed_experiments:
            raise RuntimeError(f"Stage {stage_idx} failed! Failed experiments: {failed_experiments}")

        # 清理临时配置
        for config in all_configs:
            if config.exists():
                config.unlink()

        logger.info(f"Stage {stage_idx} completed!")
        logger.info("")

    logger.info("=" * 80)
    logger.info("All stages completed!")
    logger.info("=" * 80)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("\nInterrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        sys.exit(1)

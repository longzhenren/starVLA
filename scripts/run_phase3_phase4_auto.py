#!/usr/bin/env python3
"""
自动化运行 Phase 3 和 Phase 4 所有实验
Automated execution of Phase 3 and Phase 4 experiments
"""

import os
import sys
import subprocess
import time
from pathlib import Path
from datetime import datetime

# Phase 3 剩余实验（phase3_compare_6k 已在运行）
PHASE3_EXPERIMENTS = [
    {
        "id": "phase3_compare_8k",
        "config": "/tmp/phase3_compare_8k.yaml",
        "log": "outputs/phase3_logs/phase3_compare_8k_auto.log",
        "description": "Phase 3: 8K steps training",
    },
    {
        "id": "phase3_eval_500",
        "config": "/tmp/phase3_eval_500.yaml",
        "log": "outputs/phase3_logs/phase3_eval_500_auto.log",
        "description": "Phase 3: Eval interval 500",
    },
]

# Phase 4 深度实验
PHASE4_EXPERIMENTS = [
    {
        "id": "phase4_depth_no_time",
        "config": "/tmp/phase4_depth_no_time.yaml",
        "log": "outputs/phase4_logs/phase4_depth_no_time.log",
        "description": "Phase 4: Depth WITHOUT time conditioning",
    },
    {
        "id": "phase4_depth_with_time",
        "config": "/tmp/phase4_depth_with_time.yaml",
        "log": "outputs/phase4_logs/phase4_depth_with_time.log",
        "description": "Phase 4: Depth WITH time conditioning",
    },
]

def wait_for_experiment(exp_id: str, check_interval: int = 60):
    """等待指定实验完成"""
    print(f"[{datetime.now().strftime('%H:%M:%S')}] 等待 {exp_id} 完成...")

    while True:
        # 检查进程是否还在运行
        result = subprocess.run(
            ["pgrep", "-f", exp_id],
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:  # 进程不存在
            print(f"[{datetime.now().strftime('%H:%M:%S')}] ✓ {exp_id} 已完成")
            break

        time.sleep(check_interval)

def run_experiment(exp: dict):
    """运行单个实验"""
    exp_id = exp["id"]
    config_path = exp["config"]
    log_file = exp["log"]
    description = exp["description"]

    print("=" * 80)
    print(f"[{datetime.now().strftime('%H:%M:%S')}] 开始实验: {description}")
    print(f"实验ID: {exp_id}")
    print(f"配置: {config_path}")
    print(f"日志: {log_file}")
    print("=" * 80)

    # 创建日志目录
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)

    # 运行训练
    cmd = [
        "bash", "-c",
        f"source ~/miniconda3/etc/profile.d/conda.sh && conda activate uav-vla && "
        f"export HF_HUB_OFFLINE=1 && export TRANSFORMERS_OFFLINE=1 && "
        f"python3 -m starVLA.training.train_uav_vla --config_yaml {config_path} "
        f"> {log_file} 2>&1"
    ]

    # 后台运行
    subprocess.Popen(cmd)

    print(f"[{datetime.now().strftime('%H:%M:%S')}] ✓ {exp_id} 已启动")
    print()

    # 等待完成
    time.sleep(10)  # 给进程启动时间
    wait_for_experiment(exp_id)

def main():
    print("=" * 80)
    print("自动化实验执行器")
    print("Phase 3 剩余实验 + Phase 4 深度实验")
    print("=" * 80)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # 等待 phase3_compare_6k 完成
    print("等待 phase3_compare_6k 完成...")
    wait_for_experiment("phase3_compare_6k")

    # 运行 Phase 3 剩余实验
    print("\n" + "=" * 80)
    print("Phase 3 剩余实验")
    print("=" * 80 + "\n")

    for exp in PHASE3_EXPERIMENTS:
        run_experiment(exp)

    # 运行 Phase 4 实验
    print("\n" + "=" * 80)
    print("Phase 4 深度实验")
    print("=" * 80 + "\n")

    for exp in PHASE4_EXPERIMENTS:
        run_experiment(exp)

    print("\n" + "=" * 80)
    print("所有实验完成！")
    print(f"完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)

if __name__ == "__main__":
    main()

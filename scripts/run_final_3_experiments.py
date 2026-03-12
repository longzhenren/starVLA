#!/usr/bin/env python3
"""
运行最后3个实验 - VA模式对比
Run final 3 experiments - VA mode comparison
"""

import subprocess
import time
from pathlib import Path
from datetime import datetime

# 最后3个实验
EXPERIMENTS = [
    ("phase5_va_gr00t_4k", "/tmp/phase5_va_gr00t_4k.yaml", "outputs/phase5_logs/phase5_va_gr00t_4k_final.log", 4000),
    ("phase5_va_gr00t_10k", "/tmp/phase5_va_gr00t_10k.yaml", "outputs/phase5_logs/phase5_va_gr00t_10k_final.log", 10000),
    ("phase5_va_oft_4k", "/tmp/phase5_va_oft_4k.yaml", "outputs/phase5_logs/phase5_va_oft_4k_final.log", 4000),
]

def wait_for_completion_with_timeout(exp_name, max_wait_minutes=20):
    """等待实验完成，带超时检测"""
    print(f"[{datetime.now().strftime('%H:%M:%S')}] 等待 {exp_name} 完成（最多{max_wait_minutes}分钟）...")

    start_time = time.time()
    max_wait_seconds = max_wait_minutes * 60

    while True:
        result = subprocess.run(["pgrep", "-f", exp_name], capture_output=True)

        if result.returncode != 0:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] ✓ {exp_name} 完成")
            break

        elapsed = time.time() - start_time
        if elapsed > max_wait_seconds:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] ⚠ {exp_name} 超时（{max_wait_minutes}分钟），强制终止...")
            subprocess.run(["pkill", "-9", "-f", exp_name])
            time.sleep(2)
            break

        time.sleep(60)

def run_experiment(exp_name, config_path, log_path, steps):
    """运行实验"""
    print(f"\n{'='*80}")
    print(f"[{datetime.now().strftime('%H:%M:%S')}] 启动: {exp_name}")
    print(f"配置: {config_path}")
    print(f"日志: {log_path}")
    print(f"步数: {steps}")
    print(f"{'='*80}\n")

    Path(log_path).parent.mkdir(parents=True, exist_ok=True)

    cmd = f"""
    source ~/miniconda3/etc/profile.d/conda.sh && \
    conda activate uav-vla && \
    export HF_HUB_OFFLINE=1 && \
    export TRANSFORMERS_OFFLINE=1 && \
    python3 -m starVLA.training.train_uav_vla --config_yaml {config_path} \
    > {log_path} 2>&1
    """

    subprocess.Popen(["bash", "-c", cmd])
    time.sleep(30)

    estimated_minutes = int((steps / 7.0 / 60) * 1.5) + 5
    wait_for_completion_with_timeout(exp_name, max_wait_minutes=estimated_minutes)

def main():
    print(f"{'='*80}")
    print("运行最后3个实验（VA模式对比）")
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*80}\n")

    for exp_name, config_path, log_path, steps in EXPERIMENTS:
        run_experiment(exp_name, config_path, log_path, steps)

    print(f"\n{'='*80}")
    print("所有实验完成！")
    print(f"完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*80}\n")

if __name__ == "__main__":
    main()

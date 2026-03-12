#!/usr/bin/env python3
"""
实时进度跟踪器 - 每30秒更新一次
Real-time progress tracker - updates every 30 seconds
"""

import time
import subprocess
import re
from pathlib import Path
from datetime import datetime

def get_current_training_progress(log_file):
    """获取当前训练进度"""
    if not log_file.exists():
        return None

    try:
        # 读取最后100行
        with open(log_file, 'r') as f:
            lines = f.readlines()[-100:]

        # 提取最新进度
        for line in reversed(lines):
            # 查找Training进度条
            match = re.search(r'Training:\s+(\d+)%.*?(\d+)/(\d+).*?\[.*?<([\d:]+),\s+([\d.]+)it/s\]', line)
            if match:
                percent = int(match.group(1))
                current_step = int(match.group(2))
                total_steps = int(match.group(3))
                remaining_time = match.group(4)
                speed = float(match.group(5))
                return {
                    'percent': percent,
                    'current_step': current_step,
                    'total_steps': total_steps,
                    'remaining_time': remaining_time,
                    'speed': speed,
                }
    except:
        pass

    return None

def check_process_running(exp_name):
    """检查进程是否在运行"""
    result = subprocess.run(
        ["pgrep", "-f", exp_name],
        capture_output=True,
        text=True,
    )
    return result.returncode == 0

def main():
    """主循环"""
    experiments = [
        ("phase3_compare_8k", "outputs/phase3_logs/phase3_compare_8k_final.log"),
        ("phase3_eval_500", "outputs/phase3_logs/phase3_eval_500_final.log"),
        ("phase4_depth_no_time", "outputs/phase4_logs/phase4_depth_no_time_final.log"),
        ("phase4_depth_with_time", "outputs/phase4_logs/phase4_depth_with_time_final.log"),
        ("phase5_pva_gr00t_4k", "outputs/phase5_logs/phase5_pva_gr00t_4k_final.log"),
        ("phase5_va_gr00t_4k", "outputs/phase5_logs/phase5_va_gr00t_4k_final.log"),
        ("phase5_pva_gr00t_10k", "outputs/phase5_logs/phase5_pva_gr00t_10k_final.log"),
        ("phase5_va_gr00t_10k", "outputs/phase5_logs/phase5_va_gr00t_10k_final.log"),
        ("phase5_pva_oft_4k", "outputs/phase5_logs/phase5_pva_oft_4k_final.log"),
        ("phase5_va_oft_4k", "outputs/phase5_logs/phase5_va_oft_4k_final.log"),
    ]

    print("="*80)
    print("实时进度跟踪器启动")
    print("="*80)

    while True:
        current_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        print(f"\n[{current_time}] 检查实验进度...")

        found_running = False
        for exp_name, log_path in experiments:
            is_running = check_process_running(exp_name)
            if is_running:
                found_running = True
                log_file = Path(log_path)
                progress = get_current_training_progress(log_file)

                if progress:
                    print(f"⚙ {exp_name}:")
                    print(f"   进度: {progress['percent']}% ({progress['current_step']}/{progress['total_steps']})")
                    print(f"   速度: {progress['speed']:.2f} it/s")
                    print(f"   剩余: {progress['remaining_time']}")
                else:
                    print(f"⚙ {exp_name}: 运行中（加载模型...）")

        if not found_running:
            print("⏳ 没有实验在运行，等待下一个实验启动...")

        time.sleep(30)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n进度跟踪器已停止")

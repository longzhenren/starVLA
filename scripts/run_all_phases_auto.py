#!/usr/bin/env python3
"""
总控自动化脚本 - Phase 3+4+5 完整实验流程
Master Automation Script - Complete Phase 3+4+5 Experiment Pipeline

自动执行所有实验:
- Phase 3: 剩余3个实验 (phase3_compare_6k 已在运行)
- Phase 4: 2个深度实验
- Phase 5: 6个 PVA vs VA 对比实验

总计: 11个实验
"""

import os
import sys
import subprocess
import time
from pathlib import Path
from datetime import datetime

def wait_for_process(process_name: str, check_interval: int = 60):
    """等待指定进程完成"""
    print(f"[{datetime.now().strftime('%H:%M:%S')}] 等待 {process_name} 完成...")

    while True:
        result = subprocess.run(
            ["pgrep", "-f", process_name],
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:  # 进程不存在
            print(f"[{datetime.now().strftime('%H:%M:%S')}] ✓ {process_name} 已完成")
            break

        time.sleep(check_interval)

def run_script(script_path: str, description: str):
    """运行Python脚本"""
    print("=" * 80)
    print(f"[{datetime.now().strftime('%H:%M:%S')}] 启动: {description}")
    print(f"脚本: {script_path}")
    print("=" * 80)

    # 运行脚本
    result = subprocess.run(
        ["python3", script_path],
        capture_output=False,
        text=True,
    )

    if result.returncode == 0:
        print(f"[{datetime.now().strftime('%H:%M:%S')}] ✓ {description} 完成")
    else:
        print(f"[{datetime.now().strftime('%H:%M:%S')}] ✗ {description} 失败 (exit code: {result.returncode})")

    print()

def main():
    print("=" * 80)
    print("总控自动化脚本")
    print("Phase 3 + Phase 4 + Phase 5 完整实验流程")
    print("=" * 80)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # 步骤1: 等待 phase3_compare_6k 完成
    print("步骤 1/3: 等待 Phase 3 第一个实验完成")
    print("-" * 80)
    wait_for_process("phase3_compare_6k")

    # 步骤2: 运行 Phase 3 剩余实验 + Phase 4
    print("\n步骤 2/3: 运行 Phase 3 剩余实验 + Phase 4")
    print("-" * 80)

    # 检查 run_phase3_phase4_auto.py 是否还在运行
    result = subprocess.run(
        ["pgrep", "-f", "run_phase3_phase4_auto"],
        capture_output=True,
        text=True,
    )

    if result.returncode == 0:
        # 脚本还在运行，等待它完成
        print("run_phase3_phase4_auto.py 已在运行，等待完成...")
        wait_for_process("run_phase3_phase4_auto")
    else:
        # 脚本未运行，手动启动
        print("启动 Phase 3+4 自动化脚本...")
        run_script("scripts/run_phase3_phase4_auto.py", "Phase 3+4 实验")

    # 步骤3: 运行 Phase 5
    print("\n步骤 3/3: 运行 Phase 5 (PVA vs VA 对比)")
    print("-" * 80)
    run_script("scripts/phase5_pva_va_comparison.py", "Phase 5 实验")

    # 完成
    print("\n" + "=" * 80)
    print("所有实验完成！")
    print(f"完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)
    print()
    print("结果文件:")
    print("  - outputs/phase3_logs/phase3_results.json")
    print("  - outputs/phase4_logs/phase4_results.json")
    print("  - outputs/phase5_logs/phase5_results.json")
    print()

if __name__ == "__main__":
    main()

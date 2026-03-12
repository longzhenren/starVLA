#!/usr/bin/env python3
"""
实验状态监控脚本
Experiment Status Monitor

实时监控所有运行中的实验状态
"""

import os
import sys
import subprocess
import time
from pathlib import Path
from datetime import datetime
import json

# 所有实验列表
ALL_EXPERIMENTS = {
    "Phase 3": [
        "phase3_full_10k",
        "phase3_compare_6k",
        "phase3_compare_8k",
        "phase3_eval_500",
    ],
    "Phase 4": [
        "phase4_depth_no_time",
        "phase4_depth_with_time",
    ],
    "Phase 5": [
        "phase5_pva_gr00t_4k",
        "phase5_va_gr00t_4k",
        "phase5_pva_gr00t_10k",
        "phase5_va_gr00t_10k",
        "phase5_pva_oft_4k",
        "phase5_va_oft_4k",
    ],
}

def check_process_running(exp_id: str) -> bool:
    """检查实验进程是否在运行"""
    result = subprocess.run(
        ["pgrep", "-f", exp_id],
        capture_output=True,
        text=True,
    )
    return result.returncode == 0

def get_log_file(exp_id: str) -> Path:
    """获取实验日志文件路径"""
    if "phase3" in exp_id:
        return Path(f"outputs/phase3_logs/{exp_id}.log")
    elif "phase4" in exp_id:
        return Path(f"outputs/phase4_logs/{exp_id}.log")
    elif "phase5" in exp_id:
        return Path(f"outputs/phase5_logs/{exp_id}.log")
    return None

def get_experiment_status(exp_id: str) -> dict:
    """获取实验状态"""
    status = {
        "id": exp_id,
        "running": check_process_running(exp_id),
        "log_exists": False,
        "log_size": 0,
        "last_line": "",
        "ndtw": None,
        "completed": False,
    }

    log_file = get_log_file(exp_id)
    if log_file and log_file.exists():
        status["log_exists"] = True
        status["log_size"] = log_file.stat().st_size

        # 读取最后几行
        try:
            with open(log_file, 'r') as f:
                lines = f.readlines()
                if lines:
                    status["last_line"] = lines[-1].strip()

                # 检查是否完成
                for line in reversed(lines[-50:]):
                    if "Training complete" in line:
                        status["completed"] = True
                    if "eval/ndtw_mean" in line:
                        try:
                            ndtw_str = line.split("eval/ndtw_mean")[1].split()[0]
                            status["ndtw"] = float(ndtw_str.replace("=", "").replace(",", ""))
                        except:
                            pass
        except:
            pass

    return status

def print_status_table():
    """打印状态表格"""
    print("\n" + "=" * 100)
    print(f"实验状态监控 - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 100)

    for phase, experiments in ALL_EXPERIMENTS.items():
        print(f"\n{phase}:")
        print("-" * 100)
        print(f"{'实验ID':<25} {'状态':<10} {'日志大小':<12} {'NDTW':<10} {'最新信息':<40}")
        print("-" * 100)

        for exp_id in experiments:
            status = get_experiment_status(exp_id)

            # 状态标识
            if status["completed"]:
                status_str = "✓ 完成"
            elif status["running"]:
                status_str = "⚙ 运行中"
            elif status["log_exists"]:
                status_str = "⏸ 暂停"
            else:
                status_str = "⏳ 等待"

            # 日志大小
            if status["log_size"] > 0:
                log_size_str = f"{status['log_size'] / 1024 / 1024:.1f} MB"
            else:
                log_size_str = "-"

            # NDTW
            ndtw_str = f"{status['ndtw']:.4f}" if status["ndtw"] else "-"

            # 最新信息（截取）
            last_line = status["last_line"][:40] if status["last_line"] else "-"

            print(f"{exp_id:<25} {status_str:<10} {log_size_str:<12} {ndtw_str:<10} {last_line:<40}")

    print("\n" + "=" * 100)

def print_automation_status():
    """打印自动化脚本状态"""
    print("\n自动化脚本状态:")
    print("-" * 100)

    scripts = [
        "run_phase3_phase4_auto.py",
        "run_all_phases_auto.py",
        "phase5_pva_va_comparison.py",
    ]

    for script in scripts:
        running = check_process_running(script)
        status_str = "⚙ 运行中" if running else "⏸ 未运行"
        print(f"  {script:<35} {status_str}")

    print("-" * 100)

def main():
    """主循环"""
    try:
        while True:
            os.system('clear' if os.name == 'posix' else 'cls')
            print_status_table()
            print_automation_status()
            print("\n按 Ctrl+C 退出监控")
            time.sleep(30)  # 每30秒刷新一次
    except KeyboardInterrupt:
        print("\n\n监控已停止")

if __name__ == "__main__":
    # 如果提供参数 --once，只运行一次
    if len(sys.argv) > 1 and sys.argv[1] == "--once":
        print_status_table()
        print_automation_status()
    else:
        main()

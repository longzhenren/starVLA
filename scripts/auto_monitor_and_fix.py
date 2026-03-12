#!/usr/bin/env python3
"""
自动监控和修复训练脚本
持续监控多段训练进程，在遇到错误时自动修复并重启
确保训练能够完成所有6个阶段
"""

import os
import sys
import time
import subprocess
import re
from pathlib import Path

LOG_DIR = Path("/root/exp/multistage_training_logs")
MULTISTAGE_LOG = Path("/root/exp/multistage.log")
MONITOR_LOG = Path("/root/exp/auto_monitor.log")

def log(message):
    """记录日志"""
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    log_msg = f"[{timestamp}] {message}"
    print(log_msg)
    with open(MONITOR_LOG, "a") as f:
        f.write(log_msg + "\n")

def check_training_processes():
    """检查训练进程是否在运行"""
    result = subprocess.run(
        ["ps", "aux"],
        capture_output=True,
        text=True
    )

    multistage_running = "multistage_train_with_ckpt.py" in result.stdout
    train_count = result.stdout.count("train_uav_vla")

    return multistage_running, train_count

def check_for_errors():
    """检查最新的训练日志是否有错误"""
    if not LOG_DIR.exists():
        return None, None

    # 找到最新的日志文件
    log_files = sorted(LOG_DIR.glob("exp005_stage*_*.log"), key=lambda p: p.stat().st_mtime)
    if not log_files:
        return None, None

    latest_log = log_files[-1]

    # 读取最后200行
    try:
        result = subprocess.run(
            ["tail", "-200", str(latest_log)],
            capture_output=True,
            text=True,
            timeout=5
        )
        log_content = result.stdout
    except:
        return None, None

    # 检查常见错误
    if "KeyError" in log_content and "trajectory" in log_content:
        return "KeyError: trajectory", latest_log

    if "TypeError" in log_content and "NoneType" in log_content:
        return "TypeError: NoneType", latest_log

    if "CUDA out of memory" in log_content:
        return "CUDA OOM", latest_log

    if "ERROR" in log_content:
        return "Generic ERROR", latest_log

    return None, None

def check_training_progress():
    """检查训练是否有进展"""
    if not MULTISTAGE_LOG.exists():
        return "no_log", 0, 0

    try:
        with open(MULTISTAGE_LOG, "r") as f:
            content = f.read()

        # 检查当前阶段
        stage_matches = re.findall(r"STAGE (\d+)/6", content)
        current_stage = int(stage_matches[-1]) if stage_matches else 0

        # 检查是否完成
        if "All stages completed!" in content:
            return "completed", 6, 6

        # 检查是否有失败
        if "Stage" in content and "failed!" in content:
            return "failed", current_stage, 0

        # 检查是否在等待
        if "Waiting for all experiments to complete..." in content:
            return "training", current_stage, 0

        # 检查是否在复制数据
        if "Copying and verifying" in content:
            return "copying", current_stage, 0

        return "unknown", current_stage, 0

    except Exception as e:
        log(f"Error checking progress: {e}")
        return "error", 0, 0

def restart_training():
    """重启训练"""
    log("Restarting training...")

    # 停止所有训练进程
    subprocess.run(["pkill", "-f", "multistage_train_with_ckpt.py"], capture_output=True)
    subprocess.run(["pkill", "-f", "train_uav_vla"], capture_output=True)
    time.sleep(5)

    # 重新启动
    subprocess.Popen(
        ["nohup", "python", "scripts/multistage_train_with_ckpt.py"],
        stdout=open("/root/exp/multistage.log", "w"),
        stderr=subprocess.STDOUT,
        cwd="/root/starVLA"
    )

    log("Training restarted")

def main():
    log("=" * 80)
    log("Auto Monitor and Fix - Starting")
    log("=" * 80)

    last_check_time = 0
    last_status = None
    stuck_count = 0

    while True:
        try:
            current_time = time.time()

            # 每30秒检查一次
            if current_time - last_check_time < 30:
                time.sleep(5)
                continue

            last_check_time = current_time

            # 检查进程状态
            multistage_running, train_count = check_training_processes()

            # 检查训练进度
            status, current_stage, _ = check_training_progress()

            log(f"Status: {status}, Stage: {current_stage}/6, Multistage: {multistage_running}, Train processes: {train_count}")

            # 如果训练完成，退出
            if status == "completed":
                log("=" * 80)
                log("Training completed successfully! All 6 stages done.")
                log("=" * 80)
                break

            # 如果训练失败，检查错误并重启
            if status == "failed":
                error_type, error_log = check_for_errors()
                if error_type:
                    log(f"Training failed with error: {error_type}")
                    log(f"Error log: {error_log}")
                else:
                    log("Training failed with unknown error")

                restart_training()
                stuck_count = 0
                time.sleep(60)  # 等待1分钟让训练初始化
                continue

            # 如果multistage进程不在运行，重启
            if not multistage_running:
                log("Multistage process not running, restarting...")
                restart_training()
                stuck_count = 0
                time.sleep(60)
                continue

            # 检查是否卡住（状态长时间不变）
            if status == last_status:
                stuck_count += 1
                if stuck_count > 20:  # 10分钟没有进展
                    log(f"Training appears stuck (status: {status} for 10+ minutes)")

                    # 检查是否有错误
                    error_type, error_log = check_for_errors()
                    if error_type:
                        log(f"Found error: {error_type}, restarting...")
                        restart_training()
                        stuck_count = 0
                        time.sleep(60)
                    else:
                        log("No obvious error, continuing to monitor...")
                        stuck_count = 15  # 重置到15，再等5分钟
            else:
                stuck_count = 0

            last_status = status

        except KeyboardInterrupt:
            log("Monitor interrupted by user")
            break
        except Exception as e:
            log(f"Monitor error: {e}")
            time.sleep(30)

    log("Monitor exiting")

if __name__ == "__main__":
    main()

#!/bin/bash

# 深度实验训练监控脚本

LOG_DIR="/root/starVLA/logs/depth_experiments"
MONITOR_LOG="/root/starVLA/logs/depth_training_monitor.log"

log_status() {
    echo "========================================" | tee -a "$MONITOR_LOG"
    echo "$(date '+%Y-%m-%d %H:%M:%S') - 训练状态监控" | tee -a "$MONITOR_LOG"
    echo "========================================" | tee -a "$MONITOR_LOG"
}

# 检查各实验的训练步数
check_progress() {
    echo "" | tee -a "$MONITOR_LOG"
    echo "实验进度:" | tee -a "$MONITOR_LOG"
    for exp_id in exp017 exp018 exp019 exp020 exp009 exp010 exp011 exp012 exp001 exp002 exp003 exp004; do
        log_file="$LOG_DIR/${exp_id}.log"
        if [ -f "$log_file" ]; then
            last_step=$(grep -oP "Step \K[0-9]+" "$log_file" 2>/dev/null | tail -1)
            if [ -n "$last_step" ]; then
                echo "  $exp_id: Step $last_step" | tee -a "$MONITOR_LOG"
            else
                echo "  $exp_id: 未开始或日志为空" | tee -a "$MONITOR_LOG"
            fi
        else
            echo "  $exp_id: 日志文件不存在" | tee -a "$MONITOR_LOG"
        fi
    done
}

# 检查GPU状态
check_gpu() {
    echo "" | tee -a "$MONITOR_LOG"
    echo "GPU状态:" | tee -a "$MONITOR_LOG"
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits | \
        awk '{printf "  GPU %s: %s%% 利用率, %sMB 内存\n", $1, $2, $3}' | tee -a "$MONITOR_LOG"
}

# 检查OOM错误
check_errors() {
    echo "" | tee -a "$MONITOR_LOG"
    echo "错误检查:" | tee -a "$MONITOR_LOG"
    local has_error=false
    for exp_id in exp017 exp018 exp019 exp020 exp009 exp010 exp011 exp012 exp001 exp002 exp003 exp004; do
        log_file="$LOG_DIR/${exp_id}.log"
        if [ -f "$log_file" ]; then
            if grep -q "OutOfMemoryError" "$log_file" 2>/dev/null; then
                echo "  ⚠️  $exp_id: 检测到OOM错误" | tee -a "$MONITOR_LOG"
                has_error=true
            fi
        fi
    done
    if ! $has_error; then
        echo "  ✓ 未检测到错误" | tee -a "$MONITOR_LOG"
    fi
}

# 主循环
while true; do
    log_status
    check_progress
    check_gpu
    check_errors
    echo "" | tee -a "$MONITOR_LOG"
    sleep 300  # 每5分钟检查一次
done

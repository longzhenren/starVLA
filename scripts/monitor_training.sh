#!/bin/bash
# 持续监控训练进度和GPU利用率

LOG_FILE="logs/training_monitor_$(date +%Y%m%d_%H%M%S).log"

echo "========================================" | tee -a "$LOG_FILE"
echo "训练监控启动 - $(date)" | tee -a "$LOG_FILE"
echo "========================================" | tee -a "$LOG_FILE"

while true; do
    echo "" | tee -a "$LOG_FILE"
    echo "=== 监控时间: $(date) ===" | tee -a "$LOG_FILE"

    # 检查进程数
    PROCESS_COUNT=$(ps aux | grep "train_uav_vla_hydra" | grep -v grep | wc -l)
    echo "训练进程数: $PROCESS_COUNT" | tee -a "$LOG_FILE"

    # GPU状态
    echo "" | tee -a "$LOG_FILE"
    echo "GPU状态:" | tee -a "$LOG_FILE"
    nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu --format=csv,noheader,nounits | while read line; do
        echo "  $line" | tee -a "$LOG_FILE"
    done

    # 检查训练日志（最新的4个实验）
    echo "" | tee -a "$LOG_FILE"
    echo "训练进度:" | tee -a "$LOG_FILE"
    for exp in exp001 exp009 exp017 exp022; do
        latest_log=$(ls -t logs/experiment_matrix_2026/${exp}_*.log 2>/dev/null | head -1)
        if [ -f "$latest_log" ]; then
            # 提取最新的step和loss
            last_line=$(grep -E '"step":|"train/total_loss":' "$latest_log" | tail -2)
            if [ ! -z "$last_line" ]; then
                step=$(echo "$last_line" | grep '"step":' | sed 's/.*"step": \([0-9]*\).*/\1/')
                loss=$(echo "$last_line" | grep '"train/total_loss":' | sed 's/.*"train\/total_loss": \([0-9.]*\).*/\1/')
                if [ ! -z "$step" ] && [ ! -z "$loss" ]; then
                    echo "  $exp: Step $step, Loss $loss" | tee -a "$LOG_FILE"
                else
                    echo "  $exp: 正在初始化..." | tee -a "$LOG_FILE"
                fi
            else
                echo "  $exp: 正在初始化..." | tee -a "$LOG_FILE"
            fi
        fi
    done

    # 等待5分钟
    sleep 300
done

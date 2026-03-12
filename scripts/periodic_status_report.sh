#!/bin/bash
# 定期状态报告脚本 - 每5分钟记录一次训练进度

REPORT_FILE="/root/exp/training_status_report.log"

echo "========================================" >> "$REPORT_FILE"
echo "Training Status Report - $(date)" >> "$REPORT_FILE"
echo "========================================" >> "$REPORT_FILE"

# 检查进程状态
echo "" >> "$REPORT_FILE"
echo "Process Status:" >> "$REPORT_FILE"
ps aux | grep -E "multistage|train_uav_vla|auto_monitor" | grep -v grep | wc -l | xargs echo "  Total processes:" >> "$REPORT_FILE"

# 检查 GPU 状态
echo "" >> "$REPORT_FILE"
echo "GPU Status:" >> "$REPORT_FILE"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits >> "$REPORT_FILE"

# 检查当前阶段
echo "" >> "$REPORT_FILE"
echo "Current Stage:" >> "$REPORT_FILE"
tail -50 /root/exp/multistage.log | grep "STAGE" | tail -1 >> "$REPORT_FILE"

# 检查最新的训练步数
echo "" >> "$REPORT_FILE"
echo "Latest Training Steps:" >> "$REPORT_FILE"
for exp in exp005 exp006 exp007 exp008; do
    latest_log=$(ls -t /root/exp/multistage_training_logs/${exp}_stage*.log 2>/dev/null | head -1)
    if [ -f "$latest_log" ]; then
        step=$(tail -100 "$latest_log" | grep -oP "Step \K[0-9]+" | tail -1)
        if [ -n "$step" ]; then
            echo "  $exp: Step $step" >> "$REPORT_FILE"
        else
            echo "  $exp: Initializing..." >> "$REPORT_FILE"
        fi
    fi
done

echo "" >> "$REPORT_FILE"
echo "========================================" >> "$REPORT_FILE"
echo "" >> "$REPORT_FILE"

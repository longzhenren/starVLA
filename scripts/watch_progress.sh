#!/bin/bash
# 实时监控训练进度
# Real-time training progress monitor

while true; do
    clear
    echo "================================================================================"
    echo "UAV-VLA 实验进度监控 - $(date '+%Y-%m-%d %H:%M:%S')"
    echo "================================================================================"
    echo ""

    # GPU状态
    echo "GPU 状态:"
    nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits | \
        awk -F', ' '{printf "  GPU %s: %s MB / %s MB (利用率: %s%%)\n", $1, $3, $4, $5}'
    echo ""

    # 运行中的进程
    echo "运行中的实验:"
    ps aux | grep -E "phase[345]" | grep python3 | grep -v grep | \
        awk '{print "  PID " $2 ": " $NF}' | sed 's/.*phase/phase/' | sed 's/\.yaml.*//'
    echo ""

    # 当前训练进度
    for phase in phase3 phase4 phase5; do
        for log in outputs/${phase}_logs/*_final.log; do
            if [ -f "$log" ]; then
                exp_name=$(basename "$log" _final.log)

                # 检查是否在运行
                if ps aux | grep -q "$exp_name" && ! ps aux | grep "$exp_name" | grep -q grep; then
                    # 提取最新进度
                    last_line=$(tail -1 "$log" 2>/dev/null | grep -oP 'Training:\s+\K\d+%' || echo "")
                    last_step=$(tail -50 "$log" 2>/dev/null | grep -oP 'Step \K\d+/' | tail -1 || echo "")

                    if [ -n "$last_line" ] || [ -n "$last_step" ]; then
                        echo "  ⚙ $exp_name: $last_line $last_step"
                    fi
                fi
            fi
        done
    done
    echo ""

    # 提取最新结果
    python3 scripts/extract_all_results.py 2>/dev/null | tail -30

    echo ""
    echo "按 Ctrl+C 退出监控"
    sleep 10
done

#!/bin/bash
# 监控实验运行状态，特别关注step 2000保存点

echo "=========================================="
echo "开始监控实验（关注step 2000保存点）"
echo "=========================================="
echo ""

while true; do
    clear
    echo "=== 监控时间: $(date '+%Y-%m-%d %H:%M:%S') ==="
    echo ""

    # 检查GPU状态
    echo "GPU状态:"
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits | awk '{printf "GPU %s: %s%% 利用率, %s MB 显存\n", $1, $2, $3}'
    echo ""

    # 检查进程状态
    echo "进程状态:"
    ps aux | grep "train_uav_vla_hydra" | grep -v grep | wc -l | awk '{print "运行中的实验: " $1 " 个"}'
    echo ""

    # 检查各实验的训练步数和loss
    for exp in exp006 exp014 exp022; do
        log_file=$(ls -t /root/starVLA/logs/experiment_matrix_2026/${exp}_*.log 2>/dev/null | head -1)
        if [ -f "$log_file" ]; then
            # 提取最新的step和loss
            last_step=$(grep ">> Step" "$log_file" 2>/dev/null | tail -1 | awk '{print $5}' | tr -d '|')
            last_loss=$(grep "train/total_loss=" "$log_file" 2>/dev/null | tail -1 | awk -F'train/total_loss=' '{print $2}' | awk -F',' '{print $1}')

            if [ -n "$last_step" ]; then
                echo "$exp: Step $last_step, Loss $last_loss"

                # 检查是否接近2000步
                if [ "$last_step" -ge 1950 ] && [ "$last_step" -le 2050 ]; then
                    echo "  ⚠️  接近step 2000保存点！"
                fi
            else
                echo "$exp: 正在初始化..."
            fi
        else
            echo "$exp: 日志文件不存在"
        fi
    done
    echo ""

    # 检查是否有错误
    echo "错误检查:"
    error_found=0
    for exp in exp006 exp014 exp022; do
        log_file=$(ls -t /root/starVLA/logs/experiment_matrix_2026/${exp}_*.log 2>/dev/null | head -1)
        if [ -f "$log_file" ]; then
            # 检查最近的错误
            recent_error=$(tail -50 "$log_file" 2>/dev/null | grep -i "error\|exception\|traceback" | tail -1)
            if [ -n "$recent_error" ]; then
                echo "  ❌ $exp: 发现错误"
                error_found=1
            fi
        fi
    done

    if [ $error_found -eq 0 ]; then
        echo "  ✅ 所有实验运行正常"
    fi

    echo ""
    echo "=========================================="
    echo "下次检查: 30秒后 (Ctrl+C 停止监控)"
    echo "=========================================="

    sleep 30
done

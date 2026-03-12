#!/bin/bash
# 持续监控深度实验训练状态

LOG_DIR="logs/depth_experiments"
MONITOR_INTERVAL=300  # 5分钟检查一次

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

# 所有实验列表
ALL_EXPERIMENTS=(
    exp017 exp018 exp019 exp020  # Qwen2.5-3B
    exp009 exp010 exp011 exp012  # Qwen3-4B
    exp001 exp002 exp003 exp004  # Qwen3-2B
)

# 获取实验状态
get_experiment_status() {
    local exp_id=$1
    local pid_file="${LOG_DIR}/${exp_id}.pid"
    local log_file="${LOG_DIR}/${exp_id}.log"

    if [ ! -f "$pid_file" ]; then
        echo "NOT_STARTED"
        return
    fi

    local pid=$(cat "$pid_file")
    if ps -p $pid > /dev/null 2>&1; then
        echo "RUNNING"
    else
        # 检查是否成功完成
        if [ -f "$log_file" ]; then
            if grep -q "Training complete!" "$log_file" 2>/dev/null; then
                echo "COMPLETED"
            elif grep -q "Error\|Exception\|Traceback" "$log_file" 2>/dev/null; then
                echo "FAILED"
            else
                echo "STOPPED"
            fi
        else
            echo "STOPPED"
        fi
    fi
}

# 获取训练进度
get_training_progress() {
    local exp_id=$1
    local log_file="${LOG_DIR}/${exp_id}.log"

    if [ ! -f "$log_file" ]; then
        echo "N/A"
        return
    fi

    # 提取最新的step信息
    local step_info=$(grep -oP "Step \K\d+/\d+" "$log_file" 2>/dev/null | tail -1)
    if [ -n "$step_info" ]; then
        echo "$step_info"
    else
        echo "N/A"
    fi
}

# 获取最新的loss
get_latest_loss() {
    local exp_id=$1
    local log_file="${LOG_DIR}/${exp_id}.log"

    if [ ! -f "$log_file" ]; then
        echo "N/A"
        return
    fi

    # 提取最新的loss信息
    local loss=$(grep -oP "loss: \K[\d\.]+" "$log_file" 2>/dev/null | tail -1)
    if [ -n "$loss" ]; then
        printf "%.4f" "$loss"
    else
        echo "N/A"
    fi
}

# 获取GPU使用情况
get_gpu_usage() {
    local exp_id=$1
    local pid_file="${LOG_DIR}/${exp_id}.pid"

    if [ ! -f "$pid_file" ]; then
        echo "N/A"
        return
    fi

    local pid=$(cat "$pid_file")
    if ! ps -p $pid > /dev/null 2>&1; then
        echo "N/A"
        return
    fi

    # 使用nvidia-smi查找该进程使用的GPU
    local gpu_info=$(nvidia-smi --query-compute-apps=pid,gpu_name,used_memory --format=csv,noheader,nounits 2>/dev/null | grep "^$pid,")
    if [ -n "$gpu_info" ]; then
        local mem=$(echo "$gpu_info" | cut -d',' -f3)
        echo "${mem}MB"
    else
        echo "N/A"
    fi
}

# 显示状态表格
display_status() {
    clear
    echo -e "${BLUE}========================================${NC}"
    echo -e "${BLUE}深度实验训练监控${NC}"
    echo -e "${BLUE}$(date '+%Y-%m-%d %H:%M:%S')${NC}"
    echo -e "${BLUE}========================================${NC}"
    echo ""

    printf "%-10s %-12s %-15s %-10s %-10s\n" "实验ID" "状态" "进度" "Loss" "GPU内存"
    echo "------------------------------------------------------------"

    for exp_id in "${ALL_EXPERIMENTS[@]}"; do
        local status=$(get_experiment_status "$exp_id")
        local progress=$(get_training_progress "$exp_id")
        local loss=$(get_latest_loss "$exp_id")
        local gpu_mem=$(get_gpu_usage "$exp_id")

        # 根据状态设置颜色
        case $status in
            "RUNNING")
                status_color="${GREEN}${status}${NC}"
                ;;
            "COMPLETED")
                status_color="${BLUE}${status}${NC}"
                ;;
            "FAILED")
                status_color="${RED}${status}${NC}"
                ;;
            "NOT_STARTED")
                status_color="${YELLOW}${status}${NC}"
                ;;
            *)
                status_color="${YELLOW}${status}${NC}"
                ;;
        esac

        printf "%-10s %-22s %-15s %-10s %-10s\n" \
            "$exp_id" \
            "$(echo -e $status_color)" \
            "$progress" \
            "$loss" \
            "$gpu_mem"
    done

    echo ""
    echo -e "${BLUE}========================================${NC}"

    # 统计信息
    local running_count=0
    local completed_count=0
    local failed_count=0
    local not_started_count=0

    for exp_id in "${ALL_EXPERIMENTS[@]}"; do
        local status=$(get_experiment_status "$exp_id")
        case $status in
            "RUNNING") ((running_count++)) ;;
            "COMPLETED") ((completed_count++)) ;;
            "FAILED") ((failed_count++)) ;;
            "NOT_STARTED") ((not_started_count++)) ;;
        esac
    done

    echo -e "运行中: ${GREEN}${running_count}${NC} | 已完成: ${BLUE}${completed_count}${NC} | 失败: ${RED}${failed_count}${NC} | 未开始: ${YELLOW}${not_started_count}${NC}"
    echo -e "${BLUE}========================================${NC}"
    echo ""
    echo "下次更新: $(date -d "+${MONITOR_INTERVAL} seconds" '+%H:%M:%S')"
}

# 主循环
main() {
    echo "开始监控深度实验训练..."
    echo "监控间隔: ${MONITOR_INTERVAL}秒"
    echo "按 Ctrl+C 退出监控"
    echo ""

    while true; do
        display_status
        sleep $MONITOR_INTERVAL
    done
}

# 执行主循环
main

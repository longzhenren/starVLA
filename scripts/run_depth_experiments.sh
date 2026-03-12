#!/bin/bash
# 自动化训练脚本 - 带深度的12个实验
# 使用conda环境: uav-vla-clean

set -e

# 激活conda环境
source /root/miniconda3/etc/profile.d/conda.sh
conda activate uav-vla-clean

# 配置
PYTHON_CMD="python3 -m starVLA.training.train_uav_vla"
CONFIG_DIR="starVLA/config/training/experiment_matrix_2026"
LOG_DIR="logs/depth_experiments"
mkdir -p "$LOG_DIR"

# 实验列表
BATCH1_3B=(exp017 exp018 exp019 exp020)  # Qwen2.5-3B
BATCH1_4B=(exp009 exp010 exp011 exp012)  # Qwen3-4B
BATCH2_2B=(exp001 exp002 exp003 exp004)  # Qwen3-2B

# 颜色输出
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

log_info() {
    echo -e "${GREEN}[INFO]${NC} $(date '+%Y-%m-%d %H:%M:%S') - $1"
}

# 启动单个实验
start_experiment() {
    local exp_id=$1
    local gpu_id=$2
    local config_file="${CONFIG_DIR}/${exp_id}.yaml"
    local log_file="${LOG_DIR}/${exp_id}.log"

    log_info "启动实验 ${exp_id} on GPU ${gpu_id}"

    CUDA_VISIBLE_DEVICES=$gpu_id nohup $PYTHON_CMD \
        --config_yaml "$config_file" \
        > "$log_file" 2>&1 &

    local pid=$!
    echo "$pid" > "${LOG_DIR}/${exp_id}.pid"
    log_info "实验 ${exp_id} 已启动 (PID: $pid, GPU: $gpu_id)"
}

# 检查实验是否完成
check_experiment_done() {
    local exp_id=$1
    local pid_file="${LOG_DIR}/${exp_id}.pid"

    if [ ! -f "$pid_file" ]; then
        return 1
    fi

    local pid=$(cat "$pid_file")
    if ! ps -p $pid > /dev/null 2>&1; then
        return 0
    else
        return 1
    fi
}

# 等待一批实验完成
wait_for_batch() {
    local batch_name=$1
    shift
    local experiments=("$@")

    log_info "等待 ${batch_name} 完成..."

    while true; do
        local all_done=true
        for exp_id in "${experiments[@]}"; do
            if ! check_experiment_done "$exp_id"; then
                all_done=false
                break
            fi
        done

        if [ "$all_done" = true ]; then
            log_info "${batch_name} 全部完成！"
            break
        fi

        sleep 60
    done
}

# 主流程
main() {
    log_info "=========================================="
    log_info "开始深度实验训练 (conda env: uav-vla-clean)"
    log_info "总共12个实验，分2批执行"
    log_info "=========================================="

    # 第一批：8个实验（4个3B + 4个4B）
    log_info ""
    log_info "第一批：启动8个实验"
    log_info "  - GPU 0-3: Qwen2.5-3B (exp017-020)"
    log_info "  - GPU 4-7: Qwen3-4B (exp009-012)"
    log_info ""

    # 启动Qwen2.5-3B实验（GPU 0-3）
    for i in "${!BATCH1_3B[@]}"; do
        start_experiment "${BATCH1_3B[$i]}" "$i"
        sleep 5
    done

    # 启动Qwen3-4B实验（GPU 4-7）
    for i in "${!BATCH1_4B[@]}"; do
        local gpu_id=$((i + 4))
        start_experiment "${BATCH1_4B[$i]}" "$gpu_id"
        sleep 5
    done

    log_info "第一批实验已全部启动"

    # 等待第一批完成
    local batch1_all=("${BATCH1_3B[@]}" "${BATCH1_4B[@]}")
    wait_for_batch "第一批" "${batch1_all[@]}"

    # 第二批：4个实验（Qwen3-2B）
    log_info ""
    log_info "第二批：启动4个实验"
    log_info "  - GPU 0-3: Qwen3-2B (exp001-004)"
    log_info ""

    for i in "${!BATCH2_2B[@]}"; do
        start_experiment "${BATCH2_2B[$i]}" "$i"
        sleep 5
    done

    log_info "第二批实验已全部启动"

    # 等待第二批完成
    wait_for_batch "第二批" "${BATCH2_2B[@]}"

    log_info ""
    log_info "=========================================="
    log_info "所有深度实验训练完成！"
    log_info "=========================================="
}

main

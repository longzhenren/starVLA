#!/bin/bash
# 修复版训练脚本 - 确保GPU正确分配

set -e

# 激活conda环境
source /root/miniconda3/etc/profile.d/conda.sh
conda activate uav-vla-clean

# 配置
CONFIG_DIR="starVLA/config/training/experiment_matrix_2026"
LOG_DIR="logs/depth_experiments"
mkdir -p "$LOG_DIR"

# 实验列表
BATCH1_3B=(exp017 exp018 exp019 exp020)
BATCH1_4B=(exp009 exp010 exp011 exp012)
BATCH2_2B=(exp001 exp002 exp003 exp004)

GREEN='\033[0;32m'
NC='\033[0m'

log_info() {
    echo -e "${GREEN}[INFO]${NC} $(date '+%Y-%m-%d %H:%M:%S') - $1"
}

# 启动单个实验 - 使用Python设置GPU
start_experiment() {
    local exp_id=$1
    local gpu_id=$2
    local config_file="${CONFIG_DIR}/${exp_id}.yaml"
    local log_file="${LOG_DIR}/${exp_id}.log"

    log_info "启动实验 ${exp_id} on GPU ${gpu_id}"

    # 创建启动脚本，在Python中设置GPU
    cat > "${LOG_DIR}/${exp_id}_launch.py" <<EOF
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '${gpu_id}'
import sys
sys.path.insert(0, '/root/starVLA')
from starVLA.training.train_uav_vla import main
sys.argv = ['train_uav_vla', '--config_yaml', '${config_file}']
main()
EOF

    nohup python3 "${LOG_DIR}/${exp_id}_launch.py" > "$log_file" 2>&1 &

    local pid=$!
    echo "$pid" > "${LOG_DIR}/${exp_id}.pid"
    log_info "实验 ${exp_id} 已启动 (PID: $pid, GPU: $gpu_id)"
}

check_experiment_done() {
    local exp_id=$1
    local pid_file="${LOG_DIR}/${exp_id}.pid"
    [ ! -f "$pid_file" ] && return 1
    local pid=$(cat "$pid_file")
    ps -p $pid > /dev/null 2>&1 && return 1 || return 0
}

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
        [ "$all_done" = true ] && break
        sleep 60
    done
    log_info "${batch_name} 全部完成！"
}

main() {
    log_info "=========================================="
    log_info "开始深度实验训练 (修复版 - GPU正确分配)"
    log_info "=========================================="

    # 第一批：8个实验
    log_info "第一批：启动8个实验"
    log_info "  - GPU 0-3: Qwen2.5-3B (exp017-020)"
    log_info "  - GPU 4-7: Qwen3-4B (exp009-012)"

    for i in "${!BATCH1_3B[@]}"; do
        start_experiment "${BATCH1_3B[$i]}" "$i"
        sleep 10
    done

    for i in "${!BATCH1_4B[@]}"; do
        local gpu_id=$((i + 4))
        start_experiment "${BATCH1_4B[$i]}" "$gpu_id"
        sleep 10
    done

    log_info "第一批实验已全部启动"
    wait_for_batch "第一批" "${BATCH1_3B[@]}" "${BATCH1_4B[@]}"

    # 第二批：4个实验
    log_info "第二批：启动4个实验"
    log_info "  - GPU 0-3: Qwen3-2B (exp001-004)"

    for i in "${!BATCH2_2B[@]}"; do
        start_experiment "${BATCH2_2B[$i]}" "$i"
        sleep 10
    done

    log_info "第二批实验已全部启动"
    wait_for_batch "第二批" "${BATCH2_2B[@]}"

    log_info "所有深度实验训练完成！"
}

main

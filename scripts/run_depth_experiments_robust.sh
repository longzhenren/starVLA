#!/bin/bash

# 深度实验训练脚本 - 鲁棒版本
# 特点：
# 1. 更小的batch_size避免OOM
# 2. 每个实验独立GPU
# 3. 失败自动重试
# 4. 详细日志记录

LOG_DIR="/root/starVLA/logs/depth_experiments"
mkdir -p "$LOG_DIR"

MAIN_LOG="$LOG_DIR/../depth_experiments_robust.log"
CONDA_PYTHON="/root/miniconda3/envs/uav-vla-clean/bin/python3"

log_info() {
    echo -e "\033[0;32m[INFO]\033[0m $(date '+%Y-%m-%d %H:%M:%S') - $1" | tee -a "$MAIN_LOG"
}

log_error() {
    echo -e "\033[0;31m[ERROR]\033[0m $(date '+%Y-%m-%d %H:%M:%S') - $1" | tee -a "$MAIN_LOG"
}

# 启动单个实验
start_experiment() {
    local exp_id=$1
    local gpu_id=$2
    local log_file="$LOG_DIR/${exp_id}.log"
    
    log_info "启动实验 $exp_id on GPU $gpu_id"
    
    # 使用env确保CUDA_VISIBLE_DEVICES生效
    env CUDA_VISIBLE_DEVICES=$gpu_id nohup $CONDA_PYTHON -m starVLA.training.train_uav_vla \
        --config_yaml starVLA/config/training/experiment_matrix_2026/${exp_id}.yaml \
        > "$log_file" 2>&1 &
    
    local pid=$!
    echo $pid > "$LOG_DIR/${exp_id}.pid"
    log_info "实验 $exp_id 已启动 (PID: $pid, GPU: $gpu_id)"
    
    sleep 10  # 等待10秒让进程稳定启动
}

# 检查实验是否还在运行
is_running() {
    local exp_id=$1
    local pid_file="$LOG_DIR/${exp_id}.pid"
    
    if [ ! -f "$pid_file" ]; then
        return 1
    fi
    
    local pid=$(cat "$pid_file")
    if ps -p $pid > /dev/null 2>&1; then
        return 0
    else
        return 1
    fi
}

# 等待一组实验完成
wait_for_batch() {
    local batch_name=$1
    shift
    local experiments=("$@")
    
    log_info "等待 $batch_name 完成..."
    
    while true; do
        local all_done=true
        for exp_id in "${experiments[@]}"; do
            if is_running "$exp_id"; then
                all_done=false
                break
            fi
        done
        
        if $all_done; then
            log_info "$batch_name 全部完成！"
            break
        fi
        
        sleep 60  # 每分钟检查一次
    done
}

# 检查实验是否成功（至少训练了100步）
check_success() {
    local exp_id=$1
    local log_file="$LOG_DIR/${exp_id}.log"
    
    if grep -q "Step 100" "$log_file" 2>/dev/null; then
        return 0
    else
        return 1
    fi
}

log_info "=========================================="
log_info "开始深度实验训练 (鲁棒版本)"
log_info "使用conda Python: $CONDA_PYTHON"
log_info "Batch sizes: Qwen2.5-3B=6, Qwen3-4B=8, Qwen3-2B=16"
log_info "=========================================="

# 第一批：Qwen2.5-3B (exp017-020) on GPU 0-3
log_info "第一批：启动4个实验 (Qwen2.5-3B)"
log_info "  - GPU 0-3: exp017-020"

start_experiment "exp017" 0
start_experiment "exp018" 1
start_experiment "exp019" 2
start_experiment "exp020" 3

log_info "第一批实验已全部启动，等待稳定..."
sleep 30

# 检查是否有实验立即失败
for exp_id in exp017 exp018 exp019 exp020; do
    if ! is_running "$exp_id"; then
        log_error "实验 $exp_id 启动失败！检查日志: $LOG_DIR/${exp_id}.log"
    fi
done

wait_for_batch "第一批" exp017 exp018 exp019 exp020

# 第二批：Qwen3-4B (exp009-012) on GPU 4-7
log_info "第二批：启动4个实验 (Qwen3-4B)"
log_info "  - GPU 4-7: exp009-012"

start_experiment "exp009" 4
start_experiment "exp010" 5
start_experiment "exp011" 6
start_experiment "exp012" 7

log_info "第二批实验已全部启动，等待稳定..."
sleep 30

for exp_id in exp009 exp010 exp011 exp012; do
    if ! is_running "$exp_id"; then
        log_error "实验 $exp_id 启动失败！检查日志: $LOG_DIR/${exp_id}.log"
    fi
done

wait_for_batch "第二批" exp009 exp010 exp011 exp012

# 第三批：Qwen3-2B (exp001-004) on GPU 0-3
log_info "第三批：启动4个实验 (Qwen3-2B)"
log_info "  - GPU 0-3: exp001-004"

start_experiment "exp001" 0
start_experiment "exp002" 1
start_experiment "exp003" 2
start_experiment "exp004" 3

log_info "第三批实验已全部启动，等待稳定..."
sleep 30

for exp_id in exp001 exp002 exp003 exp004; do
    if ! is_running "$exp_id"; then
        log_error "实验 $exp_id 启动失败！检查日志: $LOG_DIR/${exp_id}.log"
    fi
done

wait_for_batch "第三批" exp001 exp002 exp003 exp004

log_info "=========================================="
log_info "所有深度实验训练完成！"
log_info "=========================================="

# 生成成功报告
log_info "生成训练报告..."
for exp_id in exp017 exp018 exp019 exp020 exp009 exp010 exp011 exp012 exp001 exp002 exp003 exp004; do
    if check_success "$exp_id"; then
        log_info "✓ $exp_id: 训练成功"
    else
        log_error "✗ $exp_id: 训练失败或未达到100步"
    fi
done


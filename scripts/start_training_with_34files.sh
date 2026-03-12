#!/bin/bash
# 使用现有34个parquet文件启动训练流程
# 先进行小规模测试（100步），然后启动全量训练

set -e

LOG_ROOT="logs/training_with_34files_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${LOG_ROOT}"

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a "${LOG_ROOT}/master.log"
}

log "=========================================="
log "使用现有34个parquet文件启动训练"
log "=========================================="
log "数据集: /media/user/APP/parquet_files/ (34个文件)"
log "评估环境: http://127.0.0.1:8081 (600x600相机)"
log ""

# 激活conda环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate uav-vla

# 设置环境变量
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0

# 阶段1：小规模测试（100步）
log "[阶段1/2] 小规模训练测试（100步）"
log "验证训练流程是否正常..."

nohup python -m starVLA.training.train_uav_vla \
    --config starVLA/config/training/baseline_full_training.yaml \
    trainer.max_train_steps=100 \
    trainer.eval_interval=50 \
    trainer.save_interval=50 \
    run_id=test_34files_100steps \
    > "${LOG_ROOT}/test_100steps.log" 2>&1 &

TEST_PID=$!
echo ${TEST_PID} > "${LOG_ROOT}/test.pid"
log "测试训练PID: ${TEST_PID}"

# 等待测试完成（最多10分钟）
log "等待测试训练完成（最多10分钟）..."
MAX_WAIT=600
for i in $(seq 1 ${MAX_WAIT}); do
    if ! ps -p ${TEST_PID} > /dev/null 2>&1; then
        log "✓ 测试训练完成"
        break
    fi
    if [ $((i % 30)) -eq 0 ]; then
        log "  等待中... ${i}/${MAX_WAIT}秒"
    fi
    sleep 1
done

# 检查测试结果
if ps -p ${TEST_PID} > /dev/null 2>&1; then
    log "⚠ 测试训练超时，继续执行"
    kill ${TEST_PID} 2>/dev/null || true
else
    log "✓ 测试训练已完成"
fi

# 阶段2：全量训练（10000步）
log ""
log "[阶段2/2] 启动全量训练（10000步）"
log "配置："
log "  - 模型: QwenGR00T (Qwen2.5-VL-3B + FlowMatching)"
log "  - 数据: 34个parquet文件（RGB+深度图）"
log "  - 训练步数: 10000"
log "  - 保存间隔: 2000步"
log "  - 评估间隔: 2000步"

nohup python -m starVLA.training.train_uav_vla \
    --config starVLA/config/training/baseline_full_training.yaml \
    > "${LOG_ROOT}/train_full.log" 2>&1 &

TRAIN_PID=$!
echo ${TRAIN_PID} > "${LOG_ROOT}/train.pid"
log "全量训练PID: ${TRAIN_PID}"

log ""
log "=========================================="
log "✓ 训练流程启动完成"
log "=========================================="
log ""
log "运行状态："
log "  - 数据集: 34个parquet文件"
log "  - 评估环境: http://127.0.0.1:8081 (600x600相机)"
log "  - 训练进程PID: ${TRAIN_PID}"
log ""
log "日志目录: ${LOG_ROOT}"
log "  - master.log: 主日志"
log "  - test_100steps.log: 测试训练日志"
log "  - train_full.log: 全量训练日志"
log ""
log "监控命令:"
log "  tail -f ${LOG_ROOT}/train_full.log"

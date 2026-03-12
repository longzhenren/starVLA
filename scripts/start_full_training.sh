#!/bin/bash
# 全量训练自动化脚本
# 先训练VQ-VAE（如果需要），然后训练VLA

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "========================================"
echo "全量训练自动化流程"
echo "========================================"
echo "项目目录: ${PROJECT_ROOT}"
echo ""

cd "${PROJECT_ROOT}"

# 激活conda环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate uav-vla

# 设置环境变量
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0

# 步骤1：检查数据集
echo "[1/3] 检查数据集..."
if [ ! -d "/media/user/APP/parquet_files" ]; then
    echo "错误: 数据集目录不存在: /media/user/APP/parquet_files"
    exit 1
fi

PARQUET_COUNT=$(find /media/user/APP/parquet_files -name "*.parquet" | wc -l)
echo "✓ 找到 ${PARQUET_COUNT} 个parquet文件"

# 步骤2：启动VLA全量训练
echo ""
echo "[2/3] 启动VLA全量训练..."
echo "配置文件: starVLA/config/training/baseline_full_training.yaml"
echo "训练步数: 10000"
echo "保存间隔: 2000步"
echo "评估间隔: 2000步"
echo ""

LOG_DIR="outputs/baseline_full/logs"
mkdir -p "${LOG_DIR}"

# 启动训练
nohup python -m starVLA.training.train_uav_vla \
    --config starVLA/config/training/baseline_full_training.yaml \
    > "${LOG_DIR}/train_$(date +%Y%m%d_%H%M%S).log" 2>&1 &

TRAIN_PID=$!
echo "训练进程PID: ${TRAIN_PID}"
echo "日志目录: ${LOG_DIR}"

# 保存PID
echo ${TRAIN_PID} > "${LOG_DIR}/train.pid"

echo ""
echo "[3/3] 训练已启动"
echo "========================================"
echo "监控训练:"
echo "  tail -f ${LOG_DIR}/train_*.log"
echo ""
echo "检查进程:"
echo "  ps aux | grep ${TRAIN_PID}"
echo ""
echo "停止训练:"
echo "  kill ${TRAIN_PID}"
echo "========================================"

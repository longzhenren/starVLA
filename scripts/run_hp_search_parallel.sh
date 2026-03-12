#!/bin/bash
# 并行运行两个超参数搜索任务
# Run two hyperparameter search tasks in parallel

set -e

echo "============================================================"
echo "超参数搜索 - 并行执行"
echo "Hyperparameter Search - Parallel Execution"
echo "============================================================"
echo "基线: NDTW=0.7164 (345GB 完整数据集)"
echo "搜索 1: 学习率优化 (Base LR: 1e-4 → 2e-4)"
echo "搜索 2: LoRA 参数优化 (r: 8 → 16, alpha: 16 → 32)"
echo "评估: 4000 步"
echo "============================================================"
echo ""

# 激活 conda 环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate uav-vla

# 设置离线模式
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# 创建输出目录
mkdir -p outputs/hp_search

# 启动搜索任务 1 (GPU 0, 后台运行)
echo "启动搜索任务 1: 学习率优化 (Base LR=2e-4)..."
CUDA_VISIBLE_DEVICES=0 python -m starVLA.training.train_uav_vla \
    --config_yaml starVLA/config/training/hp_search_1.yaml \
    2>&1 | tee outputs/hp_search/hp_search_lr.log &
PID1=$!
echo "搜索任务 1 PID: $PID1"
echo ""

# 等待几秒让第一个任务启动
sleep 10

# 检查显存使用情况
echo "检查 GPU 显存使用情况..."
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits
echo ""

# 启动搜索任务 2 (GPU 0, 后台运行)
echo "启动搜索任务 2: LoRA 参数优化 (r=16, alpha=32)..."
CUDA_VISIBLE_DEVICES=0 python -m starVLA.training.train_uav_vla \
    --config_yaml starVLA/config/training/hp_search_2.yaml \
    2>&1 | tee outputs/hp_search/hp_search_lora.log &
PID2=$!
echo "搜索任务 2 PID: $PID2"
echo ""

echo "============================================================"
echo "两个搜索任务已启动"
echo "============================================================"
echo "任务 1 PID: $PID1 (学习率优化)"
echo "任务 2 PID: $PID2 (LoRA 参数优化)"
echo ""
echo "监控命令:"
echo "  tail -f outputs/hp_search/hp_search_lr.log"
echo "  tail -f outputs/hp_search/hp_search_lora.log"
echo ""
echo "等待两个任务完成..."
echo "============================================================"

# 等待两个任务完成
wait $PID1
EXIT1=$?
echo "任务 1 完成 (退出码: $EXIT1)"

wait $PID2
EXIT2=$?
echo "任务 2 完成 (退出码: $EXIT2)"

echo ""
echo "============================================================"
echo "超参数搜索完成"
echo "============================================================"
echo "任务 1 (学习率): 退出码 $EXIT1"
echo "任务 2 (LoRA): 退出码 $EXIT2"
echo ""
echo "结果位置:"
echo "  outputs/hp_search/hp_search_lr/"
echo "  outputs/hp_search/hp_search_lora/"
echo "============================================================"

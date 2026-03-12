#!/bin/bash
# 完整训练Baseline模型
# Full Training of Baseline Model

set -e
set -o pipefail

echo "============================================================"
echo "完整训练Baseline模型"
echo "Full Training of Baseline Model"
echo "============================================================"
echo "开始时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================================"
echo ""

# 激活conda环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate uav-vla

# 设置离线模式
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# 确保在项目根目录
cd /home/user/vla/starVLA

echo "配置文件: starVLA/config/training/baseline_full_training.yaml"
echo "训练步数: 10000"
echo "评估间隔: 2000"
echo ""

# 运行完整训练
echo "开始训练..."
CUDA_VISIBLE_DEVICES=0 python3 -m starVLA.training.train_uav_vla \
    --config_yaml starVLA/config/training/baseline_full_training.yaml \
    2>&1 | tee outputs/baseline_full_training.log

echo ""
echo "============================================================"
echo "完整训练完成"
echo "============================================================"
echo "结束时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo ""

# 提取最终结果
if [ -f "outputs/baseline_full_training.log" ]; then
    echo "提取评估结果..."
    NDTW=$(grep "eval/ndtw_mean" outputs/baseline_full_training.log | tail -1 | grep -oP 'eval/ndtw_mean=\K[\d.]+' || echo "N/A")
    ATE=$(grep "eval/ate_mean" outputs/baseline_full_training.log | tail -1 | grep -oP 'eval/ate_mean=\K[\d.]+' || echo "N/A")
    FDE=$(grep "eval/fde_mean" outputs/baseline_full_training.log | tail -1 | grep -oP 'eval/fde_mean=\K[\d.]+' || echo "N/A")

    echo "最终结果:"
    echo "  NDTW: $NDTW"
    echo "  ATE: $ATE"
    echo "  FDE: $FDE"
fi

echo ""
echo "下一步: 执行消融实验"
echo "  bash scripts/run_ablation_experiments.sh"
echo "============================================================"

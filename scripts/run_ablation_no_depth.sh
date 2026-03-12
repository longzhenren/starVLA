#!/bin/bash
# 运行ablation_no_depth实验
# Run ablation_no_depth experiment

set -e

echo "============================================================"
echo "运行消融实验: 无深度信息"
echo "Running Ablation Experiment: Without Depth Information"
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

echo "开始训练..."
CUDA_VISIBLE_DEVICES=0 python3 -m starVLA.training.train_uav_vla \
    --config_yaml starVLA/config/training/ablation_no_depth.yaml \
    2>&1 | tee outputs/8hour_experiments/ablation_no_depth.log

echo ""
echo "============================================================"
echo "实验完成"
echo "============================================================"
echo "结束时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo ""

# 提取结果
if [ -f "outputs/8hour_experiments/ablation_no_depth.log" ]; then
    echo "提取评估结果..."
    NDTW=$(grep "eval/ndtw_mean" outputs/8hour_experiments/ablation_no_depth.log | tail -1 | grep -oP 'eval/ndtw_mean=\K[\d.]+' || echo "N/A")
    ATE=$(grep "eval/ate_mean" outputs/8hour_experiments/ablation_no_depth.log | tail -1 | grep -oP 'eval/ate_mean=\K[\d.]+' || echo "N/A")
    FDE=$(grep "eval/fde_mean" outputs/8hour_experiments/ablation_no_depth.log | tail -1 | grep -oP 'eval/fde_mean=\K[\d.]+' || echo "N/A")

    echo "最终结果:"
    echo "  NDTW: $NDTW"
    echo "  ATE: $ATE"
    echo "  FDE: $FDE"
fi

echo "============================================================"

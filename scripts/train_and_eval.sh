#!/bin/bash
# UAV-VLA Training and Evaluation Script

set -e

echo "=========================================="
echo "UAV-VLA Training and Evaluation"
echo "=========================================="

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate uav-vla

# Configure HuggingFace mirror
export HF_ENDPOINT=https://hf-mirror.com

# Training configuration
CONFIG_FILE="starVLA/config/training/uav_vla_hf.yaml"

echo ""
echo "配置信息:"
echo "  - 训练样本: 500"
echo "  - 验证样本: 100"
echo "  - Horizon: 5"
echo "  - Batch size: 1"
echo "  - LoRA rank: 8"
echo ""

# Run training with evaluation
echo "启动训练..."
python -m starVLA.training.train_uav_vla \
    --config_yaml $CONFIG_FILE

echo ""
echo "训练完成！"

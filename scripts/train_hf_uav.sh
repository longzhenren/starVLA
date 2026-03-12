#!/bin/bash
# UAV-VLA HuggingFace Dataset Training Script
# Copyright 2026 UAV-VLA Amur@BUAA-ColaLAB

set -e

echo "=========================================="
echo "UAV-VLA HuggingFace Dataset Training"
echo "=========================================="

# 配置 HuggingFace 镜像站
export HF_ENDPOINT=https://hf-mirror.com

# 检查环境
echo "检查环境..."
python3 -c "import torch; print(f'PyTorch: {torch.__version__}')" || { echo "错误: PyTorch 未安装"; exit 1; }
python3 -c "import datasets; print(f'Datasets: {datasets.__version__}')" || { echo "错误: datasets 未安装"; exit 1; }

# 训练配置
CONFIG_FILE="starVLA/config/training/uav_vla_hf.yaml"
MODEL="qwen3-gr00t"
TRAIN_MODE="lora"

echo ""
echo "配置信息:"
echo "  - 配置文件: $CONFIG_FILE"
echo "  - 模型: Qwen3-VL + GR00T"
echo "  - 训练模式: LoRA"
echo "  - 数据集: AmurBear/uav-flow3 (streaming)"
echo "  - 训练样本: 800"
echo "  - 验证样本: 200"
echo ""

# 启动训练
echo "启动训练..."
python3 -m starVLA.training.train_uav_vla \
    --config_yaml $CONFIG_FILE \
    framework.name=$MODEL \
    training_mode=$TRAIN_MODE

echo ""
echo "训练完成！"

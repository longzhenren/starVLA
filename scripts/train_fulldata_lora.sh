#!/bin/bash
# UAV-VLA Full-Data LoRA Fine-Tuning Script
# Copyright 2026 UAV-VLA Amur@BUAA-ColaLAB
# Data: /media/user/APP/parquet_files/ (330GB, 32 parquet shards)

set -e

echo "=========================================="
echo "UAV-VLA Full-Data LoRA Fine-Tuning"
echo "=========================================="

# HuggingFace mirror (for model downloads)
export HF_ENDPOINT=https://hf-mirror.com

# Check environment
echo "检查环境..."
python3 -c "import torch; print(f'PyTorch: {torch.__version__}')" || { echo "错误: PyTorch 未安装"; exit 1; }
python3 -c "import datasets; print(f'Datasets: {datasets.__version__}')" || { echo "错误: datasets 未安装"; exit 1; }

# Check data directory
DATA_DIR="/media/user/APP/parquet_files/"
if [ ! -d "$DATA_DIR" ]; then
    echo "错误: 数据目录不存在: $DATA_DIR"
    exit 1
fi
echo "数据目录: $DATA_DIR"
echo "Parquet 文件数: $(ls $DATA_DIR/*.parquet 2>/dev/null | wc -l)"

# Config
CONFIG_FILE="starVLA/config/training/uav_vla_fulldata.yaml"

echo ""
echo "配置信息:"
echo "  - 配置文件: $CONFIG_FILE"
echo "  - 模型: Qwen2.5-VL-3B + GR00T (FlowMatching)"
echo "  - 训练模式: LoRA (r=8, alpha=16)"
echo "  - 数据: 本地 parquet (全量, 330GB)"
echo "  - 训练步数: 10000"
echo "  - 梯度累积: 8 (等效 batch=8)"
echo "  - 评估间隔: 500 步"
echo ""

# Optional: override max_train_steps for smoke test
# Add --smoke_test flag to run only 100 steps
if [ "$1" == "--smoke_test" ]; then
    echo ">>> 烟雾测试模式: 仅运行 100 步 <<<"
    EXTRA_ARGS="trainer.max_train_steps=100 trainer.eval_interval=50 trainer.save_interval=100"
else
    EXTRA_ARGS=""
fi

# Launch training
echo "启动训练..."
python3 -m starVLA.training.train_uav_vla \
    --config_yaml $CONFIG_FILE \
    $EXTRA_ARGS

echo ""
echo "训练完成！"

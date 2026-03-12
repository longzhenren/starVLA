#!/bin/bash
# 启动Delta + Depth全量数据LoRA微调
# Start Delta + Depth Full-Data LoRA Fine-Tuning

set -e

# 配置
CONFIG_FILE="starVLA/config/training/uav_vla_delta_depth.yaml"
OUTPUT_DIR="outputs/uav_vla_delta_depth"
GPU_ID=0

echo "============================================================"
echo "Delta + Depth 全量数据LoRA微调"
echo "Delta + Depth Full-Data LoRA Fine-Tuning"
echo "============================================================"
echo "配置文件: $CONFIG_FILE"
echo "输出目录: $OUTPUT_DIR"
echo "GPU: $GPU_ID"
echo "============================================================"
echo ""

# 检查配置文件
if [ ! -f "$CONFIG_FILE" ]; then
    echo "错误: 配置文件不存在: $CONFIG_FILE"
    exit 1
fi

# 创建输出目录
mkdir -p "$OUTPUT_DIR"

# 激活conda环境并启动训练
source ~/miniconda3/etc/profile.d/conda.sh
conda activate uav-vla

# 设置GPU
export CUDA_VISIBLE_DEVICES=$GPU_ID

# 设置离线模式使用本地缓存的模型
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# 启动训练
echo "开始训练..."
python -m starVLA.training.train_uav_vla \
    --config_yaml "$CONFIG_FILE" \
    2>&1 | tee "$OUTPUT_DIR/train.log"

echo ""
echo "============================================================"
echo "训练完成"
echo "============================================================"
echo "日志文件: $OUTPUT_DIR/train.log"
echo "检查点: $OUTPUT_DIR/checkpoints/"
echo "============================================================"

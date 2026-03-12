#!/bin/bash
# VQ-VAE训练启动脚本

set -e

# 配置
DATA_ROOT="/root/shared-nvme/zhangzhibo/uav-flow3/data"
OUTPUT_DIR="/root/shared-nvme/zhangzhibo/vqvae_pretrain"
GPU_ID=3  # 使用GPU 3

# WandB配置
export WANDB_API_KEY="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"

# 激活conda环境
source /root/miniconda3/etc/profile.d/conda.sh
conda activate uav-vla

# 创建日志目录
mkdir -p logs/vqvae_pretrain

# 启动训练
CUDA_VISIBLE_DEVICES=$GPU_ID python scripts/train_vqvae.py \
    --data_root "$DATA_ROOT" \
    --output_dir "$OUTPUT_DIR" \
    --image_size 224 \
    --hidden_dim 512 \
    --num_layers 6 \
    --num_embeddings 512 \
    --batch_size 64 \
    --num_workers 8 \
    --num_epochs 100 \
    --learning_rate 1e-4 \
    --save_interval 10 \
    > logs/vqvae_pretrain/train_$(date +%Y%m%d_%H%M%S).log 2>&1 &

echo "VQ-VAE training started on GPU $GPU_ID"
echo "PID: $!"
echo "Log: logs/vqvae_pretrain/train_$(date +%Y%m%d_%H%M%S).log"

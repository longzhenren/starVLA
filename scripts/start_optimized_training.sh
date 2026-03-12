#!/bin/bash
# 启动优化后的训练（num_workers=22，VQ-VAE lazy loading）

set -e

# WandB配置
export WANDB_API_KEY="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"

# 激活conda环境
source /root/miniconda3/etc/profile.d/conda.sh
conda activate uav-vla

# 配置路径
CONFIG_PATH="/root/starVLA/starVLA/config/training/experiment_matrix_2026"
DATA_PATH="/root/shared-nvme/zhangzhibo/uav-flow3/data"

# 创建日志目录
mkdir -p logs/experiment_matrix_2026
mkdir -p logs/vqvae_pretrain

echo "=========================================="
echo "启动优化训练（num_workers=22）"
echo "=========================================="

# GPU 0: exp006 (Qwen3-2B, no depth, GR00T, PW)
echo "启动 exp006 on GPU 0..."
CUDA_VISIBLE_DEVICES=0 python -m starVLA.training.train_uav_vla_hydra \
    --config-path "$CONFIG_PATH" \
    --config-name exp006 \
    > logs/experiment_matrix_2026/exp006_$(date +%Y%m%d_%H%M%S).log 2>&1 &
echo "exp006 PID: $!"
sleep 3

# GPU 1: exp014 (Qwen3-4B, no depth, GR00T, PW)
echo "启动 exp014 on GPU 1..."
CUDA_VISIBLE_DEVICES=1 python -m starVLA.training.train_uav_vla_hydra \
    --config-path "$CONFIG_PATH" \
    --config-name exp014 \
    > logs/experiment_matrix_2026/exp014_$(date +%Y%m%d_%H%M%S).log 2>&1 &
echo "exp014 PID: $!"
sleep 3

# GPU 2: exp022 (Qwen2.5-3B, no depth, GR00T, PW)
echo "启动 exp022 on GPU 2..."
CUDA_VISIBLE_DEVICES=2 python -m starVLA.training.train_uav_vla_hydra \
    --config-path "$CONFIG_PATH" \
    --config-name exp022 \
    > logs/experiment_matrix_2026/exp022_$(date +%Y%m%d_%H%M%S).log 2>&1 &
echo "exp022 PID: $!"
sleep 3

# GPU 3: VQ-VAE训练（优化版：lazy loading + num_workers=22）
echo "启动 VQ-VAE训练 on GPU 3（lazy loading）..."
CUDA_VISIBLE_DEVICES=3 python scripts/train_vqvae.py \
    --data_root "$DATA_PATH" \
    --output_dir "/root/shared-nvme/zhangzhibo/vqvae_pretrain" \
    --image_size 224 \
    --hidden_dim 512 \
    --num_layers 6 \
    --num_embeddings 512 \
    --batch_size 32 \
    --num_workers 22 \
    --num_epochs 100 \
    --learning_rate 1e-4 \
    --save_interval 10 \
    > logs/vqvae_pretrain/train_$(date +%Y%m%d_%H%M%S).log 2>&1 &
echo "VQ-VAE PID: $!"

echo ""
echo "=========================================="
echo "所有任务已启动（优化配置）"
echo "=========================================="
echo "配置："
echo "  - num_workers: 22 (总共88个workers)"
echo "  - VQ-VAE: lazy loading（按需加载）"
echo ""
echo "GPU分配："
echo "  GPU 0: exp006 (Qwen3-2B, no depth)"
echo "  GPU 1: exp014 (Qwen3-4B, no depth)"
echo "  GPU 2: exp022 (Qwen2.5-3B, no depth)"
echo "  GPU 3: VQ-VAE训练"
echo ""
echo "查看日志："
echo "  exp006: tail -f logs/experiment_matrix_2026/exp006_*.log"
echo "  exp014: tail -f logs/experiment_matrix_2026/exp014_*.log"
echo "  exp022: tail -f logs/experiment_matrix_2026/exp022_*.log"
echo "  VQ-VAE: tail -f logs/vqvae_pretrain/train_*.log"
echo "=========================================="

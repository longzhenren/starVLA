#!/usr/bin/env python3
"""
为所有depth实验添加depth_expert配置
"""

import yaml
from pathlib import Path

# VQ-VAE checkpoint路径
VQVAE_CHECKPOINT = "/root/shared-nvme/zhangzhibo/vqvae-ckpt/best_model.pth"

# 实验配置：exp_id -> rgb_dim
DEPTH_EXPERIMENTS = {
    # Qwen3-2B (rgb_dim=1536)
    'exp001': 1536,
    'exp002': 1536,
    'exp003': 1536,
    'exp004': 1536,

    # Qwen3-4B (rgb_dim=2048)
    'exp009': 2048,
    'exp010': 2048,
    'exp011': 2048,
    'exp012': 2048,

    # Qwen2.5-3B (rgb_dim=2048)
    'exp017': 2048,
    'exp018': 2048,
    'exp019': 2048,
    'exp020': 2048,
}

# Depth-Expert配置模板
DEPTH_EXPERT_CONFIG = {
    'enabled': True,
    'pretrained_encoder': VQVAE_CHECKPOINT,
    'depth_dim': 512,
    'num_depth_tokens': 16,
    'num_codebook_entries': 512,
    'num_layers': 3,
    'num_heads': 8,
    'dropout': 0.1,
    'use_time_conditioning': False,
}

def add_depth_expert_config(exp_id, rgb_dim, config_dir):
    """为实验添加depth_expert配置"""
    config_path = config_dir / f"{exp_id}.yaml"

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # 添加depth_expert配置
    depth_expert_config = DEPTH_EXPERT_CONFIG.copy()
    depth_expert_config['rgb_dim'] = rgb_dim
    config['depth_expert'] = depth_expert_config

    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    print(f"✓ {exp_id}: 添加depth_expert配置 (rgb_dim={rgb_dim})")

def main():
    config_dir = Path("/root/starVLA/starVLA/config/training/experiment_matrix_2026")

    print("为所有depth实验添加depth_expert配置...")
    print(f"VQ-VAE checkpoint: {VQVAE_CHECKPOINT}")
    print()

    for exp_id, rgb_dim in sorted(DEPTH_EXPERIMENTS.items()):
        add_depth_expert_config(exp_id, rgb_dim, config_dir)

    print()
    print(f"完成！共配置了 {len(DEPTH_EXPERIMENTS)} 个depth实验")

if __name__ == "__main__":
    main()

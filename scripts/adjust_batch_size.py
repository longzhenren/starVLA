#!/usr/bin/env python3
"""
调整batch_size以避免OOM
根据模型大小设置合适的batch_size
"""

import yaml
from pathlib import Path

# 实验ID和对应的batch_size
BATCH_SIZE_CONFIG = {
    # Qwen2.5-3B depth实验 - 减小batch_size
    'exp017': 16,  # GR00T + PWVA
    'exp018': 16,  # GR00T + PW
    'exp019': 16,  # OFT + PWVA
    'exp020': 16,  # OFT + PW

    # Qwen3-4B depth实验 - 更小的batch_size
    'exp009': 12,  # GR00T + PWVA
    'exp010': 12,  # GR00T + PW
    'exp011': 12,  # OFT + PWVA
    'exp012': 12,  # OFT + PW

    # Qwen3-2B depth实验 - 可以用较大的batch_size
    'exp001': 20,  # GR00T + PWVA
    'exp002': 20,  # GR00T + PW
    'exp003': 20,  # OFT + PWVA
    'exp004': 20,  # OFT + PW
}

def update_batch_size(exp_id, batch_size, config_dir):
    """更新实验的batch_size"""
    config_path = config_dir / f"{exp_id}.yaml"

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # 更新batch_size
    if 'datasets' in config and 'vla_data' in config['datasets']:
        old_bs = config['datasets']['vla_data']['per_device_batch_size']
        config['datasets']['vla_data']['per_device_batch_size'] = batch_size

        with open(config_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)

        print(f"✓ {exp_id}: {old_bs} → {batch_size}")

def main():
    config_dir = Path("/root/starVLA/starVLA/config/training/experiment_matrix_2026")

    print("调整batch_size以避免OOM...")
    print()

    for exp_id, batch_size in sorted(BATCH_SIZE_CONFIG.items()):
        update_batch_size(exp_id, batch_size, config_dir)

    print()
    print(f"完成！共调整了 {len(BATCH_SIZE_CONFIG)} 个实验的batch_size")

if __name__ == "__main__":
    main()

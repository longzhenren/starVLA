#!/usr/bin/env python3
# Fix all experiment configs with correct settings

import yaml
from pathlib import Path

def fix_config(config_path: Path):
    """Fix a single config file."""
    print(f"Fixing {config_path.name}...")

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    exp_id = config_path.stem  # e.g., "exp005"

    # 1. Fix data path - add /data subdirectory (both locations)
    if 'data' in config:
        config['data']['data_root_dir'] = '/root/shared-nvme/zhangzhibo/uav-flow3/data/'

    # Also fix datasets.vla_data.data_dir (this is what the loader actually uses!)
    if 'datasets' in config and 'vla_data' in config['datasets']:
        config['datasets']['vla_data']['data_dir'] = '/root/shared-nvme/zhangzhibo/uav-flow3/data/'

    # 2. Fix checkpoint save path
    config['run_root_dir'] = f'/root/shared-nvme/zhangzhibo/vla_ckpt/{exp_id}'

    # 3. Set save_interval to 2000
    if 'trainer' not in config:
        config['trainer'] = {}
    config['trainer']['save_interval'] = 2000
    config['trainer']['eval_interval'] = 2000

    # 4. Increase batch size to 16 for Qwen2.5-3B models (exp017-024)
    exp_num = int(exp_id.replace('exp', ''))
    if exp_num >= 17:  # Qwen2.5-3B models
        if 'datasets' in config and 'vla_data' in config['datasets']:
            config['datasets']['vla_data']['per_device_batch_size'] = 16
            print(f"  → Set batch_size=16 for {exp_id} (Qwen2.5-3B)")

    # 5. Ensure using all data
    if 'datasets' in config and 'vla_data' in config['datasets']:
        config['datasets']['vla_data']['max_train_samples'] = None

    # Save updated config
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    print(f"  ✅ Fixed {config_path.name}")

def main():
    config_dir = Path('/root/starVLA/starVLA/config/training/experiment_matrix_2026')
    exp_files = sorted(config_dir.glob('exp[0-9][0-9][0-9].yaml'))

    print(f"Fixing {len(exp_files)} experiment configs...")
    print("=" * 60)

    for exp_file in exp_files:
        try:
            fix_config(exp_file)
        except Exception as e:
            print(f"  ❌ Failed to fix {exp_file.name}: {e}")

    print("=" * 60)
    print(f"✅ Fixed {len(exp_files)} configs")
    print("\nChanges applied:")
    print("1. Data path: /root/shared-nvme/zhangzhibo/uav-flow3/data/")
    print("2. Checkpoint path: /root/shared-nvme/zhangzhibo/vla_ckpt/{exp_id}")
    print("3. Save interval: 2000 steps")
    print("4. Batch size: 16 for Qwen2.5-3B models (exp017-024)")
    print("5. Using all training data (max_train_samples=None)")

if __name__ == '__main__':
    main()

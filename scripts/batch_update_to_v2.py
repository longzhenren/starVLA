#!/usr/bin/env python3
# Batch update experiment configs to V2

import yaml
import sys
from pathlib import Path

def update_config_to_v2(config_path: Path):
    """Update a single config file to V2."""
    print(f"Updating {config_path.name}...")

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Update data configuration
    if 'data' not in config:
        config['data'] = {}

    # V2 data settings
    config['data']['dataset_type'] = 'hf_uav_v2'
    config['data']['data_root_dir'] = '/root/shared-nvme/zhangzhibo/uav-flow3'  # FIX: Update data path
    config['data']['horizon'] = 16  # Increased from 10
    config['data']['history_window'] = 4  # NEW
    config['data']['stride'] = 1
    config['data']['enable_tail_padding'] = True  # NEW
    config['data']['normalize_actions'] = True  # NEW
    config['data']['compute_global_stats'] = True  # NEW

    # Update model configuration
    if 'model' not in config:
        config['model'] = {}

    config['model']['history_window'] = 4  # NEW
    config['model']['use_history_projection'] = False  # NEW

    # Update framework configuration (nested structure)
    if 'framework' in config:
        if 'action_model' in config['framework']:
            config['framework']['action_model']['action_horizon'] = 16  # Increased from 5/10
            if 'future_action_window_size' in config['framework']['action_model']:
                config['framework']['action_model']['future_action_window_size'] = 16
            if 'num_actions_chunk' in config['framework']['action_model']:
                config['framework']['action_model']['num_actions_chunk'] = 16

    # Update trainer configuration
    if 'trainer' not in config:
        config['trainer'] = {}

    # Keep existing gradient_clipping or set to 0.6
    if 'gradient_clipping' not in config['trainer']:
        config['trainer']['gradient_clipping'] = 0.6

    # Update loss configuration
    if 'loss_config' not in config:
        config['loss_config'] = {}

    config['loss_config']['use_masked_loss'] = True  # NEW

    # Update inference configuration
    if 'inference' not in config:
        config['inference'] = {}

    config['inference']['enable_temporal_integration'] = True  # NEW
    config['inference']['weight_mode'] = 'linear_decay'  # NEW
    config['inference']['decay_rate'] = 0.3  # NEW

    # Add V2 marker
    if 'experiment' not in config:
        config['experiment'] = {}
    config['experiment']['version'] = 'v2.0'

    # Save updated config
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    print(f"  ✅ Updated {config_path.name}")

def main():
    config_dir = Path('/root/starVLA/starVLA/config/training/experiment_matrix_2026')

    # Find all exp*.yaml files (excluding exp_v2_example.yaml and exp006_test.yaml)
    exp_files = sorted(config_dir.glob('exp[0-9][0-9][0-9].yaml'))

    print(f"Found {len(exp_files)} experiment configs to update")
    print("=" * 60)

    for exp_file in exp_files:
        try:
            update_config_to_v2(exp_file)
        except Exception as e:
            print(f"  ❌ Failed to update {exp_file.name}: {e}")

    print("=" * 60)
    print(f"✅ Updated {len(exp_files)} configs to V2")
    print("\nNext steps:")
    print("1. Compute global statistics")
    print("2. Test V2 components")
    print("3. Start training")

if __name__ == '__main__':
    main()

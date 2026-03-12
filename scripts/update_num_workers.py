#!/usr/bin/env python3
# Update num_workers to 18 in all experiment configs

import yaml
from pathlib import Path

def update_num_workers(config_path: Path):
    """Update num_workers to 18."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Update num_workers in datasets.vla_data
    if 'datasets' in config and 'vla_data' in config['datasets']:
        config['datasets']['vla_data']['num_workers'] = 18
        print(f"✅ Updated {config_path.name}: num_workers=18")

    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

def main():
    config_dir = Path('/root/starVLA/starVLA/config/training/experiment_matrix_2026')
    exp_files = sorted(config_dir.glob('exp[0-9][0-9][0-9].yaml'))

    print(f"Updating num_workers in {len(exp_files)} configs...")
    for exp_file in exp_files:
        update_num_workers(exp_file)

    print(f"\n✅ Updated {len(exp_files)} configs")

if __name__ == '__main__':
    main()

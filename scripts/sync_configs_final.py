#!/usr/bin/env python3
"""
最终配置同步脚本
统一所有实验配置：streaming=false, num_workers=2, prefetch_factor=64
"""

import yaml
from pathlib import Path

# 所有实验ID
ALL_EXPERIMENTS = [
    'exp001', 'exp002', 'exp003', 'exp004',  # Qwen3-2B depth
    'exp005', 'exp006', 'exp007', 'exp008',  # Qwen3-2B nodepth
    'exp009', 'exp010', 'exp011', 'exp012',  # Qwen3-4B depth
    'exp013', 'exp014', 'exp015', 'exp016',  # Qwen3-4B nodepth
    'exp017', 'exp018', 'exp019', 'exp020',  # Qwen2.5-3B depth
    'exp021', 'exp022', 'exp023', 'exp024',  # Qwen2.5-3B nodepth
]

# Depth实验列表
DEPTH_EXPERIMENTS = [
    'exp001', 'exp002', 'exp003', 'exp004',
    'exp009', 'exp010', 'exp011', 'exp012',
    'exp017', 'exp018', 'exp019', 'exp020',
]

def update_config(exp_id, config_dir):
    """统一配置为V2标准：streaming=false, num_workers=2"""
    config_path = config_dir / f"{exp_id}.yaml"

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # 更新datasets.vla_data配置
    if 'datasets' in config and 'vla_data' in config['datasets']:
        vla_data = config['datasets']['vla_data']
        vla_data['streaming'] = False
        vla_data['num_workers'] = 2
        vla_data['prefetch_factor'] = 64
        vla_data['shuffle_trajectories'] = False

        # 确保有dataset_py字段
        if 'dataset_py' not in vla_data:
            vla_data['dataset_py'] = 'hf_uav_datasets'

        # 设置depth标志
        if exp_id in DEPTH_EXPERIMENTS:
            vla_data['use_depth'] = True
        else:
            vla_data['use_depth'] = False

    # 更新framework.qwenvl.use_depth
    if 'framework' in config and 'qwenvl' in config['framework']:
        if exp_id in DEPTH_EXPERIMENTS:
            config['framework']['qwenvl']['use_depth'] = True
        else:
            config['framework']['qwenvl']['use_depth'] = False

    # 写回配置文件
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    depth_flag = "depth" if exp_id in DEPTH_EXPERIMENTS else "nodepth"
    print(f"✓ {exp_id} ({depth_flag}): streaming=false, num_workers=2, prefetch_factor=64")

def main():
    config_dir = Path("/root/starVLA/starVLA/config/training/experiment_matrix_2026")

    print("=" * 60)
    print("统一所有实验配置为V2标准")
    print("streaming=false, num_workers=2, prefetch_factor=64")
    print("=" * 60)
    print()

    for exp_id in ALL_EXPERIMENTS:
        update_config(exp_id, config_dir)

    print()
    print("=" * 60)
    print(f"完成！共更新了 {len(ALL_EXPERIMENTS)} 个实验配置")
    print("=" * 60)

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
统一所有实验配置为V2数据集配置
- streaming=false
- num_workers=2
- prefetch_factor=64
- 有horizon和history_window
- depth实验与对应的nodepth实验配置一致（除了use_depth）
"""

import yaml
import os
from pathlib import Path

# 配置对应关系：depth实验 -> nodepth实验
DEPTH_TO_NODEPTH_MAPPING = {
    # Qwen3-2B系列
    'exp001': 'exp005',  # GR00T + PWVA
    'exp002': 'exp006',  # GR00T + PW
    'exp003': 'exp007',  # OFT + PWVA
    'exp004': 'exp008',  # OFT + PW

    # Qwen3-4B系列
    'exp009': 'exp013',  # GR00T + PWVA
    'exp010': 'exp014',  # GR00T + PW
    'exp011': 'exp015',  # OFT + PWVA
    'exp012': 'exp016',  # OFT + PW

    # Qwen2.5-3B系列
    'exp017': 'exp021',  # GR00T + PWVA
    'exp018': 'exp022',  # GR00T + PW
    'exp019': 'exp023',  # OFT + PWVA
    'exp020': 'exp024',  # OFT + PW
}

# 标准V2配置参数
V2_CONFIG = {
    'streaming': False,
    'num_workers': 2,
    'prefetch_factor': 64,
    'shuffle_trajectories': False,
}

def update_config_to_v2(config):
    """将配置更新为V2标准"""
    # 更新datasets.vla_data配置
    if 'datasets' in config and 'vla_data' in config['datasets']:
        vla_data = config['datasets']['vla_data']
        vla_data['streaming'] = V2_CONFIG['streaming']
        vla_data['num_workers'] = V2_CONFIG['num_workers']
        vla_data['prefetch_factor'] = V2_CONFIG['prefetch_factor']
        vla_data['shuffle_trajectories'] = V2_CONFIG['shuffle_trajectories']

        # 确保有dataset_py字段
        if 'dataset_py' not in vla_data:
            vla_data['dataset_py'] = 'hf_uav_datasets'

    # 确保有data配置（V2数据集特征）
    if 'data' not in config:
        config['data'] = {}

    data_config = config['data']
    if 'horizon' not in data_config:
        data_config['horizon'] = 16
    if 'history_window' not in data_config:
        data_config['history_window'] = 4
    if 'stride' not in data_config:
        data_config['stride'] = 1
    if 'use_delta_pos' not in data_config:
        data_config['use_delta_pos'] = True
    if 'use_delta_att' not in data_config:
        data_config['use_delta_att'] = True
    if 'enable_tail_padding' not in data_config:
        data_config['enable_tail_padding'] = True
    if 'normalize_actions' not in data_config:
        data_config['normalize_actions'] = True
    if 'compute_global_stats' not in data_config:
        data_config['compute_global_stats'] = True
    if 'dataset_type' not in data_config:
        data_config['dataset_type'] = 'hf_uav_v2'

    return config

def sync_nodepth_config(exp_id, config_dir):
    """同步nodepth配置为V2标准"""
    config_path = config_dir / f"{exp_id}.yaml"

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # 更新为V2配置
    config = update_config_to_v2(config)

    # 写回配置文件
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    print(f"✓ Updated {exp_id} to V2 config")
    print(f"  - streaming: {config['datasets']['vla_data']['streaming']}")
    print(f"  - num_workers: {config['datasets']['vla_data']['num_workers']}")
    print(f"  - prefetch_factor: {config['datasets']['vla_data']['prefetch_factor']}")
    print(f"  - batch_size: {config['datasets']['vla_data']['per_device_batch_size']}")
    print()

def sync_depth_config(depth_exp, nodepth_exp, config_dir):
    """同步depth配置与nodepth配置"""
    nodepth_config_path = config_dir / f"{nodepth_exp}.yaml"
    depth_config_path = config_dir / f"{depth_exp}.yaml"

    # 读取nodepth配置
    with open(nodepth_config_path, 'r') as f:
        nodepth_config = yaml.safe_load(f)

    # 读取当前depth配置（获取run_id）
    with open(depth_config_path, 'r') as f:
        depth_config = yaml.safe_load(f)

    # 复制nodepth配置
    new_depth_config = nodepth_config.copy()

    # 修改depth相关字段
    new_depth_config['run_id'] = depth_config['run_id']  # 保持原有run_id
    new_depth_config['run_root_dir'] = depth_config['run_root_dir']  # 保持原有run_root_dir

    # 设置use_depth=true
    new_depth_config['framework']['qwenvl']['use_depth'] = True
    new_depth_config['datasets']['vla_data']['use_depth'] = True

    # 写入新的depth配置
    with open(depth_config_path, 'w') as f:
        yaml.dump(new_depth_config, f, default_flow_style=False, sort_keys=False)

    print(f"✓ Synced {depth_exp} with {nodepth_exp}")
    print(f"  - streaming: {new_depth_config['datasets']['vla_data']['streaming']}")
    print(f"  - num_workers: {new_depth_config['datasets']['vla_data']['num_workers']}")
    print(f"  - batch_size: {new_depth_config['datasets']['vla_data']['per_device_batch_size']}")
    print(f"  - use_depth: {new_depth_config['framework']['qwenvl']['use_depth']}")
    print()

def main():
    config_dir = Path("/root/starVLA/starVLA/config/training/experiment_matrix_2026")

    print("=" * 60)
    print("统一所有实验配置为V2数据集配置")
    print("=" * 60)
    print()

    # 第一步：更新所有nodepth实验为V2配置
    print("第一步：更新所有nodepth实验为V2配置\n")

    all_nodepth_exps = set(DEPTH_TO_NODEPTH_MAPPING.values())
    for exp_id in sorted(all_nodepth_exps):
        sync_nodepth_config(exp_id, config_dir)

    # 第二步：同步所有depth实验配置
    print("\n第二步：同步所有depth实验配置\n")

    for depth_exp, nodepth_exp in sorted(DEPTH_TO_NODEPTH_MAPPING.items()):
        sync_depth_config(depth_exp, nodepth_exp, config_dir)

    print("=" * 60)
    print(f"完成！共更新了 {len(all_nodepth_exps)} 个nodepth实验配置")
    print(f"完成！共同步了 {len(DEPTH_TO_NODEPTH_MAPPING)} 个depth实验配置")
    print("=" * 60)

if __name__ == "__main__":
    main()

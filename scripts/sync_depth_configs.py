#!/usr/bin/env python3
"""
同步depth实验配置与对应的nodepth实验配置
确保除了use_depth之外，其他所有配置都一致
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

    # 打印关键配置差异
    print(f"  - streaming: {new_depth_config['datasets']['vla_data'].get('streaming', 'N/A')}")
    print(f"  - batch_size: {new_depth_config['datasets']['vla_data']['per_device_batch_size']}")
    print(f"  - num_workers: {new_depth_config['datasets']['vla_data'].get('num_workers', 'N/A')}")
    print(f"  - use_depth: {new_depth_config['framework']['qwenvl']['use_depth']}")
    print()

def main():
    config_dir = Path("/root/starVLA/starVLA/config/training/experiment_matrix_2026")

    print("开始同步depth实验配置...\n")

    for depth_exp, nodepth_exp in DEPTH_TO_NODEPTH_MAPPING.items():
        sync_depth_config(depth_exp, nodepth_exp, config_dir)

    print(f"完成！共同步了 {len(DEPTH_TO_NODEPTH_MAPPING)} 个depth实验配置")

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
简化版配置同步脚本
按照已经成功训练的exp005-008配置来统一所有实验
"""

import yaml
from pathlib import Path

# 配置对应关系
DEPTH_TO_NODEPTH = {
    'exp001': 'exp005', 'exp002': 'exp006', 'exp003': 'exp007', 'exp004': 'exp008',
    'exp009': 'exp013', 'exp010': 'exp014', 'exp011': 'exp015', 'exp012': 'exp016',
    'exp017': 'exp021', 'exp018': 'exp022', 'exp019': 'exp023', 'exp020': 'exp024',
}

def sync_depth_with_nodepth(depth_exp, nodepth_exp, config_dir):
    """将depth配置与nodepth配置同步（除了use_depth）"""
    nodepth_path = config_dir / f"{nodepth_exp}.yaml"
    depth_path = config_dir / f"{depth_exp}.yaml"

    with open(nodepth_path, 'r') as f:
        nodepth_config = yaml.safe_load(f)
    with open(depth_path, 'r') as f:
        depth_config = yaml.safe_load(f)

    # 复制nodepth配置
    new_config = nodepth_config.copy()

    # 保持depth实验的run_id和run_root_dir
    new_config['run_id'] = depth_config['run_id']
    new_config['run_root_dir'] = depth_config['run_root_dir']

    # 设置use_depth=true
    new_config['framework']['qwenvl']['use_depth'] = True
    new_config['datasets']['vla_data']['use_depth'] = True

    with open(depth_path, 'w') as f:
        yaml.dump(new_config, f, default_flow_style=False, sort_keys=False)

    print(f"✓ {depth_exp} synced with {nodepth_exp} (use_depth=true)")

def main():
    config_dir = Path("/root/starVLA/starVLA/config/training/experiment_matrix_2026")

    print("同步所有depth实验配置...\n")

    for depth_exp, nodepth_exp in sorted(DEPTH_TO_NODEPTH.items()):
        sync_depth_with_nodepth(depth_exp, nodepth_exp, config_dir)

    print(f"\n完成！共同步了 {len(DEPTH_TO_NODEPTH)} 个depth实验配置")

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
创建Phase 3可视化图表
Create Phase 3 visualization charts
"""

import re
import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

def extract_training_history(log_file):
    """提取完整训练历史"""
    if not log_file.exists():
        return None

    steps = []
    ndtw_values = []
    ate_values = []
    fde_values = []
    loss_values = []

    with open(log_file, 'r') as f:
        current_step = 0
        for line in f:
            # 提取step
            step_match = re.search(r'Step (\d+)/', line)
            if step_match:
                current_step = int(step_match.group(1))

            # 提取loss
            loss_match = re.search(r'loss=([0-9.]+)', line)
            if loss_match and current_step > 0:
                loss_values.append((current_step, float(loss_match.group(1))))

            # 提取NDTW
            if 'eval/ndtw_mean' in line:
                try:
                    ndtw = float(line.split('eval/ndtw_mean')[1].split()[0].replace('=', '').replace(',', ''))
                    steps.append(current_step)
                    ndtw_values.append(ndtw)
                except:
                    pass

            # 提取ATE
            if 'eval/ate_mean' in line:
                try:
                    ate = float(line.split('eval/ate_mean')[1].split()[0].replace('=', '').replace(',', ''))
                    if len(ate_values) < len(ndtw_values):
                        ate_values.append(ate)
                except:
                    pass

            # 提取FDE
            if 'eval/fde_mean' in line:
                try:
                    fde = float(line.split('eval/fde_mean')[1].split()[0].replace('=', '').replace(',', ''))
                    if len(fde_values) < len(ndtw_values):
                        fde_values.append(fde)
                except:
                    pass

    return {
        'eval_steps': steps,
        'ndtw': ndtw_values,
        'ate': ate_values,
        'fde': fde_values,
        'loss': loss_values,
    }

def plot_training_curves(exp_name, history, output_dir):
    """绘制训练曲线"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 创建2x2子图
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f'{exp_name} Training Curves', fontsize=16)

    # NDTW曲线
    if history['ndtw']:
        axes[0, 0].plot(history['eval_steps'], history['ndtw'], 'b-', linewidth=2)
        axes[0, 0].set_xlabel('Training Steps')
        axes[0, 0].set_ylabel('NDTW')
        axes[0, 0].set_title('NDTW (Normalized DTW)')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].axhline(y=max(history['ndtw']), color='r', linestyle='--', alpha=0.5, label=f'Best: {max(history["ndtw"]):.5f}')
        axes[0, 0].legend()

    # ATE曲线
    if history['ate'] and len(history['ate']) == len(history['eval_steps']):
        axes[0, 1].plot(history['eval_steps'], history['ate'], 'g-', linewidth=2)
        axes[0, 1].set_xlabel('Training Steps')
        axes[0, 1].set_ylabel('ATE (m)')
        axes[0, 1].set_title('Absolute Trajectory Error')
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].axhline(y=min(history['ate']), color='r', linestyle='--', alpha=0.5, label=f'Best: {min(history["ate"]):.4f}')
        axes[0, 1].legend()

    # FDE曲线
    if history['fde'] and len(history['fde']) == len(history['eval_steps']):
        axes[1, 0].plot(history['eval_steps'], history['fde'], 'orange', linewidth=2)
        axes[1, 0].set_xlabel('Training Steps')
        axes[1, 0].set_ylabel('FDE (m)')
        axes[1, 0].set_title('Final Displacement Error')
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].axhline(y=min(history['fde']), color='r', linestyle='--', alpha=0.5, label=f'Best: {min(history["fde"]):.4f}')
        axes[1, 0].legend()

    # Loss曲线
    if history['loss']:
        loss_steps, loss_vals = zip(*history['loss'])
        axes[1, 1].plot(loss_steps, loss_vals, 'purple', linewidth=1, alpha=0.7)
        axes[1, 1].set_xlabel('Training Steps')
        axes[1, 1].set_ylabel('Loss')
        axes[1, 1].set_title('Training Loss')
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].set_yscale('log')

    plt.tight_layout()
    output_file = output_dir / f'{exp_name}_curves.png'
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"✓ 保存图表: {output_file}")

def main():
    """主函数"""
    experiments = {
        'phase3_compare_6k': 'outputs/phase3_logs/phase3_compare_6k_final.log',
        'phase3_full_10k': 'outputs/phase3_logs/phase3_full_10k.log',
    }

    output_dir = Path('outputs/phase3_visualizations')

    for exp_name, log_path in experiments.items():
        log_file = Path(log_path)
        if log_file.exists():
            print(f"\n处理 {exp_name}...")
            history = extract_training_history(log_file)
            if history and history['ndtw']:
                plot_training_curves(exp_name, history, output_dir)

                # 保存数据
                data_file = output_dir / f'{exp_name}_data.json'
                with open(data_file, 'w') as f:
                    json.dump(history, f, indent=2)
                print(f"✓ 保存数据: {data_file}")
            else:
                print(f"⚠ {exp_name}: 没有找到评估数据")

if __name__ == "__main__":
    main()

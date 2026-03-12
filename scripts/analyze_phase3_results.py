#!/usr/bin/env python3
"""
Phase 3 结果深度分析
Deep analysis of Phase 3 results
"""

import re
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

def extract_training_curve(log_file):
    """提取训练曲线"""
    if not log_file.exists():
        return None

    steps = []
    ndtw_values = []
    ate_values = []
    fde_values = []

    with open(log_file, 'r') as f:
        for line in f:
            # 提取step
            step_match = re.search(r'Step (\d+)/', line)
            if step_match:
                current_step = int(step_match.group(1))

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
                    ate_values.append(ate)
                except:
                    pass

            # 提取FDE
            if 'eval/fde_mean' in line:
                try:
                    fde = float(line.split('eval/fde_mean')[1].split()[0].replace('=', '').replace(',', ''))
                    fde_values.append(fde)
                except:
                    pass

    return {
        'steps': steps,
        'ndtw': ndtw_values,
        'ate': ate_values,
        'fde': fde_values,
    }

def analyze_phase3():
    """分析Phase 3结果"""
    experiments = {
        'phase3_full_10k': 'outputs/phase3_logs/phase3_full_10k.log',
        'phase3_compare_6k': 'outputs/phase3_logs/phase3_compare_6k_final.log',
        'phase3_compare_8k': 'outputs/phase3_logs/phase3_compare_8k_final.log',
        'phase3_eval_500': 'outputs/phase3_logs/phase3_eval_500_final.log',
    }

    results = {}

    for exp_name, log_path in experiments.items():
        log_file = Path(log_path)
        if log_file.exists():
            curve = extract_training_curve(log_file)
            if curve and curve['ndtw']:
                results[exp_name] = {
                    'final_ndtw': curve['ndtw'][-1] if curve['ndtw'] else None,
                    'final_ate': curve['ate'][-1] if curve['ate'] else None,
                    'final_fde': curve['fde'][-1] if curve['fde'] else None,
                    'best_ndtw': max(curve['ndtw']) if curve['ndtw'] else None,
                    'curve': curve,
                }

    # 保存结果
    output_file = Path("outputs/phase3_analysis.json")
    with open(output_file, 'w') as f:
        # 移除curve以便保存
        save_results = {k: {kk: vv for kk, vv in v.items() if kk != 'curve'}
                       for k, v in results.items()}
        json.dump(save_results, f, indent=2)

    # 打印摘要
    print("=" * 80)
    print("Phase 3 结果分析")
    print("=" * 80)

    for exp_name, data in results.items():
        print(f"\n{exp_name}:")
        print(f"  最终NDTW: {data['final_ndtw']:.5f}")
        print(f"  最佳NDTW: {data['best_ndtw']:.5f}")
        print(f"  最终ATE: {data['final_ate']:.4f}")
        print(f"  最终FDE: {data['final_fde']:.4f}")

    # 与Phase 1+2对比
    print("\n" + "=" * 80)
    print("与Phase 1+2最优结果对比 (NDTW=0.7433)")
    print("=" * 80)

    baseline = 0.7433
    for exp_name, data in results.items():
        if data['final_ndtw']:
            diff = (data['final_ndtw'] - baseline) / baseline * 100
            print(f"{exp_name}: {diff:+.2f}%")

    return results

if __name__ == "__main__":
    analyze_phase3()

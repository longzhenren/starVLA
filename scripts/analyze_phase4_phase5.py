#!/usr/bin/env python3
"""
Phase 4 和 Phase 5 分析框架
Analysis framework for Phase 4 and Phase 5
"""

import json
import re
from pathlib import Path
from datetime import datetime

def extract_metrics_from_log(log_file):
    """从日志文件提取指标"""
    if not log_file.exists():
        return None

    metrics = {
        'ndtw': [],
        'ate': [],
        'fde': [],
        'steps': [],
    }

    with open(log_file, 'r') as f:
        current_step = 0
        for line in f:
            # 提取step
            step_match = re.search(r'Step (\d+)/', line)
            if step_match:
                current_step = int(step_match.group(1))

            # 提取NDTW
            if 'eval/ndtw_mean' in line:
                try:
                    ndtw = float(line.split('eval/ndtw_mean')[1].split()[0].replace('=', '').replace(',', ''))
                    metrics['steps'].append(current_step)
                    metrics['ndtw'].append(ndtw)
                except:
                    pass

            # 提取ATE
            if 'eval/ate_mean' in line:
                try:
                    ate = float(line.split('eval/ate_mean')[1].split()[0].replace('=', '').replace(',', ''))
                    if len(metrics['ate']) < len(metrics['ndtw']):
                        metrics['ate'].append(ate)
                except:
                    pass

            # 提取FDE
            if 'eval/fde_mean' in line:
                try:
                    fde = float(line.split('eval/fde_mean')[1].split()[0].replace('=', '').replace(',', ''))
                    if len(metrics['fde']) < len(metrics['ndtw']):
                        metrics['fde'].append(fde)
                except:
                    pass

    if metrics['ndtw']:
        return {
            'final_ndtw': metrics['ndtw'][-1],
            'best_ndtw': max(metrics['ndtw']),
            'final_ate': metrics['ate'][-1] if metrics['ate'] else None,
            'final_fde': metrics['fde'][-1] if metrics['fde'] else None,
            'history': metrics,
        }

    return None

def analyze_phase4_depth_experiments():
    """分析Phase 4深度实验"""
    experiments = {
        'phase4_depth_no_time': {
            'name': 'Depth Expert (No Time)',
            'log': 'outputs/phase4_logs/phase4_depth_no_time_final.log',
            'description': '深度专家模块，无时间条件',
        },
        'phase4_depth_with_time': {
            'name': 'Depth Expert (With Time)',
            'log': 'outputs/phase4_logs/phase4_depth_with_time_final.log',
            'description': '深度专家模块，有时间条件',
        },
    }

    results = {}
    for exp_id, exp_info in experiments.items():
        log_file = Path(exp_info['log'])
        metrics = extract_metrics_from_log(log_file)
        if metrics:
            results[exp_id] = {
                'name': exp_info['name'],
                'description': exp_info['description'],
                'metrics': metrics,
            }

    return results

def analyze_phase5_pva_va_comparison():
    """分析Phase 5 PVA vs VA对比"""
    experiments = {
        'phase5_pva_gr00t_4k': {
            'name': 'GR00T PVA (4K)',
            'mode': 'PVA',
            'model': 'GR00T',
            'steps': 4000,
            'log': 'outputs/phase5_logs/phase5_pva_gr00t_4k_final.log',
        },
        'phase5_va_gr00t_4k': {
            'name': 'GR00T VA (4K)',
            'mode': 'VA',
            'model': 'GR00T',
            'steps': 4000,
            'log': 'outputs/phase5_logs/phase5_va_gr00t_4k_final.log',
        },
        'phase5_pva_gr00t_10k': {
            'name': 'GR00T PVA (10K)',
            'mode': 'PVA',
            'model': 'GR00T',
            'steps': 10000,
            'log': 'outputs/phase5_logs/phase5_pva_gr00t_10k_final.log',
        },
        'phase5_va_gr00t_10k': {
            'name': 'GR00T VA (10K)',
            'mode': 'VA',
            'model': 'GR00T',
            'steps': 10000,
            'log': 'outputs/phase5_logs/phase5_va_gr00t_10k_final.log',
        },
        'phase5_pva_oft_4k': {
            'name': 'OFT PVA (4K)',
            'mode': 'PVA',
            'model': 'OFT',
            'steps': 4000,
            'log': 'outputs/phase5_logs/phase5_pva_oft_4k_final.log',
        },
        'phase5_va_oft_4k': {
            'name': 'OFT VA (4K)',
            'mode': 'VA',
            'model': 'OFT',
            'steps': 4000,
            'log': 'outputs/phase5_logs/phase5_va_oft_4k_final.log',
        },
    }

    results = {}
    for exp_id, exp_info in experiments.items():
        log_file = Path(exp_info['log'])
        metrics = extract_metrics_from_log(log_file)
        if metrics:
            results[exp_id] = {
                'name': exp_info['name'],
                'mode': exp_info['mode'],
                'model': exp_info['model'],
                'steps': exp_info['steps'],
                'metrics': metrics,
            }

    return results

def create_phase4_comparison_table(results):
    """创建Phase 4对比表格"""
    if not results:
        return "Phase 4 实验尚未完成"

    table = []
    table.append("# Phase 4 深度信息集成实验结果")
    table.append("")
    table.append(f"**更新时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    table.append("")
    table.append("| 实验 | 时间条件 | NDTW | ATE (m) | FDE (m) |")
    table.append("|------|---------|------|---------|---------|")

    for exp_id, data in results.items():
        time_cond = "✅" if "with_time" in exp_id else "❌"
        ndtw = f"{data['metrics']['final_ndtw']:.5f}"
        ate = f"{data['metrics']['final_ate']:.4f}" if data['metrics']['final_ate'] else "-"
        fde = f"{data['metrics']['final_fde']:.4f}" if data['metrics']['final_fde'] else "-"
        table.append(f"| {data['name']} | {time_cond} | {ndtw} | {ate} | {fde} |")

    return "\n".join(table)

def create_phase5_comparison_table(results):
    """创建Phase 5对比表格"""
    if not results:
        return "Phase 5 实验尚未完成"

    table = []
    table.append("# Phase 5 PVA vs VA 状态表示对比")
    table.append("")
    table.append(f"**更新时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    table.append("")
    table.append("| 模型 | 状态模式 | 训练步数 | NDTW | ATE (m) | FDE (m) |")
    table.append("|------|---------|---------|------|---------|---------|")

    for exp_id, data in results.items():
        model = data['model']
        mode = data['mode']
        steps = data['steps']
        ndtw = f"{data['metrics']['final_ndtw']:.5f}"
        ate = f"{data['metrics']['final_ate']:.4f}" if data['metrics']['final_ate'] else "-"
        fde = f"{data['metrics']['final_fde']:.4f}" if data['metrics']['final_fde'] else "-"
        table.append(f"| {model} | {mode} | {steps} | {ndtw} | {ate} | {fde} |")

    return "\n".join(table)

def main():
    """主函数"""
    print("="*80)
    print("Phase 4 和 Phase 5 分析框架")
    print("="*80)

    # 分析Phase 4
    print("\n分析 Phase 4...")
    phase4_results = analyze_phase4_depth_experiments()
    if phase4_results:
        table = create_phase4_comparison_table(phase4_results)
        print(table)

        # 保存结果
        output_file = Path("outputs/phase4_analysis.json")
        with open(output_file, 'w') as f:
            json.dump(phase4_results, f, indent=2)
        print(f"\n✓ Phase 4结果保存到: {output_file}")
    else:
        print("Phase 4 实验尚未完成")

    # 分析Phase 5
    print("\n分析 Phase 5...")
    phase5_results = analyze_phase5_pva_va_comparison()
    if phase5_results:
        table = create_phase5_comparison_table(phase5_results)
        print(table)

        # 保存结果
        output_file = Path("outputs/phase5_analysis.json")
        with open(output_file, 'w') as f:
            json.dump(phase5_results, f, indent=2)
        print(f"\n✓ Phase 5结果保存到: {output_file}")
    else:
        print("Phase 5 实验尚未完成")

if __name__ == "__main__":
    main()

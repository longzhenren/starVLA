#!/usr/bin/env python3
"""
生成论文结果表格的LaTeX代码
Generate LaTeX tables for paper results
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple

def load_experiment_results(exp_dir: Path) -> Dict:
    """加载实验结果"""
    summary_file = exp_dir / "training_summary.json"
    if not summary_file.exists():
        return None

    with open(summary_file) as f:
        return json.load(f)

def generate_main_results_table(results: Dict[str, Dict]) -> str:
    """生成主要结果对比表格"""
    lines = []
    lines.append("% Main Results Table")
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\caption{\\textbf{Main Results.} Comparison of GR00T (Flow-Matching) and OFT (MLP) on UAV trajectory prediction.}")
    lines.append("\\label{tab:main_results}")
    lines.append("\\begin{tabular}{lccccc}")
    lines.append("\\toprule")
    lines.append("\\textbf{Model} & \\textbf{NDTW} $\\uparrow$ & \\textbf{ATE (m)} $\\downarrow$ & \\textbf{FDE (m)} $\\downarrow$ & \\textbf{Params} & \\textbf{Latency (ms)} \\\\")
    lines.append("\\midrule")

    # GR00T results
    if 'groot' in results:
        r = results['groot']
        lines.append(f"GR00T (Ours) & {r['ndtw']:.4f} $\\pm$ {r['ndtw_std']:.3f} & "
                    f"{r['ate']:.2f} & {r['fde']:.2f} & {r['params']} & {r['latency']} \\\\")

    # OFT results
    if 'oft' in results:
        r = results['oft']
        lines.append(f"OFT (MLP) & {r['ndtw']:.4f} $\\pm$ {r['ndtw_std']:.3f} & "
                    f"{r['ate']:.2f} & {r['fde']:.2f} & {r['params']} & {r['latency']} \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")

    return "\n".join(lines)

def generate_ablation_table(results: Dict[str, Dict]) -> str:
    """生成消融实验表格"""
    lines = []
    lines.append("% Ablation Study Table")
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\caption{\\textbf{Ablation Study.} Impact of physics-aware loss components.}")
    lines.append("\\label{tab:ablation}")
    lines.append("\\begin{tabular}{lcccc}")
    lines.append("\\toprule")
    lines.append("\\textbf{Configuration} & \\textbf{NDTW} $\\uparrow$ & \\textbf{ATE (m)} $\\downarrow$ & \\textbf{FDE (m)} $\\downarrow$ & \\textbf{$\\Delta$ NDTW} \\\\")
    lines.append("\\midrule")

    # 定义实验配置
    ablation_configs = [
        ('B5_full', 'Full (All losses)', 'baseline'),
        ('B1_no_endpoint', 'w/o Endpoint', 'ablation'),
        ('B2_no_smoothness', 'w/o Smoothness', 'ablation'),
        ('B3_no_physics', 'w/o Physics', 'ablation'),
        ('B4_no_directional', 'w/o Directional', 'ablation'),
        ('B6_base_only', 'Base only (Huber)', 'ablation'),
    ]

    baseline_ndtw = results.get('B5_full', {}).get('ndtw', 0)

    for exp_id, exp_name, exp_type in ablation_configs:
        if exp_id in results:
            r = results[exp_id]
            delta = r['ndtw'] - baseline_ndtw if exp_type == 'ablation' else 0
            delta_str = f"{delta:+.4f}" if exp_type == 'ablation' else "-"

            lines.append(f"{exp_name} & {r['ndtw']:.4f} & {r['ate']:.2f} & {r['fde']:.2f} & {delta_str} \\\\")
        else:
            lines.append(f"{exp_name} & \\textit{{pending}} & - & - & - \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")

    return "\n".join(lines)

def generate_hp_search_table(results_file: Path) -> str:
    """生成超参数搜索表格"""
    with open(results_file) as f:
        results = json.load(f)

    # 过滤完成的实验并排序
    completed = [r for r in results if r.get('status') == 'completed']
    completed.sort(key=lambda x: x['best_ndtw'], reverse=True)

    lines = []
    lines.append("% Hyperparameter Search Table")
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\caption{\\textbf{Hyperparameter Search Results.} Top-5 configurations.}")
    lines.append("\\label{tab:hp_search}")
    lines.append("\\begin{tabular}{lcccccc}")
    lines.append("\\toprule")
    lines.append("\\textbf{Rank} & \\textbf{lr\\_base} & \\textbf{lr\\_vlm} & \\textbf{Warmup} & \\textbf{Diff Steps} & \\textbf{NDTW} & \\textbf{Std} \\\\")
    lines.append("\\midrule")

    for i, r in enumerate(completed[:5], 1):
        hp = r['hp']
        lines.append(f"{i} & {hp['lr_base']:.0e} & {hp['lr_vlm']:.0e} & {hp['warmup']} & "
                    f"{hp['diffusion_steps']} & {r['best_ndtw']:.4f} & {r['ndtw_std']:.3f} \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")

    return "\n".join(lines)

def generate_loss_search_table(results_file: Path) -> str:
    """生成损失权重搜索表格"""
    if not results_file.exists():
        return "% Loss search results not available yet"

    with open(results_file) as f:
        results = json.load(f)

    # 过滤完成的实验并排序
    completed = [r for r in results if r.get('status') == 'completed']
    if not completed:
        return "% Loss search results not available yet"

    completed.sort(key=lambda x: x['best_ndtw'], reverse=True)

    lines = []
    lines.append("% Loss Weight Search Table")
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\caption{\\textbf{Loss Weight Search Results.} Top-5 configurations.}")
    lines.append("\\label{tab:loss_search}")
    lines.append("\\begin{tabular}{lccccccc}")
    lines.append("\\toprule")
    lines.append("\\textbf{Rank} & \\textbf{$\\lambda_{ep}$} & \\textbf{$\\lambda_{sm}$} & "
                "\\textbf{$\\lambda_{ph}$} & \\textbf{$\\lambda_{dir}$} & \\textbf{NDTW} & "
                "\\textbf{ATE} & \\textbf{FDE} \\\\")
    lines.append("\\midrule")

    for i, r in enumerate(completed[:5], 1):
        # 从run_id解析权重
        # 格式: loss_ep0.3_sm0.05_ph0.2_dir0.1
        parts = r['run_id'].split('_')
        ep = parts[1].replace('ep', '')
        sm = parts[2].replace('sm', '')
        ph = parts[3].replace('ph', '')
        dir_val = parts[4].replace('dir', '')

        lines.append(f"{i} & {ep} & {sm} & {ph} & {dir_val} & "
                    f"{r['best_ndtw']:.4f} & {r.get('best_ate', 0):.2f} & {r.get('best_fde', 0):.2f} \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")

    return "\n".join(lines)

def main():
    """主函数"""
    output_dir = Path("docs/tables")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Generating LaTeX tables for paper...")

    # 1. 主要结果表格
    print("\n1. Main Results Table")
    main_results = {
        'groot': {
            'ndtw': 0.7628,
            'ndtw_std': 0.148,
            'ate': 2.02,
            'fde': 2.13,
            'params': '7.8B',
            'latency': '~100'
        },
        'oft': {
            'ndtw': 0.7014,
            'ndtw_std': 0.128,
            'ate': 2.89,
            'fde': 3.12,
            'params': '7.8B',
            'latency': '~10'
        }
    }

    main_table = generate_main_results_table(main_results)
    with open(output_dir / "main_results.tex", 'w') as f:
        f.write(main_table)
    print(f"   ✓ Saved to {output_dir / 'main_results.tex'}")

    # 2. 消融实验表格
    print("\n2. Ablation Study Table")
    ablation_results = {}
    ablation_dir = Path("outputs/ablation")
    if ablation_dir.exists():
        for exp_dir in ablation_dir.iterdir():
            if exp_dir.is_dir():
                result = load_experiment_results(exp_dir)
                if result:
                    ablation_results[exp_dir.name] = {
                        'ndtw': result.get('best_ndtw', 0),
                        'ate': result.get('best_ate', 0),
                        'fde': result.get('best_fde', 0)
                    }

    ablation_table = generate_ablation_table(ablation_results)
    with open(output_dir / "ablation_study.tex", 'w') as f:
        f.write(ablation_table)
    print(f"   ✓ Saved to {output_dir / 'ablation_study.tex'}")

    # 3. 超参数搜索表格
    print("\n3. Hyperparameter Search Table")
    hp_results_file = Path("outputs/hp_search/hp_search_results.json")
    if hp_results_file.exists():
        hp_table = generate_hp_search_table(hp_results_file)
        with open(output_dir / "hp_search.tex", 'w') as f:
            f.write(hp_table)
        print(f"   ✓ Saved to {output_dir / 'hp_search.tex'}")
    else:
        print("   ⚠ HP search results not found")

    # 4. 损失权重搜索表格
    print("\n4. Loss Weight Search Table")
    loss_results_file = Path("outputs/loss_search/loss_search_results.json")
    loss_table = generate_loss_search_table(loss_results_file)
    with open(output_dir / "loss_search.tex", 'w') as f:
        f.write(loss_table)
    if loss_results_file.exists():
        print(f"   ✓ Saved to {output_dir / 'loss_search.tex'}")
    else:
        print(f"   ⚠ Loss search results not available yet (saved placeholder)")

    print("\n✓ All LaTeX tables generated successfully!")
    print(f"  Output directory: {output_dir}")

if __name__ == "__main__":
    main()

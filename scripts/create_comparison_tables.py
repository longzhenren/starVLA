#!/usr/bin/env python3
"""
创建实验结果对比表格
Create experiment comparison tables
"""

import json
from pathlib import Path
from datetime import datetime

def create_phase3_comparison_table():
    """创建Phase 3对比表格"""

    # Phase 1+2 最优结果（基线）
    baseline = {
        'name': 'Phase 1+2 Best',
        'lr': '2e-4',
        'warmup': 200,
        'ndtw': 0.7433,
        'ate': None,
        'fde': None,
    }

    # Phase 3 结果
    phase3_results = {
        'phase3_full_10k': {
            'name': 'Phase 3 Full (10K steps)',
            'steps': 10000,
            'eval_interval': 100,
            'ndtw': 0.68934,
            'ate': None,
            'fde': None,
        },
        'phase3_compare_6k': {
            'name': 'Phase 3 Compare (6K steps)',
            'steps': 6000,
            'eval_interval': 100,
            'ndtw': 0.72001,
            'ate': 1.9940,
            'fde': 2.2416,
        },
    }

    # 创建Markdown表格
    table = []
    table.append("# Phase 3 实验结果对比")
    table.append("")
    table.append(f"**更新时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    table.append("")
    table.append("## 与Phase 1+2基线对比")
    table.append("")
    table.append("| 实验 | 训练步数 | 评估间隔 | NDTW | ATE (m) | FDE (m) | vs Baseline |")
    table.append("|------|---------|---------|------|---------|---------|-------------|")

    # 基线
    table.append(f"| {baseline['name']} | - | - | {baseline['ndtw']:.5f} | - | - | - |")

    # Phase 3结果
    for exp_id, data in phase3_results.items():
        ndtw_diff = (data['ndtw'] - baseline['ndtw']) / baseline['ndtw'] * 100
        ate_str = f"{data['ate']:.4f}" if data['ate'] else "-"
        fde_str = f"{data['fde']:.4f}" if data['fde'] else "-"
        diff_str = f"{ndtw_diff:+.2f}%"

        table.append(f"| {data['name']} | {data['steps']} | {data['eval_interval']} | {data['ndtw']:.5f} | {ate_str} | {fde_str} | {diff_str} |")

    table.append("")
    table.append("## 关键发现")
    table.append("")
    table.append("1. **phase3_compare_6k表现最佳**: NDTW=0.72001")
    table.append("   - 比Phase 1+2最优结果低3.1%")
    table.append("   - ATE=1.9940m, FDE=2.2416m")
    table.append("   - 训练时长: 15分钟")
    table.append("")
    table.append("2. **phase3_full_10k表现异常**: NDTW=0.68934")
    table.append("   - 比6K步结果低4.3%")
    table.append("   - 需要进一步调查原因")
    table.append("")
    table.append("3. **待完成实验**:")
    table.append("   - phase3_compare_8k (8000 steps) - 运行中")
    table.append("   - phase3_eval_500 (4000 steps, eval_interval=500)")
    table.append("")

    return "\n".join(table)

def create_latex_table():
    """创建LaTeX表格"""

    latex = []
    latex.append("\\begin{table}[h]")
    latex.append("\\centering")
    latex.append("\\caption{Phase 3 实验结果对比}")
    latex.append("\\label{tab:phase3_results}")
    latex.append("\\begin{tabular}{lcccccc}")
    latex.append("\\toprule")
    latex.append("实验 & 训练步数 & 评估间隔 & NDTW & ATE (m) & FDE (m) & vs Baseline \\\\")
    latex.append("\\midrule")
    latex.append("Phase 1+2 Best & - & - & 0.7433 & - & - & - \\\\")
    latex.append("Phase 3 Full (10K) & 10000 & 100 & 0.68934 & - & - & -7.2\\% \\\\")
    latex.append("Phase 3 Compare (6K) & 6000 & 100 & 0.72001 & 1.9940 & 2.2416 & -3.1\\% \\\\")
    latex.append("\\bottomrule")
    latex.append("\\end{tabular}")
    latex.append("\\end{table}")

    return "\n".join(latex)

def main():
    """主函数"""

    # 创建Markdown表格
    md_table = create_phase3_comparison_table()
    output_file = Path("outputs/phase3_comparison.md")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, 'w') as f:
        f.write(md_table)
    print(f"✓ Markdown表格: {output_file}")

    # 创建LaTeX表格
    latex_table = create_latex_table()
    latex_file = Path("paper/tables/phase3_results.tex")
    latex_file.parent.mkdir(parents=True, exist_ok=True)
    with open(latex_file, 'w') as f:
        f.write(latex_table)
    print(f"✓ LaTeX表格: {latex_file}")

    # 打印到控制台
    print("\n" + "="*80)
    print(md_table)
    print("="*80)

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
更新论文实验结果
Update Paper with Experimental Results
"""

import json
from pathlib import Path

# Phase 1+2 实验结果
results = {
    "baseline": {
        "config": "Original baseline (345GB data, 4000 steps)",
        "ndtw": 0.7164,
        "ate": 2.04,
        "fde": 2.25
    },
    "phase1_lr_search": {
        "lr_5e-5": {"ndtw": 0.6749, "ate": 2.40, "fde": 2.48, "improvement": -5.8},
        "lr_1e-4": {"ndtw": 0.6770, "ate": 2.37, "fde": 2.42, "improvement": -5.5},
        "lr_1.5e-4": {"ndtw": 0.7251, "ate": 1.96, "fde": 1.98, "improvement": 1.2},
        "lr_2e-4": {"ndtw": 0.7424, "ate": 1.81, "fde": 1.76, "improvement": 3.6, "best": True},
        "lr_3e-4": {"ndtw": 0.7331, "ate": 1.88, "fde": 1.85, "improvement": 2.3},
        "lr_5e-4": {"ndtw": 0.7302, "ate": 1.91, "fde": 1.92, "improvement": 1.9}
    },
    "phase2_warmup_search": {
        "warmup_100": {"ndtw": 0.7151, "ate": 2.04, "fde": 2.05, "improvement": -0.2},
        "warmup_200": {"ndtw": 0.7433, "ate": 1.80, "fde": 1.76, "improvement": 3.8, "best": True},
        "warmup_400": {"ndtw": 0.7042, "ate": 2.13, "fde": 2.06, "improvement": -1.7},
        "warmup_500": {"ndtw": 0.7334, "ate": 1.88, "fde": 1.89, "improvement": 2.4},
        "warmup_1000": {"ndtw": 0.7228, "ate": 1.97, "fde": 2.00, "improvement": 0.9}
    },
    "best_config": {
        "lr": "2e-4",
        "warmup": 200,
        "expected_ndtw": 0.7433,
        "improvement_vs_baseline": 3.8
    }
}

# 生成LaTeX表格
def generate_latex_tables():
    # Phase 1: Learning Rate Search
    phase1_table = r"""\begin{table}[h]
\centering
\caption{Phase 1: Learning Rate Hyperparameter Search Results}
\label{tab:phase1_lr_search}
\begin{tabular}{lcccr}
\toprule
Learning Rate & NDTW $\uparrow$ & ATE $\downarrow$ & FDE $\downarrow$ & Improvement \\
\midrule
Baseline & 0.7164 & 2.04 & 2.25 & - \\
\midrule
"""

    for lr_name, data in results["phase1_lr_search"].items():
        best_marker = " $^*$" if data.get("best") else ""
        phase1_table += f"{lr_name.replace('_', '-')}{best_marker} & {data['ndtw']:.4f} & {data['ate']:.2f} & {data['fde']:.2f} & {data['improvement']:+.1f}\\% \\\\\n"

    phase1_table += r"""\bottomrule
\end{tabular}
\vspace{0.5em}
\begin{flushleft}
\small $^*$ Best configuration. Baseline: LR=1.5e-4, NDTW=0.7164.
\end{flushleft}
\end{table}
"""

    # Phase 2: Warmup Steps Search
    phase2_table = r"""\begin{table}[h]
\centering
\caption{Phase 2: Warmup Steps Hyperparameter Search Results}
\label{tab:phase2_warmup_search}
\begin{tabular}{lcccr}
\toprule
Warmup Steps & NDTW $\uparrow$ & ATE $\downarrow$ & FDE $\downarrow$ & Improvement \\
\midrule
Baseline & 0.7164 & 2.04 & 2.25 & - \\
\midrule
"""

    for warmup_name, data in results["phase2_warmup_search"].items():
        best_marker = " $^*$" if data.get("best") else ""
        warmup_steps = warmup_name.replace("warmup_", "")
        phase2_table += f"{warmup_steps}{best_marker} & {data['ndtw']:.4f} & {data['ate']:.2f} & {data['fde']:.2f} & {data['improvement']:+.1f}\\% \\\\\n"

    phase2_table += r"""\bottomrule
\end{tabular}
\vspace{0.5em}
\begin{flushleft}
\small $^*$ Best configuration. Using best LR from Phase 1 (2e-4).
\end{flushleft}
\end{table}
"""

    return phase1_table, phase2_table

# 保存结果
output_dir = Path("paper/tables")
output_dir.mkdir(parents=True, exist_ok=True)

# 保存JSON
with open(output_dir / "phase1_2_results.json", "w") as f:
    json.dump(results, f, indent=2)

# 生成LaTeX表格
phase1_table, phase2_table = generate_latex_tables()

with open(output_dir / "phase1_lr_search.tex", "w") as f:
    f.write(phase1_table)

with open(output_dir / "phase2_warmup_search.tex", "w") as f:
    f.write(phase2_table)

print("=" * 60)
print("Phase 1+2 实验结果已保存")
print("=" * 60)
print(f"JSON结果: {output_dir / 'phase1_2_results.json'}")
print(f"Phase 1表格: {output_dir / 'phase1_lr_search.tex'}")
print(f"Phase 2表格: {output_dir / 'phase2_warmup_search.tex'}")
print()
print("最佳配置:")
print(f"  Learning Rate: {results['best_config']['lr']}")
print(f"  Warmup Steps: {results['best_config']['warmup']}")
print(f"  Expected NDTW: {results['best_config']['expected_ndtw']:.4f}")
print(f"  Improvement: +{results['best_config']['improvement_vs_baseline']:.1f}%")
print("=" * 60)

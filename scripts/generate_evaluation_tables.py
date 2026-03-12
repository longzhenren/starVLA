#!/usr/bin/env python3
# Copyright 2026 UAV-VLA Amur@BUAA-ColaLAB
# Generate evaluation results tables

"""
Generate Evaluation Results Tables
===================================

Aggregates evaluation results from multiple experiments and generates
markdown and LaTeX tables.

Usage:
    python3 scripts/generate_evaluation_tables.py \\
        --input_dir outputs/evaluations \\
        --output_file outputs/phase6_results.md
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List
import numpy as np


def load_results(input_dir: str) -> Dict:
    """Load all evaluation results from directory."""
    input_path = Path(input_dir)

    results = {}

    # Find all summary files
    summary_files = list(input_path.glob("*_summary.json"))

    for summary_file in summary_files:
        exp_name = summary_file.stem.replace("_summary", "")

        with open(summary_file, 'r') as f:
            exp_results = json.load(f)

        # Find best checkpoint based on nDTW
        best_ckpt = None
        best_ndtw = float('inf')

        for ckpt_name, ckpt_results in exp_results.items():
            if ckpt_results.get('ndtw_mean', float('inf')) < best_ndtw:
                best_ndtw = ckpt_results['ndtw_mean']
                best_ckpt = ckpt_name

        if best_ckpt:
            results[exp_name] = {
                'best_checkpoint': best_ckpt,
                **exp_results[best_ckpt]
            }

    return results


def parse_experiment_name(exp_name: str) -> Dict:
    """Parse experiment name to extract components."""
    parts = exp_name.split('_')

    # exp6_1_qwen3_2b_oft_pwva_50k
    # exp6_1_qwen3_2b_oft_pwva_depth_50k

    vlm = None
    arch = None
    state = None
    depth = False

    for i, part in enumerate(parts):
        if 'qwen' in part.lower():
            # Extract VLM name (e.g., qwen3_2b)
            vlm = f"{part}_{parts[i+1]}"
        elif part in ['gr00t', 'oft']:
            arch = part.upper()
        elif part in ['pw', 'pwva', 'pva']:
            state = part.upper()
        elif part == 'depth':
            depth = True

    return {
        'vlm': vlm,
        'arch': arch,
        'state': state,
        'depth': depth,
    }


def generate_markdown_table(results: Dict, output_file: str):
    """Generate markdown table."""
    lines = []

    lines.append("# Phase 6 Evaluation Results\n")
    lines.append("## Summary Table\n")
    lines.append("| Experiment | VLM | Arch | State | Depth | nDTW | ATE | FDE | SR | Best Ckpt |")
    lines.append("|------------|-----|------|-------|-------|------|-----|-----|----|-----------|\n")

    # Sort by nDTW (best first)
    sorted_results = sorted(results.items(), key=lambda x: x[1]['ndtw_mean'])

    for exp_name, exp_results in sorted_results:
        info = parse_experiment_name(exp_name)

        depth_mark = "✓" if info['depth'] else "✗"

        lines.append(
            f"| {exp_name} "
            f"| {info['vlm']} "
            f"| {info['arch']} "
            f"| {info['state']} "
            f"| {depth_mark} "
            f"| {exp_results['ndtw_mean']:.4f} "
            f"| {exp_results['ate_mean']:.4f} "
            f"| {exp_results['fde_mean']:.4f} "
            f"| {exp_results['success_rate']:.2%} "
            f"| {exp_results['best_checkpoint']} |"
        )

    lines.append("\n## Best Configurations\n")

    # Find best overall
    best_exp = sorted_results[0]
    lines.append(f"**Best Overall**: {best_exp[0]}")
    lines.append(f"- nDTW: {best_exp[1]['ndtw_mean']:.4f}")
    lines.append(f"- Success Rate: {best_exp[1]['success_rate']:.2%}\n")

    # Find best by VLM
    lines.append("### Best by VLM\n")
    vlm_best = {}
    for exp_name, exp_results in results.items():
        info = parse_experiment_name(exp_name)
        vlm = info['vlm']
        if vlm not in vlm_best or exp_results['ndtw_mean'] < vlm_best[vlm]['ndtw_mean']:
            vlm_best[vlm] = {'name': exp_name, **exp_results}

    for vlm, best in sorted(vlm_best.items()):
        lines.append(f"- **{vlm}**: {best['name']} (nDTW: {best['ndtw_mean']:.4f})")

    # Find best by architecture
    lines.append("\n### Best by Architecture\n")
    arch_best = {}
    for exp_name, exp_results in results.items():
        info = parse_experiment_name(exp_name)
        arch = info['arch']
        if arch not in arch_best or exp_results['ndtw_mean'] < arch_best[arch]['ndtw_mean']:
            arch_best[arch] = {'name': exp_name, **exp_results}

    for arch, best in sorted(arch_best.items()):
        lines.append(f"- **{arch}**: {best['name']} (nDTW: {best['ndtw_mean']:.4f})")

    # Find best by state mode
    lines.append("\n### Best by State Mode\n")
    state_best = {}
    for exp_name, exp_results in results.items():
        info = parse_experiment_name(exp_name)
        state = info['state']
        if state not in state_best or exp_results['ndtw_mean'] < state_best[state]['ndtw_mean']:
            state_best[state] = {'name': exp_name, **exp_results}

    for state, best in sorted(state_best.items()):
        lines.append(f"- **{state}**: {best['name']} (nDTW: {best['ndtw_mean']:.4f})")

    # Depth impact analysis
    lines.append("\n### Depth Impact Analysis\n")
    depth_comparison = {}
    for exp_name, exp_results in results.items():
        info = parse_experiment_name(exp_name)
        base_name = exp_name.replace('_depth', '')

        if info['depth']:
            if base_name not in depth_comparison:
                depth_comparison[base_name] = {}
            depth_comparison[base_name]['with_depth'] = exp_results['ndtw_mean']
        else:
            if base_name not in depth_comparison:
                depth_comparison[base_name] = {}
            depth_comparison[base_name]['without_depth'] = exp_results['ndtw_mean']

    lines.append("| Configuration | Without Depth | With Depth | Improvement |")
    lines.append("|---------------|---------------|------------|-------------|")

    for base_name, comparison in sorted(depth_comparison.items()):
        if 'with_depth' in comparison and 'without_depth' in comparison:
            improvement = (comparison['without_depth'] - comparison['with_depth']) / comparison['without_depth'] * 100
            lines.append(
                f"| {base_name} "
                f"| {comparison['without_depth']:.4f} "
                f"| {comparison['with_depth']:.4f} "
                f"| {improvement:+.2f}% |"
            )

    # Write to file
    with open(output_file, 'w') as f:
        f.write('\n'.join(lines))

    print(f"Markdown table saved to: {output_file}")


def generate_latex_table(results: Dict, output_file: str):
    """Generate LaTeX table."""
    lines = []

    lines.append("\\begin{table}[htbp]")
    lines.append("\\centering")
    lines.append("\\caption{Phase 6 Evaluation Results}")
    lines.append("\\label{tab:phase6_results}")
    lines.append("\\begin{tabular}{lcccccccc}")
    lines.append("\\toprule")
    lines.append("VLM & Arch & State & Depth & nDTW & ATE & FDE & SR \\\\")
    lines.append("\\midrule")

    # Sort by nDTW (best first)
    sorted_results = sorted(results.items(), key=lambda x: x[1]['ndtw_mean'])

    for exp_name, exp_results in sorted_results[:10]:  # Top 10
        info = parse_experiment_name(exp_name)

        depth_mark = "\\checkmark" if info['depth'] else "\\times"

        lines.append(
            f"{info['vlm']} & "
            f"{info['arch']} & "
            f"{info['state']} & "
            f"{depth_mark} & "
            f"{exp_results['ndtw_mean']:.4f} & "
            f"{exp_results['ate_mean']:.4f} & "
            f"{exp_results['fde_mean']:.4f} & "
            f"{exp_results['success_rate']:.2f} \\\\"
        )

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")

    # Write to file
    latex_file = output_file.replace('.md', '.tex')
    with open(latex_file, 'w') as f:
        f.write('\n'.join(lines))

    print(f"LaTeX table saved to: {latex_file}")


def main():
    parser = argparse.ArgumentParser(description="Generate evaluation results tables")

    parser.add_argument("--input_dir", type=str, required=True,
                        help="Directory containing evaluation results")
    parser.add_argument("--output_file", type=str, required=True,
                        help="Output markdown file")
    parser.add_argument("--latex", action="store_true",
                        help="Also generate LaTeX table")

    args = parser.parse_args()

    # Load results
    print(f"Loading results from: {args.input_dir}")
    results = load_results(args.input_dir)

    if not results:
        print("No results found!")
        return

    print(f"Found {len(results)} experiments")

    # Generate markdown table
    generate_markdown_table(results, args.output_file)

    # Generate LaTeX table if requested
    if args.latex:
        generate_latex_table(results, args.output_file)


if __name__ == "__main__":
    main()

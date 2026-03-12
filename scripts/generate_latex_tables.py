#!/usr/bin/env python3
"""
LaTeX Table Generator for UAV-VLA Experiments
==============================================
Reads experiment results and generates publication-quality LaTeX tables.

Usage:
    python scripts/generate_latex_tables.py --input outputs/ablation/results_summary.csv
    python scripts/generate_latex_tables.py --input outputs/ablation/results_summary.csv --output docs/tables/

    # Include existing completed experiments from outputs/uav_vla_hf/
    python scripts/generate_latex_tables.py --scan_dirs outputs/uav_vla_hf outputs/ablation
"""

import argparse
import csv
import json
import os
from pathlib import Path


def load_results_csv(csv_path: str) -> list:
    """Load results from CSV file."""
    results = []
    if not os.path.exists(csv_path):
        return results
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Convert numeric fields
            for key in ["best_ndtw", "best_dtw", "best_ate", "best_fde", "final_loss"]:
                if row.get(key) and row[key] != "":
                    try:
                        row[key] = float(row[key])
                    except ValueError:
                        row[key] = None
                else:
                    row[key] = None
            for key in ["best_step", "total_steps", "priority"]:
                if row.get(key) and row[key] != "":
                    try:
                        row[key] = int(row[key])
                    except ValueError:
                        row[key] = None
                else:
                    row[key] = None
            results.append(row)
    return results


def scan_experiment_dirs(dirs: list) -> list:
    """Scan directories for completed experiments and extract results."""
    results = []
    for d in dirs:
        base = Path(d)
        if not base.exists():
            continue
        for run_dir in sorted(base.iterdir()):
            if not run_dir.is_dir():
                continue
            best_info = run_dir / "checkpoints" / "best_model" / "best_info.json"
            log_file = run_dir / "training_log.jsonl"

            if not best_info.exists() and not log_file.exists():
                continue

            result = {
                "id": run_dir.name,
                "status": "completed" if best_info.exists() else "partial",
                "best_ndtw": None, "best_dtw": None,
                "best_ate": None, "best_fde": None,
                "best_step": None, "total_steps": None,
            }

            # Read best_info
            if best_info.exists():
                with open(best_info) as f:
                    info = json.load(f)
                result["best_step"] = info.get("step")
                result["best_ndtw"] = info.get("value")

            # Read training log for full metrics
            if log_file.exists():
                eval_entries = []
                last_entry = None
                with open(log_file) as f:
                    for line in f:
                        try:
                            entry = json.loads(line.strip())
                            last_entry = entry
                            if "eval/ndtw_mean" in entry:
                                eval_entries.append(entry)
                        except json.JSONDecodeError:
                            continue

                if last_entry:
                    result["total_steps"] = last_entry.get("step")

                if eval_entries:
                    best = max(eval_entries, key=lambda e: e.get("eval/ndtw_mean", 0))
                    result["best_ndtw"] = best.get("eval/ndtw_mean")
                    result["best_dtw"] = best.get("eval/dtw_mean")
                    result["best_ate"] = best.get("eval/ate_mean")
                    result["best_fde"] = best.get("eval/fde_mean")
                    result["best_step"] = best.get("step")

            results.append(result)
    return results


def fmt(val, decimals=4, bold=False):
    """Format a numeric value for LaTeX."""
    if val is None:
        return "---"
    s = "{:.{}f}".format(val, decimals)
    if bold:
        return "\\textbf{" + s + "}"
    return s


def generate_main_table(results: list) -> str:
    """Generate main experiment comparison table."""
    # Find best values for bolding
    valid = [r for r in results if r.get("best_ndtw") is not None]
    if not valid:
        return "% No valid results for main table\n"

    best_ndtw = max(r["best_ndtw"] for r in valid)
    best_dtw = min(r["best_dtw"] for r in valid if r.get("best_dtw"))
    best_ate = min(r["best_ate"] for r in valid if r.get("best_ate"))
    best_fde = min(r["best_fde"] for r in valid if r.get("best_fde"))

    lines = []
    lines.append("\\begin{table}[htbp]")
    lines.append("\\centering")
    lines.append("\\caption{Main Experiment Results: Action Head Architecture Comparison}")
    lines.append("\\label{tab:main_results}")
    lines.append("\\begin{tabular}{lccccc}")
    lines.append("\\toprule")
    lines.append("\\textbf{Method} & \\textbf{NDTW}$\\uparrow$ & \\textbf{DTW}$\\downarrow$ "
                  "& \\textbf{ATE}$\\downarrow$ & \\textbf{FDE}$\\downarrow$ & \\textbf{Best Step} \\\\")
    lines.append("\\midrule")

    for r in results:
        name = r.get("id", "Unknown").replace("_", "\\_")
        ndtw = fmt(r.get("best_ndtw"), 4, r.get("best_ndtw") == best_ndtw)
        dtw = fmt(r.get("best_dtw"), 2, r.get("best_dtw") == best_dtw)
        ate = fmt(r.get("best_ate"), 3, r.get("best_ate") == best_ate)
        fde = fmt(r.get("best_fde"), 3, r.get("best_fde") == best_fde)
        step = str(r.get("best_step", "---")) if r.get("best_step") else "---"
        lines.append("{} & {} & {} & {} & {} & {} \\\\".format(
            name, ndtw, dtw, ate, fde, step
        ))

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\vspace{2mm}")
    lines.append("\\footnotesize{All models use Qwen2.5-VL-3B backbone. "
                  "Best values per column shown in \\textbf{bold}.}")
    lines.append("\\end{table}")

    return "\n".join(lines)


def generate_ablation_table(results: list, baseline_ndtw: float = None) -> str:
    """Generate ablation experiment table with delta NDTW."""
    if not results:
        return "% No ablation results available\n"

    lines = []
    lines.append("\\begin{table}[htbp]")
    lines.append("\\centering")
    lines.append("\\caption{Loss Function Ablation Study}")
    lines.append("\\label{tab:ablation_loss}")
    lines.append("\\begin{tabular}{lcccc}")
    lines.append("\\toprule")
    lines.append("\\textbf{Configuration} & \\textbf{NDTW}$\\uparrow$ "
                  "& \\textbf{$\\Delta$NDTW} & \\textbf{ATE}$\\downarrow$ "
                  "& \\textbf{FDE}$\\downarrow$ \\\\")
    lines.append("\\midrule")

    for r in results:
        name = r.get("id", "Unknown").replace("_", "\\_")
        ndtw_val = r.get("best_ndtw")
        ndtw = fmt(ndtw_val, 4)
        ate = fmt(r.get("best_ate"), 3)
        fde = fmt(r.get("best_fde"), 3)

        if baseline_ndtw and ndtw_val:
            delta = ndtw_val - baseline_ndtw
            delta_str = "{:+.4f}".format(delta)
            if delta < -0.01:
                delta_str = "\\textcolor{red}{" + delta_str + "}"
            elif delta > 0.01:
                delta_str = "\\textcolor{green}{" + delta_str + "}"
        else:
            delta_str = "---"

        lines.append("{} & {} & {} & {} & {} \\\\".format(
            name, ndtw, delta_str, ate, fde
        ))

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\vspace{2mm}")
    lines.append("\\footnotesize{$\\Delta$NDTW relative to full model (B0). "
                  "\\textcolor{red}{Red} = performance drop, "
                  "\\textcolor{green}{Green} = improvement.}")
    lines.append("\\end{table}")

    return "\n".join(lines)


def generate_stability_table(results: list) -> str:
    """Generate training stability comparison table."""
    lines = []
    lines.append("\\begin{table}[htbp]")
    lines.append("\\centering")
    lines.append("\\caption{Training Stability Comparison}")
    lines.append("\\label{tab:stability}")
    lines.append("\\begin{tabular}{lcccc}")
    lines.append("\\toprule")
    lines.append("\\textbf{Method} & \\textbf{Best NDTW} "
                  "& \\textbf{Best Step} & \\textbf{Total Steps} "
                  "& \\textbf{Status} \\\\")
    lines.append("\\midrule")

    for r in results:
        name = r.get("id", "Unknown").replace("_", "\\_")
        ndtw = fmt(r.get("best_ndtw"), 4)
        step = str(r.get("best_step", "---")) if r.get("best_step") else "---"
        total = str(r.get("total_steps", "---")) if r.get("total_steps") else "---"
        status = r.get("status", "unknown")
        lines.append("{} & {} & {} & {} & {} \\\\".format(
            name, ndtw, step, total, status
        ))

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Generate LaTeX tables from experiment results")
    parser.add_argument("--input", type=str, default="outputs/ablation/results_summary.csv",
                        help="Path to results CSV")
    parser.add_argument("--scan_dirs", nargs="+", default=None,
                        help="Directories to scan for experiment results")
    parser.add_argument("--output", type=str, default="docs/tables",
                        help="Output directory for LaTeX files")
    parser.add_argument("--baseline", type=str, default=None,
                        help="Baseline experiment ID for delta calculation")
    args = parser.parse_args()

    # Load results
    results = load_results_csv(args.input)

    # Also scan directories if specified
    if args.scan_dirs:
        scanned = scan_experiment_dirs(args.scan_dirs)
        # Merge: prefer CSV results over scanned
        existing_ids = {r["id"] for r in results}
        for s in scanned:
            if s["id"] not in existing_ids:
                results.append(s)

    if not results:
        print("No experiment results found.")
        return

    print("Found {} experiment results.".format(len(results)))

    # Separate by category
    main_results = [r for r in results if r.get("category") == "main"
                    or r.get("id", "").startswith("E")]
    loss_ablation = [r for r in results if r.get("category") == "ablation_loss"
                     or r.get("id", "").startswith("B")]
    lora_ablation = [r for r in results if r.get("category") == "ablation_lora"
                     or r.get("id", "").startswith("C")]
    strategy_ablation = [r for r in results if r.get("category") == "ablation_strategy"
                         or r.get("id", "").startswith("D")]

    # If no categorization, use all results for main table
    if not main_results and not loss_ablation:
        main_results = results

    # Find baseline NDTW
    baseline_ndtw = None
    if args.baseline:
        for r in results:
            if r["id"] == args.baseline and r.get("best_ndtw"):
                baseline_ndtw = r["best_ndtw"]
                break
    if baseline_ndtw is None:
        # Try E1 or B0
        for r in results:
            if r.get("id") in ("E1_GR00T_LoRA", "B0_full", "uav_vla_baseline_v3"):
                if r.get("best_ndtw"):
                    baseline_ndtw = r["best_ndtw"]
                    break

    # Generate tables
    os.makedirs(args.output, exist_ok=True)

    # Main table
    if main_results:
        table = generate_main_table(main_results)
        path = os.path.join(args.output, "main_results.tex")
        with open(path, "w") as f:
            f.write(table)
        print("  Main table -> {}".format(path))

    # Loss ablation table
    if loss_ablation:
        table = generate_ablation_table(loss_ablation, baseline_ndtw)
        path = os.path.join(args.output, "ablation_loss.tex")
        with open(path, "w") as f:
            f.write(table)
        print("  Loss ablation table -> {}".format(path))

    # LoRA ablation table
    if lora_ablation:
        table = generate_ablation_table(lora_ablation, baseline_ndtw)
        path = os.path.join(args.output, "ablation_lora.tex")
        with open(path, "w") as f:
            f.write(table)
        print("  LoRA ablation table -> {}".format(path))

    # Strategy ablation table
    if strategy_ablation:
        table = generate_ablation_table(strategy_ablation, baseline_ndtw)
        path = os.path.join(args.output, "ablation_strategy.tex")
        with open(path, "w") as f:
            f.write(table)
        print("  Strategy ablation table -> {}".format(path))

    # Full stability table
    completed = [r for r in results if r.get("best_ndtw") is not None]
    if completed:
        table = generate_stability_table(completed)
        path = os.path.join(args.output, "stability.tex")
        with open(path, "w") as f:
            f.write(table)
        print("  Stability table -> {}".format(path))

    # Also generate a combined .tex file
    combined_path = os.path.join(args.output, "all_tables.tex")
    with open(combined_path, "w") as f:
        f.write("% Auto-generated LaTeX tables for UAV-VLA experiments\n")
        f.write("% Generated: {}\n\n".format(
            __import__("datetime").datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))
        if main_results:
            f.write(generate_main_table(main_results))
            f.write("\n\n")
        if loss_ablation:
            f.write(generate_ablation_table(loss_ablation, baseline_ndtw))
            f.write("\n\n")
        if completed:
            f.write(generate_stability_table(completed))
            f.write("\n")
    print("  Combined -> {}".format(combined_path))


if __name__ == "__main__":
    main()

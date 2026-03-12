#!/usr/bin/env python3
"""
Ablation Chart Plotter for UAV-VLA Experiments
===============================================
Generates bar charts showing performance impact of removing components.

Usage:
    python scripts/plot_ablation_charts.py --input outputs/ablation/results_summary.csv
    python scripts/plot_ablation_charts.py --scan_dirs outputs/uav_vla_hf outputs/ablation

    # Custom output directory
    python scripts/plot_ablation_charts.py --input results.csv --output docs/figures/
"""

import argparse
import csv
import json
import os
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")  # Non-interactive backend
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("Warning: matplotlib not installed. Install with: pip install matplotlib")

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False


def load_results_csv(csv_path: str) -> list:
    """Load results from CSV file."""
    results = []
    if not os.path.exists(csv_path):
        return results
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for key in ["best_ndtw", "best_dtw", "best_ate", "best_fde"]:
                if row.get(key) and row[key] != "":
                    try:
                        row[key] = float(row[key])
                    except ValueError:
                        row[key] = None
                else:
                    row[key] = None
            results.append(row)
    return results


def scan_experiment_dirs(dirs: list) -> list:
    """Scan directories for completed experiments."""
    results = []
    for d in dirs:
        base = Path(d)
        if not base.exists():
            continue
        for run_dir in sorted(base.iterdir()):
            if not run_dir.is_dir():
                continue
            log_file = run_dir / "training_log.jsonl"
            if not log_file.exists():
                continue

            eval_entries = []
            with open(log_file) as f:
                for line in f:
                    try:
                        entry = json.loads(line.strip())
                        if "eval/ndtw_mean" in entry:
                            eval_entries.append(entry)
                    except json.JSONDecodeError:
                        continue

            if eval_entries:
                best = max(eval_entries, key=lambda e: e.get("eval/ndtw_mean", 0))
                results.append({
                    "id": run_dir.name,
                    "best_ndtw": best.get("eval/ndtw_mean"),
                    "best_dtw": best.get("eval/dtw_mean"),
                    "best_ate": best.get("eval/ate_mean"),
                    "best_fde": best.get("eval/fde_mean"),
                    "best_step": best.get("step"),
                })
    return results


def plot_main_comparison(results: list, output_dir: str):
    """Plot main experiment comparison bar chart."""
    if not HAS_MATPLOTLIB:
        print("Skipping plot: matplotlib not available")
        return

    valid = [r for r in results if r.get("best_ndtw") is not None]
    if not valid:
        return

    names = [r["id"].replace("_", "\n") for r in valid]
    ndtws = [r["best_ndtw"] for r in valid]

    fig, ax = plt.subplots(figsize=(max(6, len(valid) * 1.5), 5))

    colors = []
    for r in valid:
        rid = r.get("id", "")
        if "GR00T" in rid or "baseline" in rid:
            colors.append("#2196F3")  # Blue
        elif "OFT" in rid or "oft" in rid:
            colors.append("#FF9800")  # Orange
        else:
            colors.append("#4CAF50")  # Green

    bars = ax.bar(range(len(valid)), ndtws, color=colors, edgecolor="black", linewidth=0.5)

    # Add value labels on bars
    for bar, val in zip(bars, ndtws):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                "{:.4f}".format(val), ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_xticks(range(len(valid)))
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("Best NDTW", fontsize=12)
    ax.set_title("UAV-VLA: Main Experiment Comparison", fontsize=14, fontweight="bold")
    ax.set_ylim(0, max(ndtws) * 1.15)
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    path = os.path.join(output_dir, "main_comparison.pdf")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    path_png = os.path.join(output_dir, "main_comparison.png")
    fig.savefig(path_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Main comparison chart -> {}".format(path))


def plot_ablation_bars(results: list, baseline_ndtw: float, output_dir: str,
                       title: str = "Loss Function Ablation",
                       filename: str = "ablation_loss"):
    """Plot ablation bar chart showing performance drop."""
    if not HAS_MATPLOTLIB:
        print("Skipping plot: matplotlib not available")
        return

    valid = [r for r in results if r.get("best_ndtw") is not None]
    if not valid:
        return

    names = [r["id"].replace("_", "\n") for r in valid]
    ndtws = [r["best_ndtw"] for r in valid]
    deltas = [n - baseline_ndtw for n in ndtws]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: Absolute NDTW values
    ax1 = axes[0]
    colors1 = ["#4CAF50" if d >= 0 else "#F44336" for d in deltas]
    bars1 = ax1.bar(range(len(valid)), ndtws, color=colors1, edgecolor="black", linewidth=0.5)

    # Baseline line
    ax1.axhline(y=baseline_ndtw, color="blue", linestyle="--", linewidth=1.5, alpha=0.7,
                label="Baseline (B0): {:.4f}".format(baseline_ndtw))

    for bar, val in zip(bars1, ndtws):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                 "{:.4f}".format(val), ha="center", va="bottom", fontsize=8)

    ax1.set_xticks(range(len(valid)))
    ax1.set_xticklabels(names, fontsize=7, rotation=45, ha="right")
    ax1.set_ylabel("Best NDTW", fontsize=11)
    ax1.set_title("Absolute Performance", fontsize=12)
    ax1.legend(fontsize=9)
    ax1.grid(axis="y", alpha=0.3)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: Delta NDTW
    ax2 = axes[1]
    colors2 = ["#4CAF50" if d >= 0 else "#F44336" for d in deltas]
    bars2 = ax2.bar(range(len(valid)), deltas, color=colors2, edgecolor="black", linewidth=0.5)

    ax2.axhline(y=0, color="black", linewidth=0.8)

    for bar, val in zip(bars2, deltas):
        y_pos = val + 0.003 if val >= 0 else val - 0.012
        ax2.text(bar.get_x() + bar.get_width() / 2, y_pos,
                 "{:+.4f}".format(val), ha="center", va="bottom", fontsize=8)

    ax2.set_xticks(range(len(valid)))
    ax2.set_xticklabels(names, fontsize=7, rotation=45, ha="right")
    ax2.set_ylabel("$\\Delta$NDTW (vs Baseline)", fontsize=11)
    ax2.set_title("Performance Change", fontsize=12)
    ax2.grid(axis="y", alpha=0.3)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("UAV-VLA: {}".format(title), fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    path = os.path.join(output_dir, "{}.pdf".format(filename))
    fig.savefig(path, dpi=300, bbox_inches="tight")
    path_png = os.path.join(output_dir, "{}.png".format(filename))
    fig.savefig(path_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  {} -> {}".format(title, path))


def plot_training_curves(log_dirs: list, output_dir: str):
    """Plot NDTW training curves for multiple experiments."""
    if not HAS_MATPLOTLIB:
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    colors = ["#2196F3", "#FF9800", "#4CAF50", "#9C27B0", "#F44336",
              "#00BCD4", "#795548", "#607D8B"]

    for i, (name, log_path) in enumerate(log_dirs):
        if not os.path.exists(log_path):
            continue

        steps = []
        ndtws = []
        with open(log_path) as f:
            for line in f:
                try:
                    entry = json.loads(line.strip())
                    if "eval/ndtw_mean" in entry:
                        steps.append(entry["step"])
                        ndtws.append(entry["eval/ndtw_mean"])
                except json.JSONDecodeError:
                    continue

        if steps:
            color = colors[i % len(colors)]
            ax.plot(steps, ndtws, marker="o", markersize=3, linewidth=1.5,
                    color=color, label=name, alpha=0.8)

    ax.set_xlabel("Training Step", fontsize=12)
    ax.set_ylabel("NDTW", fontsize=12)
    ax.set_title("UAV-VLA: NDTW Training Curves", fontsize=14, fontweight="bold")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    path = os.path.join(output_dir, "training_curves.pdf")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    path_png = os.path.join(output_dir, "training_curves.png")
    fig.savefig(path_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Training curves -> {}".format(path))


def main():
    parser = argparse.ArgumentParser(description="Plot ablation charts")
    parser.add_argument("--input", type=str, default="outputs/ablation/results_summary.csv",
                        help="Path to results CSV")
    parser.add_argument("--scan_dirs", nargs="+", default=None,
                        help="Directories to scan for results")
    parser.add_argument("--output", type=str, default="docs/figures",
                        help="Output directory for figures")
    parser.add_argument("--baseline", type=str, default=None,
                        help="Baseline experiment ID")
    args = parser.parse_args()

    if not HAS_MATPLOTLIB:
        print("ERROR: matplotlib is required. Install with: pip install matplotlib")
        return

    os.makedirs(args.output, exist_ok=True)

    # Load results
    results = load_results_csv(args.input)

    if args.scan_dirs:
        scanned = scan_experiment_dirs(args.scan_dirs)
        existing_ids = {r["id"] for r in results}
        for s in scanned:
            if s["id"] not in existing_ids:
                results.append(s)

    if not results:
        print("No experiment results found.")
        return

    print("Found {} experiment results.".format(len(results)))

    # Find baseline NDTW
    baseline_ndtw = None
    if args.baseline:
        for r in results:
            if r["id"] == args.baseline and r.get("best_ndtw"):
                baseline_ndtw = r["best_ndtw"]
                break
    if baseline_ndtw is None:
        for r in results:
            if r.get("id") in ("E1_GR00T_LoRA", "uav_vla_baseline_v3"):
                if r.get("best_ndtw"):
                    baseline_ndtw = r["best_ndtw"]
                    break
    if baseline_ndtw is None:
        # Use highest NDTW as baseline
        valid = [r for r in results if r.get("best_ndtw")]
        if valid:
            baseline_ndtw = max(r["best_ndtw"] for r in valid)

    print("Baseline NDTW: {}".format(baseline_ndtw))

    # Categorize results
    main_results = [r for r in results if r.get("id", "").startswith("E")
                    or "baseline" in r.get("id", "") or "oft" in r.get("id", "")]
    loss_ablation = [r for r in results if r.get("id", "").startswith("B")]
    lora_ablation = [r for r in results if r.get("id", "").startswith("C")]
    strategy_ablation = [r for r in results if r.get("id", "").startswith("D")]

    # Plot main comparison
    if main_results:
        plot_main_comparison(main_results, args.output)

    # Plot ablation charts
    if loss_ablation and baseline_ndtw:
        plot_ablation_bars(loss_ablation, baseline_ndtw, args.output,
                           title="Loss Function Ablation", filename="ablation_loss")

    if lora_ablation and baseline_ndtw:
        plot_ablation_bars(lora_ablation, baseline_ndtw, args.output,
                           title="LoRA Parameter Ablation", filename="ablation_lora")

    if strategy_ablation and baseline_ndtw:
        plot_ablation_bars(strategy_ablation, baseline_ndtw, args.output,
                           title="Training Strategy Ablation", filename="ablation_strategy")

    # Plot training curves from known log locations
    log_dirs = []
    for d in ["outputs/uav_vla_hf", "outputs/ablation"]:
        base = Path(d)
        if base.exists():
            for run_dir in sorted(base.iterdir()):
                log_file = run_dir / "training_log.jsonl"
                if log_file.exists():
                    log_dirs.append((run_dir.name, str(log_file)))

    if log_dirs:
        plot_training_curves(log_dirs, args.output)


if __name__ == "__main__":
    main()

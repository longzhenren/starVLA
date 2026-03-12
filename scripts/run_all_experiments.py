#!/usr/bin/env python3
"""
UAV-VLA Experiment Runner
=========================
Automated loop execution of all ablation experiments with OOM handling,
result collection, and separate folder logging.

Usage:
    python scripts/run_all_experiments.py \
        --config starVLA/config/training/experiments.yaml

    # Run only priority 1 experiments
    python scripts/run_all_experiments.py \
        --config starVLA/config/training/experiments.yaml \
        --priority 1

    # Run specific experiments
    python scripts/run_all_experiments.py \
        --config starVLA/config/training/experiments.yaml \
        --only E1_GR00T_LoRA,B6_base_only

    # Skip already completed experiments
    python scripts/run_all_experiments.py \
        --config starVLA/config/training/experiments.yaml \
        --skip_completed

    # Dry run (print commands without executing)
    python scripts/run_all_experiments.py \
        --config starVLA/config/training/experiments.yaml \
        --dry_run
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import yaml


def load_experiment_config(config_path: str) -> dict:
    """Load experiment matrix from YAML."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def filter_experiments(experiments: list, priority: int = None, only: list = None,
                       category: str = None, skip_completed: bool = False) -> list:
    """Filter experiments by priority, ID list, or category."""
    filtered = experiments

    if priority is not None:
        filtered = [e for e in filtered if e.get("priority", 99) <= priority]

    if only is not None:
        filtered = [e for e in filtered if e["id"] in only]

    if category is not None:
        filtered = [e for e in filtered if e.get("category", "") == category]

    if skip_completed:
        remaining = []
        for exp in filtered:
            run_id = exp.get("overrides", {}).get("run_id", exp["id"])
            run_root = exp.get("overrides", {}).get("run_root_dir", "outputs/ablation")
            best_info = Path(run_root) / run_id / "checkpoints" / "best_model" / "best_info.json"
            if best_info.exists():
                print(f"  [SKIP] {exp['id']} — already completed (best_info.json exists)")
            else:
                remaining.append(exp)
        filtered = remaining

    # Sort by priority
    filtered.sort(key=lambda e: e.get("priority", 99))
    return filtered


def build_command(exp: dict) -> list:
    """Build the training command for an experiment."""
    base_config = exp.get("base_config", "starVLA/config/training/uav_vla_hf.yaml")
    overrides = exp.get("overrides", {})

    cmd = [
        sys.executable, "-m", "starVLA.training.train_uav_vla",
        "--config_yaml", base_config,
    ]

    # Add overrides as dotlist arguments
    for key, value in overrides.items():
        if isinstance(value, bool):
            cmd.append("{}={}".format(key, str(value).lower()))
        elif isinstance(value, list):
            cmd.append("{}=[{}]".format(key, ",".join(str(v) for v in value)))
        else:
            cmd.append("{}={}".format(key, value))

    return cmd


def check_oom_error(stderr_text: str) -> bool:
    """Check if the error is a CUDA OOM error."""
    oom_patterns = [
        "CUDA out of memory",
        "OutOfMemoryError",
        "CUDA error: out of memory",
        "torch.cuda.OutOfMemoryError",
        "RuntimeError: CUDA out of memory",
    ]
    return any(pattern in stderr_text for pattern in oom_patterns)


def extract_best_result(run_root: str, run_id: str) -> dict:
    """Extract best result from an experiment's output."""
    base_path = Path(run_root) / run_id
    best_info_path = base_path / "checkpoints" / "best_model" / "best_info.json"

    result = {
        "run_id": run_id,
        "status": "unknown",
        "best_step": None,
        "best_ndtw": None,
        "best_dtw": None,
        "best_ate": None,
        "best_fde": None,
        "final_loss": None,
        "total_steps": None,
    }

    # Read best_info.json
    if best_info_path.exists():
        with open(best_info_path) as f:
            info = json.load(f)
        result["best_step"] = info.get("step")
        result["best_ndtw"] = info.get("value")
        result["status"] = "completed"

    # Read training log for additional metrics
    log_path = base_path / "training_log.jsonl"
    if log_path.exists():
        eval_entries = []
        last_entry = None
        with open(log_path) as f:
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
            result["final_loss"] = last_entry.get("train/total_loss")

        # Find best eval entry
        if eval_entries:
            best_eval = max(eval_entries, key=lambda e: e.get("eval/ndtw_mean", 0))
            result["best_ndtw"] = best_eval.get("eval/ndtw_mean")
            result["best_dtw"] = best_eval.get("eval/dtw_mean")
            result["best_ate"] = best_eval.get("eval/ate_mean")
            result["best_fde"] = best_eval.get("eval/fde_mean")
            result["best_step"] = best_eval.get("step")

    return result


def run_experiment(exp: dict, gpu: int = 0, timeout: int = 10800,
                   dry_run: bool = False) -> dict:
    """Run a single experiment with error handling."""
    exp_id = exp["id"]
    overrides = exp.get("overrides", {})
    run_id = overrides.get("run_id", exp_id)
    run_root = overrides.get("run_root_dir", "outputs/ablation")

    cmd = build_command(exp)
    cmd_str = " ".join(cmd)

    result = {
        "id": exp_id,
        "run_id": run_id,
        "category": exp.get("category", ""),
        "description": exp.get("description", ""),
        "priority": exp.get("priority", 99),
        "status": "pending",
        "error": None,
        "duration_s": 0,
        "command": cmd_str,
    }

    if dry_run:
        print(f"\n{'='*60}")
        print(f"[DRY RUN] {exp_id}")
        print(f"  Command: {cmd_str}")
        print(f"{'='*60}")
        result["status"] = "dry_run"
        return result

    print(f"\n{'='*60}")
    print(f"[START] {exp_id} — {exp.get('description', '')}")
    print(f"  Priority: {exp.get('priority', '?')}")
    print(f"  Category: {exp.get('category', '?')}")
    print(f"  Command:  {cmd_str}")
    print(f"{'='*60}")

    # Set environment
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)

    start_time = time.time()

    try:
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )

        duration = time.time() - start_time
        result["duration_s"] = round(duration, 1)

        if proc.returncode == 0:
            result["status"] = "completed"
            print(f"[SUCCESS] {exp_id} completed in {duration:.0f}s")

            # Extract results
            best = extract_best_result(run_root, run_id)
            result.update(best)
        else:
            stderr = proc.stderr or ""
            if check_oom_error(stderr):
                result["status"] = "oom"
                result["error"] = "CUDA out of memory"
                print(f"[OOM] {exp_id} — CUDA out of memory after {duration:.0f}s")
                print("  Clearing GPU cache and continuing...")
                # Try to clear GPU memory
                try:
                    subprocess.run(
                        [sys.executable, "-c",
                         "import torch; torch.cuda.empty_cache(); print('GPU cache cleared')"],
                        env=env, timeout=30, capture_output=True
                    )
                except Exception:
                    pass
            else:
                result["status"] = "error"
                # Truncate error message
                error_msg = stderr[-500:] if len(stderr) > 500 else stderr
                result["error"] = error_msg.strip()
                print(f"[ERROR] {exp_id} failed after {duration:.0f}s")
                print(f"  Error: {error_msg[:200]}")

    except subprocess.TimeoutExpired:
        duration = time.time() - start_time
        result["status"] = "timeout"
        result["duration_s"] = round(duration, 1)
        result["error"] = "Timeout after {}s".format(timeout)
        print(f"[TIMEOUT] {exp_id} — exceeded {timeout}s limit")

    except Exception as e:
        duration = time.time() - start_time
        result["status"] = "exception"
        result["duration_s"] = round(duration, 1)
        result["error"] = str(e)
        print(f"[EXCEPTION] {exp_id}: {e}")
        traceback.print_exc()

    return result


def save_results_csv(results: list, output_path: str):
    """Save experiment results to CSV."""
    if not results:
        return

    fieldnames = [
        "id", "category", "priority", "status", "duration_s",
        "best_step", "best_ndtw", "best_dtw", "best_ate", "best_fde",
        "final_loss", "total_steps", "error", "description",
    ]

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            writer.writerow(r)

    print(f"\nResults saved to: {output_path}")


def print_summary(results: list):
    """Print a summary table of all experiment results."""
    print(f"\n{'='*80}")
    print("EXPERIMENT SUMMARY")
    print(f"{'='*80}")
    print("{:<20s} {:>8s} {:>8s} {:>8s} {:>8s} {:>8s} {:>10s}".format(
        "ID", "Status", "NDTW", "DTW", "ATE", "FDE", "Duration"
    ))
    print("-" * 80)

    for r in results:
        ndtw = "{:.4f}".format(r["best_ndtw"]) if r.get("best_ndtw") else "---"
        dtw = "{:.2f}".format(r["best_dtw"]) if r.get("best_dtw") else "---"
        ate = "{:.3f}".format(r["best_ate"]) if r.get("best_ate") else "---"
        fde = "{:.3f}".format(r["best_fde"]) if r.get("best_fde") else "---"
        dur = "{:.0f}s".format(r["duration_s"]) if r.get("duration_s") else "---"

        print("{:<20s} {:>8s} {:>8s} {:>8s} {:>8s} {:>8s} {:>10s}".format(
            r["id"][:20], r["status"][:8], ndtw, dtw, ate, fde, dur
        ))

    completed = sum(1 for r in results if r["status"] == "completed")
    failed = sum(1 for r in results if r["status"] in ("error", "oom", "timeout", "exception"))
    print("-" * 80)
    print("Total: {} experiments | {} completed | {} failed".format(
        len(results), completed, failed
    ))


def main():
    parser = argparse.ArgumentParser(description="UAV-VLA Experiment Runner")
    parser.add_argument("--config", type=str, required=True,
                        help="Path to experiments.yaml")
    parser.add_argument("--priority", type=int, default=None,
                        help="Max priority level to run (1=must, 2=important, 3=optional)")
    parser.add_argument("--only", type=str, default=None,
                        help="Comma-separated list of experiment IDs to run")
    parser.add_argument("--category", type=str, default=None,
                        help="Only run experiments of this category")
    parser.add_argument("--skip_completed", action="store_true",
                        help="Skip experiments that already have best_info.json")
    parser.add_argument("--gpu", type=int, default=0,
                        help="GPU device index (default: 0)")
    parser.add_argument("--timeout", type=int, default=10800,
                        help="Timeout per experiment in seconds (default: 3h)")
    parser.add_argument("--dry_run", action="store_true",
                        help="Print commands without executing")
    parser.add_argument("--output", type=str, default="outputs/ablation/results_summary.csv",
                        help="Path for results CSV")
    args = parser.parse_args()

    # Load config
    config = load_experiment_config(args.config)
    experiments = config.get("experiments", [])

    print(f"Loaded {len(experiments)} experiments from {args.config}")

    # Parse --only
    only_list = args.only.split(",") if args.only else None

    # Filter
    experiments = filter_experiments(
        experiments,
        priority=args.priority,
        only=only_list,
        category=args.category,
        skip_completed=args.skip_completed,
    )

    print(f"Running {len(experiments)} experiments (GPU: {args.gpu})")
    if args.priority:
        print(f"  Priority filter: <= {args.priority}")

    # Run experiments
    results = []
    total_start = time.time()

    for i, exp in enumerate(experiments):
        print(f"\n[{i+1}/{len(experiments)}] Running {exp['id']}...")
        result = run_experiment(
            exp,
            gpu=args.gpu,
            timeout=args.timeout,
            dry_run=args.dry_run,
        )
        results.append(result)

        # Save intermediate results after each experiment
        save_results_csv(results, args.output)

    total_duration = time.time() - total_start

    # Final summary
    print_summary(results)
    print(f"\nTotal wall time: {total_duration:.0f}s ({total_duration/3600:.1f}h)")

    # Save final results
    save_results_csv(results, args.output)

    # Auto-generate LaTeX tables and plots if completed experiments exist
    completed = [r for r in results if r["status"] == "completed"]
    if completed and not args.dry_run:
        print("\nGenerating analysis outputs...")
        scripts_dir = Path(__file__).parent

        # Generate LaTeX tables
        latex_script = scripts_dir / "generate_latex_tables.py"
        if latex_script.exists():
            try:
                subprocess.run(
                    [sys.executable, str(latex_script), "--input", args.output],
                    timeout=60, capture_output=True
                )
                print("  LaTeX tables generated.")
            except Exception as e:
                print(f"  LaTeX generation failed: {e}")

        # Generate plots
        plot_script = scripts_dir / "plot_ablation_charts.py"
        if plot_script.exists():
            try:
                subprocess.run(
                    [sys.executable, str(plot_script), "--input", args.output],
                    timeout=60, capture_output=True
                )
                print("  Ablation charts generated.")
            except Exception as e:
                print(f"  Plot generation failed: {e}")


if __name__ == "__main__":
    main()

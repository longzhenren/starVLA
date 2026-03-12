#!/usr/bin/env python3
"""
提取8小时实验管道结果
Extract results from 8-hour experiment pipeline
"""

import json
import re
from pathlib import Path
from typing import Dict, Optional

def extract_metrics_from_log(log_file: Path) -> Optional[Dict]:
    """从实验日志中提取评估指标"""
    if not log_file.exists():
        return None

    with open(log_file, 'r') as f:
        content = f.read()

    # 查找最后一次评估结果 (step 4000)
    # 格式: eval/ndtw_mean=0.7373, eval/ate_mean=1.85, eval/fde_mean=1.81
    pattern = r'eval/ndtw_mean=([\d.]+).*?eval/ate_mean=([\d.]+).*?eval/fde_mean=([\d.]+)'
    matches = list(re.finditer(pattern, content, re.DOTALL))

    if not matches:
        return None

    # 取最后一次评估结果
    last_match = matches[-1]

    return {
        "ndtw_mean": float(last_match.group(1)),
        "ate_mean": float(last_match.group(2)),
        "fde_mean": float(last_match.group(3))
    }

def generate_summary(output_dir: Path) -> Dict:
    """生成实验结果摘要"""

    # 实验配置
    experiments = {
        # Phase 1: Hyperparameter Search
        "hp_lr_1.5e-4": {
            "phase": "hp_search",
            "description": "Learning rate 1.5e-4"
        },
        "hp_lr_3e-4": {
            "phase": "hp_search",
            "description": "Learning rate 3e-4"
        },
        "hp_warmup_200": {
            "phase": "hp_search",
            "description": "Warmup steps 200"
        },

        # Phase 2: Loss Function Optimization
        "loss_base_2.0": {
            "phase": "loss_search",
            "description": "Base loss weight 2.0"
        },
        "loss_endpoint_1.0": {
            "phase": "loss_search",
            "description": "Endpoint loss weight 1.0"
        },
        "loss_physics_0.5": {
            "phase": "loss_search",
            "description": "Physics loss weight 0.5"
        },

        # Phase 3: Ablation Studies
        "ablation_no_depth": {
            "phase": "ablation",
            "description": "Without depth information"
        },
        "ablation_no_delta": {
            "phase": "ablation",
            "description": "Without delta positioning"
        },
        "ablation_base_only": {
            "phase": "ablation",
            "description": "Base loss only"
        }
    }

    results = {}

    # 提取每个实验的结果
    for exp_name, exp_config in experiments.items():
        log_file = output_dir / f"{exp_name}.log"
        metrics = extract_metrics_from_log(log_file)

        if metrics:
            results[exp_name] = {
                "phase": exp_config["phase"],
                "description": exp_config["description"],
                "result": metrics
            }
            print(f"✓ Extracted results for {exp_name}: NDTW={metrics['ndtw_mean']:.4f}")
        else:
            print(f"✗ No results found for {exp_name}")

    # 找出每个阶段的最佳结果
    best_by_phase = {}

    for phase in ["hp_search", "loss_search", "ablation"]:
        phase_results = [(name, r) for name, r in results.items() if r["phase"] == phase]

        if phase_results:
            best_name, best_result = max(phase_results, key=lambda x: x[1]["result"]["ndtw_mean"])
            best_by_phase[phase] = {
                "name": best_name,
                "description": best_result["description"],
                "ndtw": best_result["result"]["ndtw_mean"],
                "ate": best_result["result"]["ate_mean"],
                "fde": best_result["result"]["fde_mean"]
            }

    summary = {
        "results": results,
        "best_by_phase": best_by_phase,
        "total_experiments": len(experiments),
        "completed_experiments": len(results)
    }

    return summary

def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description="Extract results from 8-hour experiment pipeline")
    parser.add_argument("--output-dir", type=str, default="outputs/8hour_experiments",
                       help="Directory containing experiment logs")
    parser.add_argument("--save-path", type=str, default="outputs/8hour_experiments/summary.json",
                       help="Path to save summary JSON")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)

    if not output_dir.exists():
        print(f"Error: Output directory {output_dir} does not exist")
        return 1

    print("="*60)
    print("Extracting results from 8-hour experiment pipeline")
    print("="*60)
    print()

    # 生成摘要
    summary = generate_summary(output_dir)

    # 保存摘要
    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    with open(save_path, 'w') as f:
        json.dump(summary, f, indent=2)

    print()
    print("="*60)
    print("Summary")
    print("="*60)
    print(f"Total experiments: {summary['total_experiments']}")
    print(f"Completed experiments: {summary['completed_experiments']}")
    print()

    if summary['best_by_phase']:
        print("Best results by phase:")
        for phase, best in summary['best_by_phase'].items():
            print(f"  {phase}: {best['description']} (NDTW={best['ndtw']:.4f})")

    print()
    print(f"✓ Summary saved to {save_path}")
    print("="*60)

    return 0

if __name__ == "__main__":
    exit(main())

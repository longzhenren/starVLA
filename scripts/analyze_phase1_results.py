#!/usr/bin/env python3
"""
分析扩展超参数搜索Phase 1结果
Analyze Extended Hyperparameter Search Phase 1 Results
"""

import json
import re
from pathlib import Path
from typing import Dict, Optional

def extract_results_from_log(log_file: Path) -> Optional[Dict]:
    """从日志文件提取评估结果"""
    if not log_file.exists():
        return None

    with open(log_file, 'r') as f:
        content = f.read()

    # 查找eval结果
    pattern = r'eval/ndtw_mean=([\d.]+).*?eval/ate_mean=([\d.]+).*?eval/fde_mean=([\d.]+)'
    matches = list(re.finditer(pattern, content, re.DOTALL))

    if not matches:
        return None

    last_match = matches[-1]
    return {
        "ndtw_mean": float(last_match.group(1)),
        "ate_mean": float(last_match.group(2)),
        "fde_mean": float(last_match.group(3))
    }

def main():
    output_dir = Path("outputs/extended_hp_search")

    print("=" * 60)
    print("分析扩展超参数搜索Phase 1结果")
    print("Analyzing Extended Hyperparameter Search Phase 1 Results")
    print("=" * 60)
    print()

    # Phase 1实验列表
    experiments = {
        "lr_5e-5": {"lr": 5e-5},
        "lr_1e-4": {"lr": 1e-4},
        "lr_1.5e-4": {"lr": 1.5e-4},
        "lr_2e-4": {"lr": 2e-4},
        "lr_3e-4": {"lr": 3e-4},
        "lr_5e-4": {"lr": 5e-4},
    }

    results = {}
    for exp_name, config in experiments.items():
        log_file = output_dir / f"{exp_name}.log"
        metrics = extract_results_from_log(log_file)
        if metrics:
            results[exp_name] = {
                "config": config,
                "metrics": metrics
            }
            print(f"✓ {exp_name}: NDTW={metrics['ndtw_mean']:.4f}, ATE={metrics['ate_mean']:.2f}, FDE={metrics['fde_mean']:.2f}")
        else:
            print(f"✗ {exp_name}: 未找到结果")

    if not results:
        print("\n⚠️  没有找到任何完成的实验结果")
        return

    # 找到最佳配置
    best_exp = max(results.items(), key=lambda x: x[1]["metrics"]["ndtw_mean"])
    best_name, best_data = best_exp

    print()
    print("=" * 60)
    print("Phase 1最佳配置")
    print("=" * 60)
    print(f"实验: {best_name}")
    print(f"Learning Rate: {best_data['config']['lr']}")
    print(f"NDTW: {best_data['metrics']['ndtw_mean']:.4f}")
    print(f"ATE: {best_data['metrics']['ate_mean']:.2f}")
    print(f"FDE: {best_data['metrics']['fde_mean']:.2f}")
    print()

    # 保存结果
    summary = {
        "best_experiment": best_name,
        "best_config": best_data["config"],
        "best_metrics": best_data["metrics"],
        "all_results": {k: v["metrics"] for k, v in results.items()}
    }

    summary_file = output_dir / "phase1_summary.json"
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"✓ 结果已保存到: {summary_file}")
    print()
    print("下一步: 使用最佳学习率启动Phase 2 (Warmup Steps Search)")
    print(f"  bash scripts/run_extended_hp_search_phase2.sh {best_data['config']['lr']}")
    print("=" * 60)

if __name__ == "__main__":
    main()

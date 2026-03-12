#!/usr/bin/env python3
"""
分析Phase 1+2结果，找到最佳配置
Analyze Phase 1+2 results and find best configuration
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import yaml

def extract_results_from_log(log_file: Path) -> Dict:
    """从日志文件提取评估结果"""
    if not log_file.exists():
        return None

    with open(log_file, 'r') as f:
        content = f.read()

    # 查找eval结果
    import re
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

def analyze_phase1_results(output_dir: Path) -> Tuple[str, Dict]:
    """分析Phase 1超参数搜索结果"""
    experiments = {
        "hp_lr_1.5e-4": {"lr": 1.5e-4, "warmup": 400},
        "hp_lr_3e-4": {"lr": 3e-4, "warmup": 400},
        "hp_warmup_200": {"lr": 2e-4, "warmup": 200}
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

    # 找到最佳配置（NDTW最高）
    best_exp = max(results.items(), key=lambda x: x[1]["metrics"]["ndtw_mean"])

    print("\n" + "="*60)
    print("Phase 1: 超参数搜索结果")
    print("="*60)
    for exp_name, data in sorted(results.items(), key=lambda x: x[1]["metrics"]["ndtw_mean"], reverse=True):
        metrics = data["metrics"]
        config = data["config"]
        print(f"{exp_name}:")
        print(f"  LR={config['lr']}, Warmup={config['warmup']}")
        print(f"  NDTW={metrics['ndtw_mean']:.4f}, ATE={metrics['ate_mean']:.2f}, FDE={metrics['fde_mean']:.2f}")

    print(f"\n最佳配置: {best_exp[0]}")
    print(f"  LR={best_exp[1]['config']['lr']}, Warmup={best_exp[1]['config']['warmup']}")
    print(f"  NDTW={best_exp[1]['metrics']['ndtw_mean']:.4f}")

    return best_exp[0], best_exp[1]["config"]

def analyze_phase2_results(output_dir: Path) -> Tuple[str, Dict]:
    """分析Phase 2损失函数优化结果"""
    experiments = {
        "loss_base_2.0": {"lambda_base": 2.0, "lambda_endpoint": 0.5, "lambda_physics": 0.3},
        "loss_endpoint_1.0": {"lambda_base": 1.0, "lambda_endpoint": 1.0, "lambda_physics": 0.3},
        "loss_physics_0.5": {"lambda_base": 1.0, "lambda_endpoint": 0.5, "lambda_physics": 0.5}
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

    if not results:
        print("\n⚠️  Phase 2结果尚未完成")
        return None, None

    # 找到最佳配置（NDTW最高）
    best_exp = max(results.items(), key=lambda x: x[1]["metrics"]["ndtw_mean"])

    print("\n" + "="*60)
    print("Phase 2: 损失函数优化结果")
    print("="*60)
    for exp_name, data in sorted(results.items(), key=lambda x: x[1]["metrics"]["ndtw_mean"], reverse=True):
        metrics = data["metrics"]
        config = data["config"]
        print(f"{exp_name}:")
        print(f"  λ_base={config['lambda_base']}, λ_endpoint={config['lambda_endpoint']}, λ_physics={config['lambda_physics']}")
        print(f"  NDTW={metrics['ndtw_mean']:.4f}, ATE={metrics['ate_mean']:.2f}, FDE={metrics['fde_mean']:.2f}")

    print(f"\n最佳配置: {best_exp[0]}")
    print(f"  λ_base={best_exp[1]['config']['lambda_base']}, λ_endpoint={best_exp[1]['config']['lambda_endpoint']}, λ_physics={best_exp[1]['config']['lambda_physics']}")
    print(f"  NDTW={best_exp[1]['metrics']['ndtw_mean']:.4f}")

    return best_exp[0], best_exp[1]["config"]

def update_baseline_config(best_hp: Dict, best_loss: Dict, config_path: Path):
    """更新baseline配置文件"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # 更新超参数
    config['trainer']['learning_rate']['base'] = best_hp['lr']
    config['trainer']['learning_rate']['action_model'] = best_hp['lr']
    config['trainer']['num_warmup_steps'] = best_hp['warmup']

    # 更新损失函数权重
    if best_loss:
        config['loss']['lambda_base'] = best_loss['lambda_base']
        config['loss']['lambda_endpoint'] = best_loss['lambda_endpoint']
        config['loss']['lambda_physics'] = best_loss['lambda_physics']

    # 保存更新后的配置
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    print(f"\n✓ 已更新baseline配置: {config_path}")

def main():
    output_dir = Path("outputs/8hour_experiments")
    config_path = Path("starVLA/config/training/baseline_full_training.yaml")

    print("="*60)
    print("分析Phase 1+2结果，生成最佳baseline配置")
    print("="*60)

    # 分析Phase 1
    best_hp_name, best_hp = analyze_phase1_results(output_dir)

    # 分析Phase 2
    best_loss_name, best_loss = analyze_phase2_results(output_dir)

    # 更新baseline配置
    update_baseline_config(best_hp, best_loss, config_path)

    print("\n" + "="*60)
    print("最佳配置总结")
    print("="*60)
    print(f"超参数: LR={best_hp['lr']}, Warmup={best_hp['warmup']}")
    if best_loss:
        print(f"损失函数: λ_base={best_loss['lambda_base']}, λ_endpoint={best_loss['lambda_endpoint']}, λ_physics={best_loss['lambda_physics']}")
    print(f"\n配置文件已更新: {config_path}")
    print("\n下一步:")
    print("  1. 启动完整训练: bash scripts/train_baseline_full.sh")
    print("  2. 完整训练完成后，执行消融实验: bash scripts/run_ablation_experiments.sh")
    print("="*60)

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Phase 3: 全面评估实验 (使用最佳超参数)
Comprehensive Evaluation Experiments with Best Hyperparameters

基于Phase 1+2找到的最佳超参数:
- Learning Rate: 2e-4
- Warmup Steps: 200
- Expected NDTW: 0.7433 (+3.8% vs baseline 0.7164)

实验设计:
1. 完整训练 (10000步) - 使用最佳超参数
2. 不同训练步数对比 (4000 vs 6000 vs 8000 vs 10000)
3. 不同评估间隔对比 (500 vs 1000 vs 2000)
"""

import os
import sys
import json
import subprocess
import time
from pathlib import Path
from datetime import datetime
import yaml

# 实验配置
EXPERIMENTS = [
    {
        "id": "phase3_full_10k",
        "name": "Full Training 10K Steps (Best HP)",
        "description": "完整训练10000步，使用最佳超参数",
        "max_train_steps": 10000,
        "eval_interval": 1000,
        "save_interval": 2000,
    },
    {
        "id": "phase3_compare_6k",
        "name": "Training 6K Steps (Best HP)",
        "description": "训练6000步对比",
        "max_train_steps": 6000,
        "eval_interval": 1000,
        "save_interval": 2000,
    },
    {
        "id": "phase3_compare_8k",
        "name": "Training 8K Steps (Best HP)",
        "description": "训练8000步对比",
        "max_train_steps": 8000,
        "eval_interval": 1000,
        "save_interval": 2000,
    },
    {
        "id": "phase3_eval_500",
        "name": "Eval Interval 500 (4K Steps)",
        "description": "评估间隔500步对比",
        "max_train_steps": 4000,
        "eval_interval": 500,
        "save_interval": 2000,
    },
]

def create_config_file(exp_id: str, exp_config: dict) -> str:
    """创建实验配置文件"""
    config_path = f"/tmp/{exp_id}.yaml"

    # 基于uav_vla_hf.yaml创建配置
    base_config_path = "starVLA/config/training/uav_vla_hf.yaml"

    # 读取基础配置
    with open(base_config_path, 'r') as f:
        base_config = yaml.safe_load(f)

    # 更新配置 - 使用最佳超参数
    base_config["run_id"] = exp_id
    base_config["run_root_dir"] = f"outputs/{exp_id}"

    # 最佳超参数
    base_config["trainer"]["learning_rate"]["base"] = 2e-4
    base_config["trainer"]["learning_rate"]["action_model"] = 2e-4
    base_config["trainer"]["num_warmup_steps"] = 200

    # 实验特定配置
    base_config["trainer"]["max_train_steps"] = exp_config["max_train_steps"]
    base_config["trainer"]["eval_interval"] = exp_config["eval_interval"]
    base_config["trainer"]["save_interval"] = exp_config["save_interval"]

    # 使用本地parquet数据而非HF Hub
    base_config["datasets"]["vla_data"]["data_dir"] = "/media/user/APP/parquet_files/"
    base_config["datasets"]["vla_data"]["dataset_name"] = None  # 不使用HF Hub

    # 保存配置
    with open(config_path, 'w') as f:
        yaml.dump(base_config, f, default_flow_style=False)

    return config_path

def run_experiment(exp: dict) -> dict:
    """运行单个实验"""
    exp_id = exp["id"]
    exp_name = exp["name"]

    print("=" * 80)
    print(f"开始实验: {exp_name}")
    print(f"实验ID: {exp_id}")
    print(f"描述: {exp['description']}")
    print("=" * 80)

    # 创建配置文件
    config_path = create_config_file(exp_id, exp)
    print(f"配置文件: {config_path}")

    # 创建日志目录
    log_dir = Path("outputs/phase3_logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"{exp_id}.log"

    # 运行训练 (在conda环境中)
    cmd = [
        "bash", "-c",
        f"source ~/miniconda3/etc/profile.d/conda.sh && conda activate uav-vla && "
        f"export HF_HUB_OFFLINE=1 && export TRANSFORMERS_OFFLINE=1 && "
        f"python3 -m starVLA.training.train_uav_vla --config_yaml {config_path}"
    ]

    print(f"命令: {' '.join(cmd)}")
    print(f"日志: {log_file}")
    print()

    start_time = time.time()

    with open(log_file, 'w') as f:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        for line in process.stdout:
            f.write(line)
            f.flush()
            # 实时打印关键信息
            if any(keyword in line for keyword in ["eval/ndtw", "eval/ate", "eval/fde", "Step", "Epoch"]):
                print(line.strip())

        process.wait()

    elapsed_time = time.time() - start_time

    # 提取结果
    results = extract_results(log_file)
    results["elapsed_time"] = elapsed_time
    results["exp_id"] = exp_id
    results["exp_name"] = exp_name
    results["max_train_steps"] = exp["max_train_steps"]

    print()
    print("=" * 80)
    print(f"实验完成: {exp_name}")
    print(f"NDTW: {results.get('ndtw', 'N/A')}")
    print(f"ATE: {results.get('ate', 'N/A')}")
    print(f"FDE: {results.get('fde', 'N/A')}")
    print(f"用时: {elapsed_time:.1f}秒")
    print("=" * 80)
    print()

    return results

def extract_results(log_file: Path) -> dict:
    """从日志文件提取结果"""
    results = {}

    with open(log_file, 'r') as f:
        lines = f.readlines()

    # 提取最后一次评估的指标
    for line in reversed(lines):
        if "eval/ndtw_mean" in line and "ndtw" not in results:
            try:
                results["ndtw"] = float(line.split("eval/ndtw_mean=")[1].split()[0])
            except:
                pass
        if "eval/ate_mean" in line and "ate" not in results:
            try:
                results["ate"] = float(line.split("eval/ate_mean=")[1].split()[0])
            except:
                pass
        if "eval/fde_mean" in line and "fde" not in results:
            try:
                results["fde"] = float(line.split("eval/fde_mean=")[1].split()[0])
            except:
                pass

        if all(k in results for k in ["ndtw", "ate", "fde"]):
            break

    return results

def main():
    print("=" * 80)
    print("Phase 3: 全面评估实验 (使用最佳超参数)")
    print("Comprehensive Evaluation with Best Hyperparameters")
    print("=" * 80)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"实验数量: {len(EXPERIMENTS)}")
    print()
    print("最佳超参数 (来自Phase 1+2):")
    print("  Learning Rate: 2e-4")
    print("  Warmup Steps: 200")
    print("  Baseline NDTW: 0.7164")
    print("  Best HP NDTW: 0.7433 (+3.8%)")
    print("=" * 80)
    print()

    # 运行所有实验
    all_results = []
    for exp in EXPERIMENTS:
        results = run_experiment(exp)
        all_results.append(results)

    # 保存结果
    results_file = Path("outputs/phase3_logs/phase3_results.json")
    with open(results_file, 'w') as f:
        json.dump(all_results, f, indent=2)

    # 打印汇总
    print()
    print("=" * 80)
    print("Phase 3 实验汇总")
    print("=" * 80)

    # 添加baseline对比
    baseline_ndtw = 0.7164
    best_hp_ndtw = 0.7433

    print(f"\nBaseline (4000步): NDTW={baseline_ndtw:.4f}")
    print(f"Best HP (4000步): NDTW={best_hp_ndtw:.4f} (+{(best_hp_ndtw/baseline_ndtw-1)*100:.1f}%)")
    print()

    for result in all_results:
        ndtw = result.get("ndtw", 0)
        ate = result.get("ate", 0)
        fde = result.get("fde", 0)
        steps = result.get("max_train_steps", 0)
        improvement = (ndtw / baseline_ndtw - 1) * 100 if ndtw > 0 else 0

        print(f"{result['exp_name']} ({steps}步):")
        print(f"  NDTW: {ndtw:.4f} ({improvement:+.1f}% vs baseline)")
        print(f"  ATE: {ate:.2f}")
        print(f"  FDE: {fde:.2f}")
        print()

    print(f"结果已保存: {results_file}")
    print("=" * 80)

if __name__ == "__main__":
    main()

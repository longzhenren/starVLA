#!/usr/bin/env python3
"""
Phase 5.1: PVA vs VA 模式对比实验
PVA vs VA Mode Comparison Experiments

对比两种状态表示模式的效果:
- PVA: Position + Velocity + Acceleration (当前模型, [B,H,9])
- VA: Velocity + Acceleration only (无位置信息, [B,H,6])

实验设计:
1. 使用最佳超参数 (LR=2e-4, Warmup=200)
2. 对比不同训练步数 (4K vs 10K)
3. 对比不同模型架构 (GR00T vs OFT)
4. 对比不同模型规模 (3B vs 2B vs 4B)
"""

import os
import sys
import json
import subprocess
import time
from pathlib import Path
from datetime import datetime
import yaml

# Phase 5.1 实验配置
EXPERIMENTS = [
    # GR00T 架构对比 (4K steps)
    {
        "id": "phase5_pva_gr00t_4k",
        "name": "PVA + GR00T (4K steps)",
        "description": "当前模型 (PVA) 基线",
        "framework": "QwenGR00T",
        "input_mode": "PVA",
        "output_mode": "PVA",
        "max_train_steps": 4000,
        "eval_interval": 1000,
    },
    {
        "id": "phase5_va_gr00t_4k",
        "name": "VA + GR00T (4K steps)",
        "description": "仅动力学信息 (VA)",
        "framework": "QwenGR00T",
        "input_mode": "VA",
        "output_mode": "VA",
        "max_train_steps": 4000,
        "eval_interval": 1000,
    },

    # GR00T 架构对比 (10K steps)
    {
        "id": "phase5_pva_gr00t_10k",
        "name": "PVA + GR00T (10K steps)",
        "description": "当前模型 (PVA) 扩展训练",
        "framework": "QwenGR00T",
        "input_mode": "PVA",
        "output_mode": "PVA",
        "max_train_steps": 10000,
        "eval_interval": 1000,
    },
    {
        "id": "phase5_va_gr00t_10k",
        "name": "VA + GR00T (10K steps)",
        "description": "仅动力学信息 (VA) 扩展训练",
        "framework": "QwenGR00T",
        "input_mode": "VA",
        "output_mode": "VA",
        "max_train_steps": 10000,
        "eval_interval": 1000,
    },

    # OFT 架构对比
    {
        "id": "phase5_pva_oft_4k",
        "name": "PVA + OFT (4K steps)",
        "description": "OFT架构 + PVA",
        "framework": "QwenOFT",
        "input_mode": "PVA",
        "output_mode": "PVA",
        "max_train_steps": 4000,
        "eval_interval": 1000,
    },
    {
        "id": "phase5_va_oft_4k",
        "name": "VA + OFT (4K steps)",
        "description": "OFT架构 + VA",
        "framework": "QwenOFT",
        "input_mode": "VA",
        "output_mode": "VA",
        "max_train_steps": 4000,
        "eval_interval": 1000,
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

    # 更新配置
    base_config["run_id"] = exp_id
    base_config["run_root_dir"] = f"outputs/{exp_id}"

    # 最佳超参数
    base_config["trainer"]["learning_rate"]["base"] = 2e-4
    base_config["trainer"]["learning_rate"]["action_model"] = 2e-4
    base_config["trainer"]["num_warmup_steps"] = 200
    base_config["trainer"]["max_train_steps"] = exp_config["max_train_steps"]
    base_config["trainer"]["eval_interval"] = exp_config["eval_interval"]
    base_config["trainer"]["save_interval"] = 2000

    # 使用本地parquet数据
    base_config["datasets"]["vla_data"]["data_dir"] = "/media/user/APP/parquet_files/"
    base_config["datasets"]["vla_data"]["dataset_name"] = None

    # 状态模式配置
    if "state_manager" not in base_config["datasets"]["vla_data"]:
        base_config["datasets"]["vla_data"]["state_manager"] = {}

    base_config["datasets"]["vla_data"]["state_manager"]["input_mode"] = exp_config["input_mode"]
    base_config["datasets"]["vla_data"]["state_manager"]["output_mode"] = exp_config["output_mode"]

    # 模型框架配置
    base_config["framework"]["name"] = exp_config["framework"]

    # 根据模式调整 action_dim 和 state_dim
    if exp_config["input_mode"] == "VA":
        base_config["framework"]["action_model"]["action_dim"] = 6
        base_config["framework"]["action_model"]["state_dim"] = 6
    else:  # PVA
        base_config["framework"]["action_model"]["action_dim"] = 9
        base_config["framework"]["action_model"]["state_dim"] = 9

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
    print(f"模式: {exp['input_mode']} → {exp['output_mode']}")
    print(f"框架: {exp['framework']}")
    print("=" * 80)

    # 创建配置文件
    config_path = create_config_file(exp_id, exp)
    print(f"配置文件: {config_path}")

    # 创建日志目录
    log_dir = Path("outputs/phase5_logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"{exp_id}.log"

    # 运行训练
    cmd = [
        "bash", "-c",
        f"source ~/miniconda3/etc/profile.d/conda.sh && conda activate uav-vla && "
        f"export HF_HUB_OFFLINE=1 && export TRANSFORMERS_OFFLINE=1 && "
        f"python3 -m starVLA.training.train_uav_vla --config_yaml {config_path}"
    ]

    print(f"命令: {' '.join(cmd[:2])} ...")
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
    results["input_mode"] = exp["input_mode"]
    results["output_mode"] = exp["output_mode"]
    results["framework"] = exp["framework"]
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
    print("Phase 5.1: PVA vs VA 模式对比实验")
    print("PVA vs VA Mode Comparison Experiments")
    print("=" * 80)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"实验数量: {len(EXPERIMENTS)}")
    print()
    print("最佳超参数 (来自Phase 1+2):")
    print("  Learning Rate: 2e-4")
    print("  Warmup Steps: 200")
    print("=" * 80)
    print()

    # 运行所有实验
    all_results = []
    for exp in EXPERIMENTS:
        results = run_experiment(exp)
        all_results.append(results)

    # 保存结果
    results_file = Path("outputs/phase5_logs/phase5_results.json")
    with open(results_file, 'w') as f:
        json.dump(all_results, f, indent=2)

    # 打印汇总
    print()
    print("=" * 80)
    print("Phase 5.1 实验汇总")
    print("=" * 80)

    # 按模式分组对比
    pva_results = [r for r in all_results if r["input_mode"] == "PVA"]
    va_results = [r for r in all_results if r["input_mode"] == "VA"]

    print("\nPVA 模式结果:")
    for result in pva_results:
        ndtw = result.get("ndtw", 0)
        print(f"  {result['exp_name']}: NDTW={ndtw:.4f}")

    print("\nVA 模式结果:")
    for result in va_results:
        ndtw = result.get("ndtw", 0)
        print(f"  {result['exp_name']}: NDTW={ndtw:.4f}")

    print(f"\n结果已保存: {results_file}")
    print("=" * 80)

if __name__ == "__main__":
    main()

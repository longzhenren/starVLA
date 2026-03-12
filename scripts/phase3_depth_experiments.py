#!/usr/bin/env python3
"""
Phase 4: 深度信息引入实验
Depth Information Integration Experiments

对比不同设计的效果:
1. Depth-Expert WITHOUT time information (use_time_conditioning=False)
2. Depth-Expert WITH time information (use_time_conditioning=True)

使用Phase 1+2找到的最佳超参数:
- Learning Rate: 2e-4
- Warmup Steps: 200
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
        "id": "phase4_depth_no_time",
        "name": "Depth-Expert WITHOUT Time Conditioning",
        "description": "深度信息引入（无时间条件）",
        "max_train_steps": 4000,
        "eval_interval": 1000,
        "save_interval": 2000,
        "use_time_conditioning": False,
    },
    {
        "id": "phase4_depth_with_time",
        "name": "Depth-Expert WITH Time Conditioning",
        "description": "深度信息引入（有时间条件）",
        "max_train_steps": 4000,
        "eval_interval": 1000,
        "save_interval": 2000,
        "use_time_conditioning": True,
    },
]
                "min_weight": 0.1,
                "warmup_steps": 1000,
                "total_steps": 4000,
            },

            # 数据配置
            "datasets": {
                "vla_data": {
                    "use_depth": True,
                    "depth_normalization": "minmax",
                }
            },
        }
    },
    {
        "id": "phase3_depth_with_time",
        "name": "Depth-Expert WITH Time Conditioning",
        "config": {
            "run_id": "phase3_depth_with_time",
            "run_root_dir": "outputs/phase3_depth_with_time",

            # 使用最佳超参数
            "trainer": {
                "learning_rate": {
                    "base": 2e-4,
                    "qwen_vl_interface": 1e-5,
                    "action_model": 2e-4,
                    "depth_expert": 1e-4,
                },
                "num_warmup_steps": 200,
                "max_train_steps": 4000,  # 快速评估
                "eval_interval": 2000,
                "save_interval": 2000,
            },

            # Depth-Expert配置 (有时间条件)
            "depth_expert": {
                "enabled": True,
                "use_time_conditioning": True,
                "rgb_dim": 2048,
                "depth_dim": 512,
                "num_depth_tokens": 16,
                "num_layers": 3,
                "num_heads": 8,
                "dropout": 0.1,
            },

            # 深度损失调度
            "depth_loss_scheduler": {
                "max_weight": 1.0,
                "min_weight": 0.1,
                "warmup_steps": 1000,
                "total_steps": 4000,
            },

            # 数据配置
            "datasets": {
                "vla_data": {
                    "use_depth": True,
                    "depth_normalization": "minmax",
                }
            },
        }
    },
]

def create_config_file(exp_id: str, config: dict) -> str:
    """创建实验配置文件"""
    config_path = f"/tmp/{exp_id}.yaml"

    # 基于uav_vla_hf.yaml创建配置
    base_config_path = "starVLA/config/training/uav_vla_hf.yaml"

    # 读取基础配置
    import yaml
    with open(base_config_path, 'r') as f:
        base_config = yaml.safe_load(f)

    # 更新配置
    def deep_update(base, update):
        for key, value in update.items():
            if isinstance(value, dict) and key in base and isinstance(base[key], dict):
                deep_update(base[key], value)
            else:
                base[key] = value

    deep_update(base_config, config)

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
    print("=" * 80)

    # 创建配置文件
    config_path = create_config_file(exp_id, exp["config"])
    print(f"配置文件: {config_path}")

    # 创建日志目录
    log_dir = Path("outputs/phase3_logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"{exp_id}.log"

    # 运行训练
    cmd = [
        "python3", "-m", "starVLA.training.train_uav_vla",
        "--config_yaml", config_path,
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
    print("Phase 3: 深度信息引入实验")
    print("Depth Information Integration Experiments")
    print("=" * 80)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"实验数量: {len(EXPERIMENTS)}")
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

    print(f"\nBaseline (无深度): NDTW={baseline_ndtw:.4f}")
    print(f"Best HP (无深度): NDTW={best_hp_ndtw:.4f} (+{(best_hp_ndtw/baseline_ndtw-1)*100:.1f}%)")
    print()

    for result in all_results:
        ndtw = result.get("ndtw", 0)
        ate = result.get("ate", 0)
        fde = result.get("fde", 0)
        improvement = (ndtw / baseline_ndtw - 1) * 100 if ndtw > 0 else 0

        print(f"{result['exp_name']}:")
        print(f"  NDTW: {ndtw:.4f} ({improvement:+.1f}% vs baseline)")
        print(f"  ATE: {ate:.2f}")
        print(f"  FDE: {fde:.2f}")
        print()

    print(f"结果已保存: {results_file}")
    print("=" * 80)

if __name__ == "__main__":
    main()

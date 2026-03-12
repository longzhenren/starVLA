#!/usr/bin/env python3
"""
Delta + Depth 超参数搜索脚本
Hyperparameter Search for Delta + Depth Mode
"""

import os
import sys
import json
import subprocess
from pathlib import Path
from itertools import product

# 超参数搜索空间
SEARCH_SPACE = {
    "learning_rate": [5e-5, 1e-4, 2e-4],
    "lora_r": [4, 8, 16],
    "lambda_endpoint": [0.3, 0.5, 0.7],
    "lambda_smoothness": [0.05, 0.1, 0.2],
    "use_depth": [True, False],  # 测试深度图的影响
}

BASE_CONFIG = "starVLA/config/training/uav_vla_delta_depth.yaml"
OUTPUT_ROOT = "outputs/hp_search_delta_depth"
MAX_STEPS = 8000  # 每个实验8000步
EVAL_INTERVAL = 4000  # 4000步评估一次

def generate_experiment_configs():
    """生成所有实验配置"""
    experiments = []
    exp_id = 0

    # 生成所有超参数组合
    keys = list(SEARCH_SPACE.keys())
    values = [SEARCH_SPACE[k] for k in keys]

    for combo in product(*values):
        params = dict(zip(keys, combo))
        exp_id += 1

        exp_name = f"exp_{exp_id:03d}_lr{params['learning_rate']:.0e}_r{params['lora_r']}_ep{params['lambda_endpoint']}_sm{params['lambda_smoothness']}_depth{int(params['use_depth'])}"

        experiments.append({
            "exp_id": exp_id,
            "exp_name": exp_name,
            "params": params,
        })

    return experiments

def create_config_file(exp, base_config_path):
    """为实验创建配置文件"""
    import yaml

    # 读取基础配置
    with open(base_config_path, 'r') as f:
        config = yaml.safe_load(f)

    # 修改超参数
    params = exp["params"]
    config["run_id"] = exp["exp_name"]
    config["run_root_dir"] = f"{OUTPUT_ROOT}/{exp['exp_name']}"

    # 更新学习率
    config["trainer"]["learning_rate"]["base"] = params["learning_rate"]
    config["trainer"]["learning_rate"]["action_model"] = params["learning_rate"]

    # 更新LoRA参数
    config["lora"]["lora_r"] = params["lora_r"]
    config["lora"]["lora_alpha"] = params["lora_r"] * 2

    # 更新损失权重
    config["loss"]["lambda_endpoint"] = params["lambda_endpoint"]
    config["loss"]["lambda_smoothness"] = params["lambda_smoothness"]

    # 更新深度图配置
    config["datasets"]["vla_data"]["use_depth"] = params["use_depth"]
    config["framework"]["qwenvl"]["use_depth"] = params["use_depth"]

    # 更新训练步数和评估间隔
    config["trainer"]["max_train_steps"] = MAX_STEPS
    config["trainer"]["eval_interval"] = EVAL_INTERVAL

    # 保存配置文件
    config_dir = Path(OUTPUT_ROOT) / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / f"{exp['exp_name']}.yaml"

    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)

    return str(config_path)

def run_experiment(exp, config_path, gpu_id=0):
    """运行单个实验"""
    print(f"\n{'='*60}")
    print(f"Running Experiment {exp['exp_id']}: {exp['exp_name']}")
    print(f"GPU: {gpu_id}")
    print(f"Params: {exp['params']}")
    print(f"{'='*60}\n")

    # 设置环境变量
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    # 构建训练命令
    cmd = [
        "python", "-m", "starVLA.training.train_uav_vla",
        "--config_yaml", config_path,
    ]

    # 运行训练
    try:
        result = subprocess.run(
            cmd,
            env=env,
            check=True,
            capture_output=False,
        )
        return True
    except subprocess.CalledProcessError as e:
        print(f"Experiment {exp['exp_name']} failed with error: {e}")
        return False

def main():
    """主函数"""
    print("="*60)
    print("Delta + Depth 超参数搜索")
    print("Hyperparameter Search for Delta + Depth Mode")
    print("="*60)

    # 生成所有实验配置
    experiments = generate_experiment_configs()
    print(f"\n总共 {len(experiments)} 个实验配置")
    print(f"搜索空间:")
    for key, values in SEARCH_SPACE.items():
        print(f"  {key}: {values}")

    # 创建输出目录
    Path(OUTPUT_ROOT).mkdir(parents=True, exist_ok=True)

    # 保存实验列表
    exp_list_path = Path(OUTPUT_ROOT) / "experiments.json"
    with open(exp_list_path, 'w') as f:
        json.dump(experiments, f, indent=2)
    print(f"\n实验列表已保存到: {exp_list_path}")

    # 为每个实验创建配置文件
    print("\n创建配置文件...")
    for exp in experiments:
        config_path = create_config_file(exp, BASE_CONFIG)
        exp["config_path"] = config_path
        print(f"  {exp['exp_name']}: {config_path}")

    # 询问用户是否开始训练
    print(f"\n准备运行 {len(experiments)} 个实验")
    print(f"每个实验: {MAX_STEPS} 步, 评估间隔: {EVAL_INTERVAL} 步")

    response = input("\n是否开始训练? (y/n): ")
    if response.lower() != 'y':
        print("已取消")
        return

    # 检测可用GPU
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        )
        available_gpus = [int(x.strip()) for x in result.stdout.strip().split('\n')]
        print(f"\n检测到 {len(available_gpus)} 个GPU: {available_gpus}")
    except:
        available_gpus = [0]
        print(f"\n无法检测GPU，使用默认GPU 0")

    # 顺序运行实验（每个GPU一次运行一个）
    results = []
    for i, exp in enumerate(experiments):
        gpu_id = available_gpus[i % len(available_gpus)]
        success = run_experiment(exp, exp["config_path"], gpu_id)
        results.append({
            "exp_id": exp["exp_id"],
            "exp_name": exp["exp_name"],
            "params": exp["params"],
            "success": success,
        })

        # 保存中间结果
        results_path = Path(OUTPUT_ROOT) / "results.json"
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)

    # 打印总结
    print("\n" + "="*60)
    print("超参数搜索完成")
    print("="*60)
    successful = sum(1 for r in results if r["success"])
    print(f"成功: {successful}/{len(results)}")
    print(f"结果已保存到: {OUTPUT_ROOT}/results.json")

    # 分析最佳结果
    print("\n分析最佳超参数组合...")
    analyze_results(OUTPUT_ROOT)

def analyze_results(output_root):
    """分析实验结果，找到最佳超参数组合"""
    import glob

    results = []

    # 读取所有实验的结果
    for exp_dir in glob.glob(f"{output_root}/exp_*/"):
        exp_name = Path(exp_dir).name

        # 读取训练日志
        log_file = Path(exp_dir) / "train.jsonl"
        if not log_file.exists():
            continue

        # 读取最后一行（最终结果）
        with open(log_file, 'r') as f:
            lines = f.readlines()
            if not lines:
                continue

            last_line = lines[-1]
            try:
                log_data = json.loads(last_line)
                if "val_ndtw_mean" in log_data:
                    results.append({
                        "exp_name": exp_name,
                        "ndtw": log_data["val_ndtw_mean"],
                        "ate": log_data.get("val_ate_mean", 0),
                        "fde": log_data.get("val_fde_mean", 0),
                    })
            except:
                continue

    if not results:
        print("没有找到有效的实验结果")
        return

    # 按NDTW排序
    results.sort(key=lambda x: x["ndtw"], reverse=True)

    print(f"\nTop 5 实验结果:")
    print(f"{'Rank':<6} {'Experiment':<40} {'NDTW':<10} {'ATE':<10} {'FDE':<10}")
    print("-" * 80)
    for i, r in enumerate(results[:5], 1):
        print(f"{i:<6} {r['exp_name']:<40} {r['ndtw']:<10.4f} {r['ate']:<10.4f} {r['fde']:<10.4f}")

    # 保存分析结果
    analysis_path = Path(output_root) / "analysis.json"
    with open(analysis_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n分析结果已保存到: {analysis_path}")

    # 返回最佳配置
    if results:
        best = results[0]
        print(f"\n最佳配置: {best['exp_name']}")
        print(f"  NDTW: {best['ndtw']:.4f}")
        print(f"  ATE: {best['ate']:.4f}")
        print(f"  FDE: {best['fde']:.4f}")
        return best

    return None

if __name__ == "__main__":
    # 检查依赖
    try:
        import yaml
    except ImportError:
        print("错误: 需要安装 PyYAML")
        print("运行: pip install pyyaml")
        sys.exit(1)

    main()

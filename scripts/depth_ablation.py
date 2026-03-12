#!/usr/bin/env python3
"""
UAV-VLA 深度图对比实验 (Depth Image Ablation)

使用超参数搜索的最优配置，对比 RGB-only vs RGB+Depth 的效果。

Usage:
    # 自动读取 HP search 最优结果并启动对比实验
    conda run -n uav-vla bash -c "export HF_ENDPOINT=https://hf-mirror.com && python3 scripts/depth_ablation.py"

    # 手动指定超参数
    conda run -n uav-vla bash -c "export HF_ENDPOINT=https://hf-mirror.com && python3 scripts/depth_ablation.py --lr_base 5e-5 --lr_vlm 5e-6 --warmup 200 --diffusion_steps 8"
"""

import argparse
import json
import os
import subprocess
import sys
import time


BASE_CONFIG = "starVLA/config/training/uav_vla_fulldata.yaml"
OUTPUT_ROOT = "outputs/depth_ablation"


def get_best_hp_from_search():
    """从超参数搜索结果中读取最优配置。"""
    results_path = "outputs/hp_search/hp_search_results.json"
    if not os.path.exists(results_path):
        print(f"[WARN] HP search results not found: {results_path}")
        return None

    with open(results_path) as f:
        results = json.load(f)

    completed = [r for r in results if r.get("status") == "completed"]
    if not completed:
        print("[WARN] No completed HP search experiments found")
        return None

    completed.sort(key=lambda x: x.get("best_ndtw", 0), reverse=True)
    best = completed[0]
    print(f"从 HP search 中选择最优配置: {best['run_id']}")
    print(f"  NDTW(best)={best.get('best_ndtw', 0):.4f}, step={best.get('best_step')}")
    print(f"  超参数: {best['hp']}")
    return best["hp"]


def run_experiment(run_id: str, use_depth: bool, hp: dict, max_steps: int):
    """运行单个实验。"""
    env = os.environ.copy()
    env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    env["TOKENIZERS_PARALLELISM"] = "false"

    overrides = [
        f"run_id={run_id}",
        f"run_root_dir={OUTPUT_ROOT}",
        f"trainer.learning_rate.base={hp['lr_base']}",
        f"trainer.learning_rate.qwen_vl_interface={hp['lr_vlm']}",
        f"trainer.learning_rate.action_model={hp['lr_base']}",
        f"trainer.num_warmup_steps={hp['warmup']}",
        f"trainer.repeated_diffusion_steps={hp['diffusion_steps']}",
        f"trainer.max_train_steps={max_steps}",
        f"trainer.eval_interval=500",
        f"trainer.save_interval={max_steps}",
        f"trainer.gradient_accumulation_steps=1",
        f"datasets.vla_data.per_device_batch_size=1",
        f"datasets.vla_data.use_depth={str(use_depth).lower()}",
        "datasets.vla_data.max_train_samples=null",
        "datasets.vla_data.max_val_samples=500",
        "trackers=[jsonl,wandb]",
    ]

    cmd = [
        sys.executable, "-m", "starVLA.training.train_uav_vla",
        "--config_yaml", BASE_CONFIG,
    ] + overrides

    depth_str = "RGB+Depth" if use_depth else "RGB-only"
    print(f"\n{'='*60}")
    print(f"实验: {run_id} ({depth_str})")
    print(f"超参数: {hp}")
    print(f"{'='*60}")

    t_start = time.time()
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=7200, env=env)
    elapsed = time.time() - t_start

    if result.returncode != 0:
        print(f"[ERROR] 训练失败 (exit code {result.returncode})")
        stderr_lines = result.stderr.strip().split("\n")
        for line in stderr_lines[-15:]:
            print(f"  stderr: {line}")
        return {"run_id": run_id, "status": "failed", "elapsed_s": elapsed}

    # 读取结果
    summary_path = os.path.join(OUTPUT_ROOT, run_id, "training_summary.json")
    log_path = os.path.join(OUTPUT_ROOT, run_id, "training_log.jsonl")

    metrics = {"run_id": run_id, "status": "completed", "use_depth": use_depth, "elapsed_s": elapsed}

    if os.path.exists(summary_path):
        with open(summary_path) as f:
            summary = json.load(f)
        metrics["best_ndtw"] = summary.get("best_metric")
        metrics["best_step"] = summary.get("best_step")

    if os.path.exists(log_path):
        eval_points = []
        with open(log_path) as f:
            for line in f:
                d = json.loads(line)
                if "eval/ndtw_mean" in d:
                    eval_points.append({
                        "step": d["step"],
                        "ndtw": d["eval/ndtw_mean"],
                        "ate": d.get("eval/ate_mean"),
                        "fde": d.get("eval/fde_mean"),
                    })
        metrics["eval_points"] = eval_points

    print(f"  完成! 耗时 {elapsed:.0f}s, NDTW(best)={metrics.get('best_ndtw', '?')}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description="深度图对比实验")
    parser.add_argument("--lr_base", type=float, default=None)
    parser.add_argument("--lr_vlm", type=float, default=None)
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--diffusion_steps", type=int, default=None)
    parser.add_argument("--max_steps", type=int, default=5000)
    args = parser.parse_args()

    # 获取超参数: 手动指定 > HP search 最优 > 默认值
    if all(v is not None for v in [args.lr_base, args.lr_vlm, args.warmup, args.diffusion_steps]):
        hp = {
            "lr_base": args.lr_base,
            "lr_vlm": args.lr_vlm,
            "warmup": args.warmup,
            "diffusion_steps": args.diffusion_steps,
        }
        print(f"使用手动指定超参数: {hp}")
    else:
        hp = get_best_hp_from_search()
        if hp is None:
            hp = {"lr_base": 5e-5, "lr_vlm": 5e-6, "warmup": 200, "diffusion_steps": 8}
            print(f"使用默认超参数: {hp}")

    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    # 实验 1: RGB-only (基线)
    rgb_result = run_experiment("depth_ablation_rgb_only", False, hp, args.max_steps)

    # 实验 2: RGB + Depth
    rgbd_result = run_experiment("depth_ablation_rgb_depth", True, hp, args.max_steps)

    # 打印对比结果
    print(f"\n{'='*70}")
    print(f"深度图对比实验结果")
    print(f"{'='*70}")
    print(f"{'实验':<30} | {'NDTW(best)':>10} | {'Best Step':>9} | {'耗时':>6}")
    print("-" * 70)
    for r in [rgb_result, rgbd_result]:
        depth_str = "RGB+Depth" if r.get("use_depth") else "RGB-only"
        print(f"{depth_str:<30} | {r.get('best_ndtw', 0):>10.4f} | {r.get('best_step', 0):>9} | {r.get('elapsed_s', 0):>5.0f}s")

    # 对比
    if rgb_result.get("best_ndtw") and rgbd_result.get("best_ndtw"):
        diff = rgbd_result["best_ndtw"] - rgb_result["best_ndtw"]
        print(f"\n深度图增益: NDTW {diff:+.4f} ({'提升' if diff > 0 else '下降'})")
    print(f"{'='*70}")

    # 保存结果
    results_path = os.path.join(OUTPUT_ROOT, "depth_ablation_results.json")
    with open(results_path, "w") as f:
        json.dump([rgb_result, rgbd_result], f, indent=2, default=str)
    print(f"结果已保存到: {results_path}")


if __name__ == "__main__":
    main()

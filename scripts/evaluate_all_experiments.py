#!/usr/bin/env python3
"""
评估所有已完成的loss search实验
Evaluate all completed loss search experiments
"""

import json
import os
import sys
from pathlib import Path
import torch
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from starVLA.model.framework import build_framework
from starVLA.dataloader.uav import get_uav_dataset, build_uav_dataloader
from starVLA.metrics import compute_trajectory_metrics
from omegaconf import OmegaConf


def load_checkpoint(checkpoint_dir):
    """加载模型检查点"""
    checkpoint_path = checkpoint_dir / "model.pt"
    if not checkpoint_path.exists():
        # 尝试final_model
        checkpoint_path = checkpoint_dir.parent / "final_model" / "model.pt"

    if not checkpoint_path.exists():
        return None

    return torch.load(checkpoint_path, map_location="cpu")


def evaluate_experiment(exp_dir, config_path, data_dir):
    """评估单个实验"""
    print(f"\n评估实验: {exp_dir.name}")

    # 加载配置
    cfg = OmegaConf.load(config_path)

    # 加载模型
    checkpoint_dir = exp_dir / "checkpoints" / "step_3000"
    if not checkpoint_dir.exists():
        checkpoint_dir = exp_dir / "final_model"

    if not checkpoint_dir.exists():
        print(f"  ✗ 未找到检查点")
        return None

    # 构建模型
    model = build_framework(cfg.model)

    # 加载权重
    checkpoint = load_checkpoint(checkpoint_dir)
    if checkpoint is None:
        print(f"  ✗ 无法加载检查点")
        return None

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # 准备验证数据
    val_dataset = get_uav_dataset(
        data_dir=data_dir,
        split="train",  # 使用训练集的一部分作为验证
        horizon=cfg.datasets.vla_data.horizon,
        max_samples=100,  # 只评估100个样本
    )

    val_loader = build_uav_dataloader(
        val_dataset,
        batch_size=1,
        num_workers=0,
        shuffle=False,
    )

    # 评估
    all_metrics = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    with torch.no_grad():
        for batch in tqdm(val_loader, desc="  评估中"):
            # 前向传播
            images = [img.to(device) for img in batch["image"]]
            lang = batch["lang"]
            state = batch["state"].to(device) if "state" in batch else None
            gt_action = batch["action"].to(device)

            # 预测
            outputs = model(images, lang, state=state)
            pred_action = outputs["pred_actions"]

            # 计算指标
            metrics = compute_trajectory_metrics(
                pred_action.cpu().numpy(),
                gt_action.cpu().numpy()
            )
            all_metrics.append(metrics)

    # 平均指标
    avg_metrics = {
        "ndtw": sum(m["ndtw"] for m in all_metrics) / len(all_metrics),
        "ate": sum(m["ate"] for m in all_metrics) / len(all_metrics),
        "fde": sum(m["fde"] for m in all_metrics) / len(all_metrics),
    }

    print(f"  ✓ NDTW={avg_metrics['ndtw']:.4f}, ATE={avg_metrics['ate']:.4f}, FDE={avg_metrics['fde']:.4f}")

    return avg_metrics


def main():
    # 配置
    loss_search_dir = Path("outputs/loss_search")
    config_path = Path("starVLA/config/training/uav_vla_fulldata.yaml")
    data_dir = "/media/user/APP/parquet_files"

    # 收集所有实验
    exp_dirs = sorted([d for d in loss_search_dir.iterdir() if d.is_dir() and d.name.startswith("loss_")])

    print(f"找到 {len(exp_dirs)} 个实验")

    # 评估所有实验
    results = []
    for exp_dir in exp_dirs:
        metrics = evaluate_experiment(exp_dir, config_path, data_dir)
        if metrics:
            results.append({
                "run_id": exp_dir.name,
                "ndtw": metrics["ndtw"],
                "ate": metrics["ate"],
                "fde": metrics["fde"],
                "status": "completed"
            })
        else:
            results.append({
                "run_id": exp_dir.name,
                "ndtw": 0.0,
                "ate": 0.0,
                "fde": 0.0,
                "status": "failed"
            })

    # 保存结果
    results.sort(key=lambda x: x["ndtw"], reverse=True)

    output_file = loss_search_dir / "evaluation_results.json"
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n✓ 评估完成，结果保存到: {output_file}")
    print(f"\nTop 5 配置:")
    for i, r in enumerate(results[:5], 1):
        print(f"{i}. {r['run_id']:40s} NDTW={r['ndtw']:.4f}")


if __name__ == "__main__":
    main()

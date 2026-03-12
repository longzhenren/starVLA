#!/usr/bin/env python3
# Copyright 2026 UAV-VLA Amur@BUAA-ColaLAB
# End-to-End Trajectory Inference Test

"""
End-to-End Trajectory Inference Test
=====================================

完整的端到端测试：给定指令和图像，让模型推理轨迹并评估结果。

测试流程：
1. 加载模型checkpoint
2. 从验证数据集中选择测试样本
3. 给定指令和图像，运行模型推理
4. 评估预测轨迹质量（nDTW, ATE, FDE）
5. 生成详细的测试报告

Usage:
    conda activate uav-vla
    python3 scripts/test_end_to_end_trajectory.py \
        --checkpoint outputs/baseline_v3/checkpoint-4000 \
        --num_samples 5
"""

import argparse
import sys
import os
import logging
import json
import time
from pathlib import Path
from datetime import datetime

# Add project root to Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import numpy as np
import torch
from tqdm import tqdm

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_model_and_config(checkpoint_path: str):
    """加载模型和配置"""
    logger.info(f"Loading checkpoint: {checkpoint_path}")

    from starVLA.evaluation import ModelInference

    model_inf = ModelInference(
        checkpoint_path=checkpoint_path,
        device="cuda:0" if torch.cuda.is_available() else "cpu"
    )

    logger.info(f"Model loaded successfully")
    logger.info(f"  Device: {model_inf.device}")

    # 安全访问 state_manager 配置（兼容旧版本config）
    try:
        input_mode = model_inf.config.datasets.vla_data.state_manager.input_mode
        output_mode = model_inf.config.datasets.vla_data.state_manager.output_mode
        logger.info(f"  Input mode: {input_mode}")
        logger.info(f"  Output mode: {output_mode}")
    except (AttributeError, KeyError):
        logger.info(f"  State manager config not found (using defaults: PVA)")

    return model_inf


def load_validation_dataset(config, num_samples: int = 5):
    """加载验证数据集"""
    logger.info(f"Loading validation dataset (num_samples={num_samples})...")

    from starVLA.dataloader.hf_uav_dataset import get_hf_uav_dataset

    # 获取 horizon 和 state mode 配置
    horizon = config.framework.action_model.action_horizon

    # 安全访问 state_manager 配置（兼容旧版本config）
    try:
        input_mode = config.datasets.vla_data.state_manager.input_mode
    except (AttributeError, KeyError):
        input_mode = "PVA"  # 默认使用 PVA 模式
        logger.info(f"State manager config not found, using default input_mode: {input_mode}")

    # 使用与训练相同的配置
    dataset = get_hf_uav_dataset(
        data_dir="/media/user/APP/parquet_files/",
        split="train",  # 使用train split，但限制样本数
        horizon=horizon,
        max_samples=num_samples,
        cache_samples=True,  # 缓存样本以确保确定性评估
        use_delta_pos=input_mode in ["PW", "PWVA"],
        use_delta_att=input_mode in ["PW", "PWVA"],
        include_att=input_mode in ["PW", "PWVA"],
    )

    logger.info(f"Dataset loaded successfully")

    return dataset


def run_inference_on_sample(model_inf, sample):
    """在单个样本上运行推理"""
    # 提取数据
    image = sample["image"]  # PIL Image
    instruction = sample["lang"]  # str
    state = sample.get("state", None)  # [1, state_dim] or None
    gt_action = sample["action"]  # [horizon, action_dim]

    # 运行推理
    start_time = time.time()
    pred_action = model_inf.predict(
        image=image,
        instruction=instruction,
        state=state,
        return_numpy=True
    )
    inference_time = time.time() - start_time

    # Ensure pred_action is numpy array (handle CUDA tensors)
    if torch.is_tensor(pred_action):
        pred_action = pred_action.cpu().numpy()

    # Ensure gt_action is numpy array (handle CUDA tensors)
    if torch.is_tensor(gt_action):
        gt_action = gt_action.cpu().numpy()

    return {
        "pred_action": pred_action,
        "gt_action": gt_action,
        "instruction": instruction,
        "inference_time": inference_time,
    }


def evaluate_trajectory(pred_traj, gt_traj):
    """评估轨迹质量"""
    from starVLA.evaluation import EvaluationMetrics

    metrics = EvaluationMetrics()

    # 计算指标
    ndtw = metrics.compute_ndtw(pred_traj, gt_traj)
    ate = metrics.compute_ate(pred_traj, gt_traj)
    fde = metrics.compute_fde(pred_traj, gt_traj)

    return {
        "ndtw": float(ndtw),
        "ate": float(ate),
        "fde": float(fde),
    }


def generate_report(results, output_dir: str):
    """生成测试报告"""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_file = output_path / f"e2e_test_report_{timestamp}.json"

    # 计算统计信息
    ndtw_values = [r["metrics"]["ndtw"] for r in results]
    ate_values = [r["metrics"]["ate"] for r in results]
    fde_values = [r["metrics"]["fde"] for r in results]
    inference_times = [r["inference_time"] for r in results]

    report = {
        "timestamp": timestamp,
        "num_samples": len(results),
        "summary": {
            "ndtw": {
                "mean": float(np.mean(ndtw_values)),
                "std": float(np.std(ndtw_values)),
                "min": float(np.min(ndtw_values)),
                "max": float(np.max(ndtw_values)),
            },
            "ate": {
                "mean": float(np.mean(ate_values)),
                "std": float(np.std(ate_values)),
                "min": float(np.min(ate_values)),
                "max": float(np.max(ate_values)),
            },
            "fde": {
                "mean": float(np.mean(fde_values)),
                "std": float(np.std(fde_values)),
                "min": float(np.min(fde_values)),
                "max": float(np.max(fde_values)),
            },
            "inference_time": {
                "mean": float(np.mean(inference_times)),
                "std": float(np.std(inference_times)),
                "min": float(np.min(inference_times)),
                "max": float(np.max(inference_times)),
            },
        },
        "samples": results,
    }

    # 保存报告
    with open(report_file, 'w') as f:
        json.dump(report, f, indent=2)

    logger.info(f"Report saved to: {report_file}")

    return report, report_file


def print_report_summary(report):
    """打印报告摘要"""
    logger.info("")
    logger.info("=" * 80)
    logger.info("End-to-End Trajectory Inference Test Report")
    logger.info("=" * 80)
    logger.info(f"Timestamp: {report['timestamp']}")
    logger.info(f"Number of samples: {report['num_samples']}")
    logger.info("")
    logger.info("Metrics Summary:")
    logger.info("-" * 80)

    summary = report['summary']

    logger.info(f"nDTW (Normalized Dynamic Time Warping):")
    logger.info(f"  Mean: {summary['ndtw']['mean']:.4f} ± {summary['ndtw']['std']:.4f}")
    logger.info(f"  Range: [{summary['ndtw']['min']:.4f}, {summary['ndtw']['max']:.4f}]")
    logger.info("")

    logger.info(f"ATE (Absolute Trajectory Error, meters):")
    logger.info(f"  Mean: {summary['ate']['mean']:.4f} ± {summary['ate']['std']:.4f}")
    logger.info(f"  Range: [{summary['ate']['min']:.4f}, {summary['ate']['max']:.4f}]")
    logger.info("")

    logger.info(f"FDE (Final Displacement Error, meters):")
    logger.info(f"  Mean: {summary['fde']['mean']:.4f} ± {summary['fde']['std']:.4f}")
    logger.info(f"  Range: [{summary['fde']['min']:.4f}, {summary['fde']['max']:.4f}]")
    logger.info("")

    logger.info(f"Inference Time (seconds):")
    logger.info(f"  Mean: {summary['inference_time']['mean']:.4f} ± {summary['inference_time']['std']:.4f}")
    logger.info(f"  Range: [{summary['inference_time']['min']:.4f}, {summary['inference_time']['max']:.4f}]")
    logger.info("")

    logger.info("Sample Details:")
    logger.info("-" * 80)
    for i, sample in enumerate(report['samples']):
        logger.info(f"Sample {i+1}:")
        logger.info(f"  Instruction: {sample['instruction'][:60]}...")
        logger.info(f"  nDTW: {sample['metrics']['ndtw']:.4f}")
        logger.info(f"  ATE: {sample['metrics']['ate']:.4f} m")
        logger.info(f"  FDE: {sample['metrics']['fde']:.4f} m")
        logger.info(f"  Inference time: {sample['inference_time']:.4f} s")
        logger.info("")

    logger.info("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="End-to-End Trajectory Inference Test")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint"
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=5,
        help="Number of samples to test (default: 5)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/e2e_tests",
        help="Output directory for test reports"
    )

    args = parser.parse_args()

    logger.info("=" * 80)
    logger.info("Starting End-to-End Trajectory Inference Test")
    logger.info("=" * 80)
    logger.info(f"Checkpoint: {args.checkpoint}")
    logger.info(f"Number of samples: {args.num_samples}")
    logger.info(f"Output directory: {args.output_dir}")
    logger.info("")

    try:
        # Step 1: Load model
        logger.info("Step 1: Loading model...")
        model_inf = load_model_and_config(args.checkpoint)
        logger.info("✓ Model loaded")
        logger.info("")

        # Step 2: Load validation dataset
        logger.info("Step 2: Loading validation dataset...")
        dataset = load_validation_dataset(model_inf.config, args.num_samples)
        logger.info("✓ Dataset loaded")
        logger.info("")

        # Step 3: Run inference on all samples
        logger.info("Step 3: Running inference on samples...")
        results = []

        for i, sample in enumerate(tqdm(dataset, desc="Processing samples", total=args.num_samples)):
            logger.info(f"Processing sample {i+1}/{args.num_samples}...")
            logger.info(f"  Instruction: {sample['lang'][:60]}...")

            # Run inference
            result = run_inference_on_sample(model_inf, sample)

            # Extract trajectories (position only)
            pred_traj = result["pred_action"][:, :3]  # [horizon, 3]
            gt_traj = result["gt_action"][:, :3]  # [horizon, 3]

            # Evaluate
            metrics = evaluate_trajectory(pred_traj, gt_traj)

            logger.info(f"  nDTW: {metrics['ndtw']:.4f}")
            logger.info(f"  ATE: {metrics['ate']:.4f} m")
            logger.info(f"  FDE: {metrics['fde']:.4f} m")
            logger.info(f"  Inference time: {result['inference_time']:.4f} s")
            logger.info("")

            results.append({
                "sample_id": i,
                "instruction": result["instruction"],
                "metrics": metrics,
                "inference_time": result["inference_time"],
                "pred_shape": list(result["pred_action"].shape),
                "gt_shape": list(result["gt_action"].shape),
            })

        logger.info("✓ Inference completed")
        logger.info("")

        # Step 4: Generate report
        logger.info("Step 4: Generating report...")
        report, report_file = generate_report(results, args.output_dir)
        logger.info("✓ Report generated")
        logger.info("")

        # Step 5: Print summary
        print_report_summary(report)

        logger.info(f"✓ Test completed successfully!")
        logger.info(f"Report saved to: {report_file}")

        return 0

    except Exception as e:
        logger.error(f"Test failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())

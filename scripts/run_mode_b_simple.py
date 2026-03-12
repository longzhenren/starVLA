#!/usr/bin/env python3
"""
简化的Mode B闭环评估
Simplified Mode B Closed-Loop Evaluation

不依赖HTTP网关，使用本地数据进行闭环评估测试
"""

import sys
import os
import json
import time
import numpy as np
from pathlib import Path
from typing import Dict, List
import torch
from PIL import Image

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from starVLA.evaluation import ModelInference, EvaluationMetrics
from starVLA.dataloader.hf_uav_dataset import get_hf_uav_dataset


def simulate_closed_loop_control(model_inf, initial_state, target_position,
                                 instruction, max_steps=20):
    """
    模拟闭环控制

    Args:
        model_inf: 模型推理器
        initial_state: 初始状态 [9] (pos, vel, acc)
        target_position: 目标位置 [3]
        instruction: 指令文本
        max_steps: 最大步数

    Returns:
        result: {
            "success": bool,
            "steps": int,
            "final_distance": float,
            "trajectory": List[np.ndarray]
        }
    """
    # 初始化
    current_state = initial_state.copy()
    trajectory = [current_state[:3].copy()]  # 记录位置轨迹

    # 创建虚拟图像（实际应该从相机获取）
    dummy_image = Image.new('RGB', (600, 600), color=(128, 128, 128))

    success = False

    for step in range(max_steps):
        # 模型推理：预测下一步动作
        pred_action = model_inf.predict(
            image=dummy_image,
            instruction=instruction,
            state=current_state.reshape(1, -1),
            return_numpy=True
        )

        # 提取第一步动作 (假设输出是 [horizon, 9])
        if len(pred_action.shape) == 2:
            next_action = pred_action[0]  # [9]
        else:
            next_action = pred_action  # [9]

        # 更新状态（简化的动力学模型）
        dt = 0.2  # 控制周期

        # 提取预测的位置、速度、加速度
        pred_pos = next_action[:3]
        pred_vel = next_action[3:6] if len(next_action) >= 6 else np.zeros(3)
        pred_acc = next_action[6:9] if len(next_action) >= 9 else np.zeros(3)

        # 简化动力学：直接使用预测的位置（实际应该通过PX4执行）
        current_state[:3] = pred_pos
        current_state[3:6] = pred_vel
        current_state[6:9] = pred_acc

        # 记录轨迹
        trajectory.append(current_state[:3].copy())

        # 检查是否到达目标
        distance = np.linalg.norm(current_state[:3] - target_position)

        if distance < 0.5:  # 50cm阈值
            success = True
            break

    final_distance = np.linalg.norm(current_state[:3] - target_position)

    return {
        "success": success,
        "steps": step + 1,
        "final_distance": float(final_distance),
        "trajectory": trajectory
    }


def evaluate_model_closed_loop(checkpoint_path: str, num_tasks: int = 5):
    """
    评估模型的闭环控制性能

    Args:
        checkpoint_path: 模型checkpoint路径
        num_tasks: 测试任务数量
    """
    print(f"\n{'='*80}")
    print(f"Mode B闭环评估 - {checkpoint_path}")
    print(f"{'='*80}\n")

    # 加载模型
    print("Step 1: 加载模型...")
    model_inf = ModelInference(
        checkpoint_path=checkpoint_path,
        device="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    print("✓ 模型加载完成\n")

    # 加载测试数据集
    print("Step 2: 加载测试数据...")
    dataset = get_hf_uav_dataset(
        data_dir="/media/user/APP/parquet_files/",
        split="train",
        horizon=5,
        max_samples=num_tasks,
        cache_samples=True,
    )
    print(f"✓ 加载 {len(dataset)} 个测试样本\n")

    # 执行闭环评估
    print("Step 3: 执行闭环控制测试...")
    results = []

    for i, sample in enumerate(dataset):
        print(f"\n任务 {i+1}/{num_tasks}:")
        print(f"  指令: {sample['lang'][:60]}...")

        # 提取初始状态和目标
        initial_state = sample["state"][0] if len(sample["state"].shape) == 2 else sample["state"]
        gt_trajectory = sample["action"]  # [horizon, 9]
        target_position = gt_trajectory[-1, :3]  # 最后一步的位置作为目标

        # 执行闭环控制
        result = simulate_closed_loop_control(
            model_inf=model_inf,
            initial_state=initial_state,
            target_position=target_position,
            instruction=sample['lang'],
            max_steps=20
        )

        results.append(result)

        # 打印结果
        if result["success"]:
            print(f"  ✓ 成功 - {result['steps']} 步")
        else:
            print(f"  ✗ 失败 - 最终距离: {result['final_distance']:.3f}m")

    # 统计结果
    print(f"\n{'='*80}")
    print("评估结果汇总")
    print(f"{'='*80}")

    successful = [r for r in results if r["success"]]
    success_rate = len(successful) / len(results) if results else 0.0

    avg_steps = np.mean([r["steps"] for r in successful]) if successful else 0.0
    avg_final_distance = np.mean([r["final_distance"] for r in results])

    print(f"成功率: {success_rate:.2%} ({len(successful)}/{len(results)})")
    print(f"平均步数: {avg_steps:.1f}")
    print(f"平均最终距离: {avg_final_distance:.3f}m")
    print(f"{'='*80}\n")

    return {
        "checkpoint": checkpoint_path,
        "success_rate": success_rate,
        "avg_steps": avg_steps,
        "avg_final_distance": avg_final_distance,
        "total_tasks": len(results),
        "successful_tasks": len(successful),
        "results": results
    }


def main():
    """主函数：评估所有4个模型"""

    # 4个目标模型
    models = [
        {
            "name": "phase5_pva_oft_4k",
            "path": "outputs/phase5_pva_oft_4k/phase5_pva_oft_4k/checkpoints/best_model"
        },
        {
            "name": "phase3_compare_6k",
            "path": "outputs/phase3_compare_6k/phase3_compare_6k/checkpoints/best_model"
        },
        {
            "name": "uav_vla_baseline_v3",
            "path": "outputs/uav_vla_hf/uav_vla_baseline_v3/checkpoints/best_model"
        },
        {
            "name": "phase5_pva_gr00t_10k",
            "path": "outputs/phase5_pva_gr00t_10k/phase5_pva_gr00t_10k/checkpoints/best_model"
        }
    ]

    all_results = []

    for model in models:
        try:
            result = evaluate_model_closed_loop(
                checkpoint_path=model["path"],
                num_tasks=5
            )
            result["model_name"] = model["name"]
            all_results.append(result)
        except Exception as e:
            print(f"\n❌ 模型 {model['name']} 评估失败: {e}\n")
            import traceback
            traceback.print_exc()

    # 保存结果
    output_dir = Path("outputs/mode_b_evaluation")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "closed_loop_results.json"
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n✓ 结果已保存到: {output_file}")

    # 打印对比表格
    print(f"\n{'='*80}")
    print("4模型闭环控制性能对比")
    print(f"{'='*80}")
    print(f"{'模型':<30} {'成功率':<12} {'平均步数':<12} {'最终距离(m)':<15}")
    print(f"{'-'*80}")

    for result in sorted(all_results, key=lambda x: x["success_rate"], reverse=True):
        print(f"{result['model_name']:<30} "
              f"{result['success_rate']:>10.1%}  "
              f"{result['avg_steps']:>10.1f}  "
              f"{result['avg_final_distance']:>13.3f}")

    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()

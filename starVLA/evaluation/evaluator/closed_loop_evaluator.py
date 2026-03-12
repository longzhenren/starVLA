"""
闭环评估器 - Closed-Loop Evaluator
Closed-Loop Evaluator for UAV-VLA

在仿真环境中执行闭环评估并统计成功率
"""

import sys
import os
import time
import json
import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import torch
from PIL import Image

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from starVLA.model.framework import build_framework
from omegaconf import OmegaConf


class ClosedLoopEvaluator:
    """
    闭环评估器

    功能：
    1. 加载训练好的VLA模型
    2. 在仿真环境中执行闭环控制
    3. 统计成功率和性能指标
    """

    def __init__(self, model_config: Dict, checkpoint_path: str,
                 env_interface_class, env_config: Dict):
        """
        初始化评估器

        Args:
            model_config: 模型配置
            checkpoint_path: 模型检查点路径
            env_interface_class: 环境接口类（CameraDirectInterface或PymavlinkControlInterface）
            env_config: 环境配置
        """
        self.model_config = model_config
        self.checkpoint_path = checkpoint_path
        self.env_interface_class = env_interface_class
        self.env_config = env_config

        # 加载模型
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 评估结果
        self.results = []

    def load_model(self) -> bool:
        """加载模型"""
        try:
            # 构建模型
            cfg = OmegaConf.create(self.model_config)
            self.model = build_framework(cfg.model)

            # 加载检查点
            checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.model.eval()
            self.model = self.model.to(self.device)

            print(f"[ClosedLoopEvaluator] Model loaded from {self.checkpoint_path}")
            return True

        except Exception as e:
            print(f"[ClosedLoopEvaluator] Failed to load model: {e}")
            return False

    def evaluate_task(self, task_config: Dict, max_steps: int = 50) -> Dict:
        """
        评估单个任务

        Args:
            task_config: 任务配置 {
                "initial_position": [x, y, z],
                "target_position": [x, y, z],
                "instruction": str
            }
            max_steps: 最大步数

        Returns:
            评估结果 {
                "success": bool,
                "steps": int,
                "final_distance": float,
                "trajectory": List[np.ndarray]
            }
        """
        # 创建环境
        env = self.env_interface_class(env_id=0, config=self.env_config)

        if not env.initialize():
            return {"success": False, "error": "Environment initialization failed"}

        try:
            # 重置环境
            observation = env.reset(task_config)

            # 执行闭环控制
            trajectory = []
            success = False

            for step in range(max_steps):
                # 模型推理
                action = self._predict_action(observation)

                # 执行动作
                observation, reward, done, info = env.step(action)

                # 记录轨迹
                trajectory.append(observation["position"].copy())

                # 检查是否完成
                if done:
                    success = True
                    break

            # 计算最终距离
            final_distance = info.get("distance_to_target", float('inf'))

            result = {
                "success": success,
                "steps": step + 1,
                "final_distance": final_distance,
                "trajectory": trajectory
            }

            return result

        except Exception as e:
            print(f"[ClosedLoopEvaluator] Task evaluation failed: {e}")
            return {"success": False, "error": str(e)}

        finally:
            env.close()

    def _predict_action(self, observation: Dict) -> np.ndarray:
        """
        模型推理

        Args:
            observation: 观测 {
                "image": PIL.Image,
                "state": np.ndarray,
                "instruction": str
            }

        Returns:
            action: np.ndarray
        """
        with torch.no_grad():
            # 准备输入
            images = [observation["image"]]
            instruction = observation.get("instruction", "")
            state = torch.from_numpy(observation["state"]).float().unsqueeze(0).to(self.device)

            # 模型前向传播
            outputs = self.model(images, [instruction], state=state)

            # 提取动作
            if "pred_actions" in outputs:
                # 直接回归模式 (OFT)
                pred_actions = outputs["pred_actions"]  # [B, H, D]
                action = pred_actions[0, 0].cpu().numpy()  # 取第一步动作
            elif "action_logits" in outputs:
                # Flow matching模式 (GR00T) - 使用模型的采样方法
                # 模型在inference模式下应该已经完成采样
                action_logits = outputs["action_logits"]  # [B, H, D]
                action = action_logits[0, 0].cpu().numpy()  # 取第一步动作
            else:
                # 兼容性处理：如果模型直接返回action
                if hasattr(self.model, 'action_model') and hasattr(self.model.action_model, 'sample'):
                    # 调用action_model的sample方法
                    action = self.model.action_model.sample(outputs, num_samples=1)[0, 0].cpu().numpy()
                else:
                    raise ValueError("Model output format not recognized. Expected 'pred_actions' or 'action_logits'")

            return action

    def evaluate_dataset(self, task_configs: List[Dict],
                        save_path: Optional[str] = None) -> Dict:
        """
        评估任务集

        Args:
            task_configs: 任务配置列表
            save_path: 结果保存路径

        Returns:
            汇总结果 {
                "success_rate": float,
                "avg_steps": float,
                "avg_final_distance": float,
                "results": List[Dict]
            }
        """
        results = []

        for i, task_config in enumerate(task_configs):
            print(f"[ClosedLoopEvaluator] Evaluating task {i+1}/{len(task_configs)}")

            result = self.evaluate_task(task_config)
            results.append(result)

            # 打印进度
            if result.get("success"):
                print(f"  ✓ Success in {result['steps']} steps")
            else:
                print(f"  ✗ Failed (distance: {result.get('final_distance', 'N/A')})")

        # 统计结果
        successful = [r for r in results if r.get("success")]
        success_rate = len(successful) / len(results) if results else 0.0

        avg_steps = np.mean([r["steps"] for r in successful]) if successful else 0.0
        avg_final_distance = np.mean([r["final_distance"] for r in results])

        summary = {
            "success_rate": success_rate,
            "avg_steps": avg_steps,
            "avg_final_distance": avg_final_distance,
            "total_tasks": len(results),
            "successful_tasks": len(successful),
            "results": results
        }

        # 保存结果
        if save_path:
            with open(save_path, 'w') as f:
                json.dump(summary, f, indent=2)
            print(f"[ClosedLoopEvaluator] Results saved to {save_path}")

        return summary


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description="UAV-VLA Closed-Loop Evaluator")
    parser.add_argument("--config", type=str, required=True, help="Model config YAML")
    parser.add_argument("--checkpoint", type=str, required=True, help="Model checkpoint path")
    parser.add_argument("--mode", type=str, choices=["camera", "pymavlink"], default="camera",
                       help="Environment mode")
    parser.add_argument("--tasks", type=str, required=True, help="Task config JSON file")
    parser.add_argument("--output", type=str, default="evaluation_results.json",
                       help="Output results path")
    args = parser.parse_args()

    # 加载配置
    model_config = OmegaConf.load(args.config)

    # 选择环境接口
    if args.mode == "camera":
        from starVLA.evaluation.interfaces.camera_direct import CameraDirectInterface
        env_interface_class = CameraDirectInterface
        env_config = {
            "usd_path": "/path/to/scene.usd",
            "headless": True,
            "resolution": [600, 600]
        }
    else:
        from starVLA.evaluation.interfaces.pymavlink_control import PymavlinkControlInterface
        env_interface_class = PymavlinkControlInterface
        env_config = {
            "http_base": "http://127.0.0.1:8081",
            "control_dt": 0.05
        }

    # 加载任务配置
    with open(args.tasks) as f:
        task_configs = json.load(f)

    # 创建评估器
    evaluator = ClosedLoopEvaluator(
        model_config=model_config,
        checkpoint_path=args.checkpoint,
        env_interface_class=env_interface_class,
        env_config=env_config
    )

    # 加载模型
    if not evaluator.load_model():
        print("Failed to load model")
        return

    # 执行评估
    summary = evaluator.evaluate_dataset(task_configs, save_path=args.output)

    # 打印结果
    print("\n" + "="*60)
    print("Evaluation Summary")
    print("="*60)
    print(f"Success Rate: {summary['success_rate']:.2%}")
    print(f"Avg Steps: {summary['avg_steps']:.1f}")
    print(f"Avg Final Distance: {summary['avg_final_distance']:.3f}m")
    print(f"Total Tasks: {summary['total_tasks']}")
    print(f"Successful: {summary['successful_tasks']}")
    print("="*60)


if __name__ == "__main__":
    main()

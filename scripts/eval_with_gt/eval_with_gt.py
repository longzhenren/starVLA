#!/usr/bin/env python3
"""
Mode B Evaluation with Ground Truth and Asset Support
集成ground truth数据加载和asset管理的Mode B评估系统
"""

import sys
import os
from pathlib import Path

# Add project root and eval_with_gt to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(Path(__file__).parent))

import argparse
import json
import numpy as np
from typing import Dict, List, Optional

# Import ground truth loader and asset manager
from gt_loader import GroundTruthLoader
from asset_manager import AssetManager

# Import Mode B lockstep evaluator components
sys.path.insert(0, str(project_root / "scripts"))
from mode_b_lockstep_eval_complete import (
    LockstepEvaluator,
    ts_log,
    convert_numpy_to_python
)


class GTEvaluator:
    """Ground Truth评估器 - 集成GT数据和Asset管理"""

    def __init__(self, checkpoint_path: Optional[str] = None,
                 server_url: Optional[str] = None,
                 gt_dir: Optional[str] = None,
                 asset_root: Optional[str] = None,
                 image_base: str = "http://127.0.0.1:8081",
                 uav_id: int = 0,
                 enable_lockstep: bool = True):
        """
        初始化GT评估器

        Args:
            checkpoint_path: 模型checkpoint路径（direct inference）
            server_url: HTTP推理服务器URL（deployment mode）
            gt_dir: Ground truth数据目录（默认使用本地eval_json_data）
            asset_root: Asset资源根目录
            image_base: PegasusSimulator HTTP基础URL
            uav_id: UAV ID
            enable_lockstep: 是否启用lockstep模式
        """
        # 初始化组件
        self.gt_loader = GroundTruthLoader(gt_dir)
        self.asset_manager = AssetManager(asset_root, image_base)
        self.lockstep_evaluator = LockstepEvaluator(
            checkpoint_path=checkpoint_path,
            server_url=server_url,
            image_base=image_base,
            uav_id=uav_id,
            enable_lockstep=enable_lockstep
        )

        ts_log("[GTEval]", "Initialized GT Evaluator")

    def initialize(self) -> bool:
        """初始化评估器"""
        return self.lockstep_evaluator.initialize()

    def evaluate_task_with_gt(self, task_name: str, max_steps: int = 50) -> Dict:
        """
        评估单个任务（带ground truth和asset支持）

        Args:
            task_name: 任务名称（验证集JSON文件名，不含.json后缀）
            max_steps: 最大控制步数

        Returns:
            评估结果字典
        """
        ts_log("[GTEval]", f"Evaluating task: {task_name}")

        # 加载ground truth任务配置
        eval_config = self.gt_loader.get_task_for_evaluation(task_name)
        if not eval_config:
            ts_log("[GTEval]", f"Failed to load task: {task_name}", "ERROR")
            return {"success": False, "error": "Task not found"}

        # 构建任务配置
        task = {
            "initial_position": eval_config["initial_position"],
            "target_position": eval_config["target_position"],
            "instruction": eval_config["instruction"]
        }

        ts_log("[GTEval]", f"Instruction: {task['instruction']}")
        ts_log("[GTEval]", f"Use Object: {eval_config['use_obj']}")

        # 如果需要物体，加载asset
        asset_loaded = False
        if eval_config["use_obj"] == 1 and eval_config["asset_position"]:
            ts_log("[GTEval]", "Loading asset for task...")
            asset_loaded = self.asset_manager.load_asset_for_task(
                instruction=eval_config["instruction"],
                position=eval_config["asset_position"]
            )
            if asset_loaded:
                ts_log("[GTEval]", "Asset loaded successfully")
            else:
                ts_log("[GTEval]", "Asset loading failed", "WARN")

        try:
            # 执行lockstep评估
            result = self.lockstep_evaluator.evaluate_task(
                task=task,
                max_steps=max_steps,
                ground_truth_path=None  # GT轨迹已在内存中，不需要文件路径
            )

            # 计算nDTW（使用内存中的GT轨迹）
            if result.get("trajectory") and eval_config["ground_truth_trajectory"]:
                ndtw_score = self._calculate_ndtw(
                    predicted_trajectory=result["trajectory"],
                    gt_trajectory=eval_config["ground_truth_trajectory"]
                )
                result["ndtw_score"] = ndtw_score
                ts_log("[GTEval]", f"nDTW Score: {ndtw_score:.4f}")

            # 添加任务信息
            result["task_name"] = task_name
            result["use_obj"] = eval_config["use_obj"]
            result["asset_loaded"] = asset_loaded

            return result

        finally:
            # 清理asset
            if asset_loaded:
                ts_log("[GTEval]", "Cleaning up assets...")
                self.asset_manager.clear_all_assets()

    def _calculate_ndtw(self, predicted_trajectory: List,
                       gt_trajectory: List[List[float]]) -> Optional[float]:
        """
        计算nDTW分数

        Args:
            predicted_trajectory: 预测轨迹 [[x, y, z], ...]
            gt_trajectory: Ground truth轨迹 [[x, y, z, roll, pitch, yaw], ...]

        Returns:
            nDTW分数（0-1，越高越好）
        """
        try:
            from scipy.spatial.distance import cdist

            # 转换预测轨迹为6D向量
            pred_vecs = []
            for pos in predicted_trajectory:
                pos_array = np.array(pos) if not isinstance(pos, np.ndarray) else pos
                # [x, y, z, cos(roll), cos(yaw), cos(pitch)]
                # 假设零旋转
                vec = np.concatenate([pos_array, np.ones(3)])
                pred_vecs.append(vec)

            # 转换GT轨迹为6D向量（每5步采样一次）
            gt_vecs = []
            for idx, pose in enumerate(gt_trajectory):
                if idx % 5 == 0:
                    pos = np.array(pose[:3])
                    if len(pose) >= 6:
                        rot = np.array([pose[5], pose[4], pose[3]])  # [roll, yaw, pitch]
                    else:
                        rot = np.zeros(3)
                    rot_cos = np.cos(np.deg2rad(rot))
                    vec = np.concatenate([pos, rot_cos])
                    gt_vecs.append(vec)

            if len(pred_vecs) == 0 or len(gt_vecs) == 0:
                return None

            # 计算DTW距离
            dist_matrix = cdist(gt_vecs, pred_vecs, metric='euclidean')
            n, m = dist_matrix.shape
            dtw = np.full((n+1, m+1), np.inf)
            dtw[0, 0] = 0
            for i in range(1, n+1):
                for j in range(1, m+1):
                    cost = dist_matrix[i-1, j-1]
                    dtw[i, j] = cost + min(dtw[i-1, j], dtw[i, j-1], dtw[i-1, j-1])
            dtw_dist = dtw[n, m]

            # 计算GT路径长度
            gt_len = 0
            for i in range(1, len(gt_vecs)):
                gt_len += np.linalg.norm(gt_vecs[i] - gt_vecs[i-1])

            # 计算nDTW
            if gt_len == 0:
                return None
            ndtw_score = np.exp(-dtw_dist / gt_len)

            return float(ndtw_score)

        except Exception as e:
            ts_log("[GTEval]", f"nDTW calculation failed: {e}", "ERROR")
            return None

    def evaluate_batch(self, task_names: Optional[List[str]] = None,
                      max_steps: int = 50,
                      max_tasks: int = 0) -> List[Dict]:
        """
        批量评估任务

        Args:
            task_names: 任务名称列表（如果为None，则评估所有任务）
            max_steps: 最大控制步数
            max_tasks: 最大任务数量（0表示全部）

        Returns:
            评估结果列表
        """
        # 获取任务列表
        if task_names is None:
            task_names = self.gt_loader.list_available_tasks()

        if max_tasks > 0:
            task_names = task_names[:max_tasks]

        ts_log("[GTEval]", f"Batch evaluation: {len(task_names)} tasks")

        results = []
        for i, task_name in enumerate(task_names):
            ts_log("[GTEval]", f"\n{'='*80}")
            ts_log("[GTEval]", f"Task {i+1}/{len(task_names)}: {task_name}")
            ts_log("[GTEval]", f"{'='*80}")

            try:
                result = self.evaluate_task_with_gt(task_name, max_steps)
                results.append(result)
            except Exception as e:
                ts_log("[GTEval]", f"Task failed: {e}", "ERROR")
                results.append({
                    "task_name": task_name,
                    "success": False,
                    "error": str(e)
                })

        return results


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="Mode B Evaluation with Ground Truth and Asset Support"
    )
    parser.add_argument("--checkpoint", type=str, default=None,
                       help="Model checkpoint path (direct inference)")
    parser.add_argument("--server-url", type=str, default=None,
                       help="HTTP inference server URL (deployment mode)")
    parser.add_argument("--gt-dir", type=str,
                       default=None,
                       help="Ground truth data directory (default: local eval_json_data)")
    parser.add_argument("--task", type=str, default=None,
                       help="Single task name to evaluate")
    parser.add_argument("--batch", action="store_true",
                       help="Run batch evaluation on all tasks")
    parser.add_argument("--max-tasks", type=int, default=0,
                       help="Maximum number of tasks to evaluate (0=all)")
    parser.add_argument("--max-steps", type=int, default=50,
                       help="Maximum control steps per task")
    parser.add_argument("--disable-lockstep", action="store_true",
                       help="Disable lockstep mode")
    parser.add_argument("--output", type=str,
                       default="outputs/gt_evaluation/results.json",
                       help="Output results file")
    parser.add_argument("--image-base", type=str,
                       default="http://127.0.0.1:8081",
                       help="PegasusSimulator HTTP base URL (default: http://127.0.0.1:8081)")

    args = parser.parse_args()

    # 验证参数
    if not args.checkpoint and not args.server_url:
        print("Error: Must provide either --checkpoint or --server-url")
        return 1

    # 初始化评估器
    evaluator = GTEvaluator(
        checkpoint_path=args.checkpoint,
        server_url=args.server_url,
        gt_dir=args.gt_dir,
        image_base=args.image_base,
        enable_lockstep=not args.disable_lockstep
    )

    if not evaluator.initialize():
        ts_log("[Main]", "Initialization failed", "ERROR")
        return 1

    # 执行评估
    if args.task:
        # 单任务评估
        result = evaluator.evaluate_task_with_gt(args.task, args.max_steps)

        # 打印结果
        print("\n" + "="*80)
        print("EVALUATION RESULT")
        print("="*80)
        print(f"Task: {args.task}")
        print(f"Success: {result.get('success', False)}")
        print(f"Final Distance: {result.get('final_distance', 0):.3f}m")
        print(f"Steps: {result.get('steps', 0)}")
        if result.get('ndtw_score') is not None:
            print(f"nDTW Score: {result['ndtw_score']:.4f}")
        print(f"Use Object: {result.get('use_obj', 0)}")
        print(f"Asset Loaded: {result.get('asset_loaded', False)}")
        print("="*80)

        return 0 if result.get('success') else 1

    elif args.batch:
        # 批量评估
        results = evaluator.evaluate_batch(
            max_steps=args.max_steps,
            max_tasks=args.max_tasks
        )

        # 统计结果
        successful = [r for r in results if r.get("success")]
        with_obj = [r for r in results if r.get("use_obj") == 1]
        without_obj = [r for r in results if r.get("use_obj") == 0]

        success_rate = len(successful) / len(results) if results else 0.0
        avg_ndtw = np.mean([r["ndtw_score"] for r in results
                           if r.get("ndtw_score") is not None])

        # 打印统计
        print("\n" + "="*80)
        print("BATCH EVALUATION RESULTS")
        print("="*80)
        print(f"Total Tasks: {len(results)}")
        print(f"Successful: {len(successful)} ({success_rate:.1%})")
        print(f"With Object: {len(with_obj)}")
        print(f"Without Object: {len(without_obj)}")
        print(f"Average nDTW: {avg_ndtw:.4f}")
        print("="*80)

        # 保存结果
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(convert_numpy_to_python(results), f, indent=2)
        print(f"\nResults saved to: {output_path}")

        return 0

    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
Ground Truth Data Loader for Mode B Evaluation
从验证集JSON加载ground truth数据，自动处理delta和时间逻辑
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple


class GroundTruthLoader:
    """Ground Truth数据加载器"""

    def __init__(self, gt_dir: str = None):
        """
        初始化Ground Truth加载器

        Args:
            gt_dir: 验证集JSON目录路径（默认使用本地eval_json_data目录）
        """
        if gt_dir is None:
            # 默认使用本地拷贝的验证集数据
            gt_dir = Path(__file__).parent / "eval_json_data"
        self.gt_dir = Path(gt_dir)
        self._gt_cache = {}  # 缓存已加载的ground truth数据

    def list_available_tasks(self) -> List[str]:
        """列出所有可用的任务"""
        json_files = sorted(self.gt_dir.glob("*.json"))
        return [f.stem for f in json_files]

    def load_task(self, task_name: str) -> Optional[Dict]:
        """
        加载指定任务的ground truth数据

        Args:
            task_name: 任务名称（不含.json后缀）

        Returns:
            任务数据字典，包含：
            - instruction: 任务指令
            - instruction_unified: 统一指令
            - use_obj: 是否需要物体 (0/1)
            - initial_pos: 初始位置 [x, y, z, roll, pitch, yaw] (厘米)
            - end_pos: 结束位置 [x, y, z, roll, pitch, yaw] (厘米)
            - target_pos: 目标位置 [x, y, z, roll, pitch, yaw] (厘米)
            - reference_trajectory: 参考轨迹 [[x, y, z, roll, pitch, yaw], ...] (米)
            - reference_trajectory_local: 局部坐标系轨迹 (米)
        """
        # 检查缓存
        if task_name in self._gt_cache:
            return self._gt_cache[task_name]

        # 加载JSON文件
        json_path = self.gt_dir / f"{task_name}.json"
        if not json_path.exists():
            print(f"[GT Loader] Task not found: {task_name}")
            return None

        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # 提取基本信息
            task_data = {
                "instruction": data.get("instruction", ""),
                "instruction_unified": data.get("instruction_unified", ""),
                "use_obj": data.get("use_obj", 0),
                "initial_pos": data.get("initial_pos", [0, 0, 0, 0, 0, 0]),
                "end_pos": data.get("end_pos", [0, 0, 0, 0, 0, 0]),
                "target_pos": data.get("target_pos", [0, 0, 0, 0, 0, 0]),
            }

            # 提取参考轨迹
            reference = data.get("reference", {})
            trajectory = reference.get("trajectory", [])
            task_data["reference_trajectory"] = trajectory

            # 转换为局部坐标系（以initial_pos为原点）
            task_data["reference_trajectory_local"] = self._convert_to_local_frame(
                trajectory, task_data["initial_pos"]
            )

            # 缓存数据
            self._gt_cache[task_name] = task_data

            return task_data

        except Exception as e:
            print(f"[GT Loader] Failed to load task {task_name}: {e}")
            return None

    def _convert_to_local_frame(self, trajectory: List[List[float]],
                                initial_pos: List[float]) -> List[List[float]]:
        """
        将全局坐标系轨迹转换为局部坐标系

        Args:
            trajectory: 全局坐标系轨迹 [[x, y, z, roll, pitch, yaw], ...] (米)
            initial_pos: 初始位置 [x, y, z, roll, pitch, yaw] (厘米)

        Returns:
            局部坐标系轨迹 [[x, y, z, roll, pitch, yaw], ...] (米)
        """
        if not trajectory:
            return []

        # 将initial_pos从厘米转换为米
        initial_pos_m = [
            initial_pos[0] / 100.0,  # x
            initial_pos[1] / 100.0,  # y
            initial_pos[2] / 100.0,  # z
            initial_pos[3],          # roll
            initial_pos[4],          # pitch
            initial_pos[5]           # yaw
        ]

        # 转换轨迹到局部坐标系
        local_trajectory = []
        for pose in trajectory:
            if len(pose) >= 6:
                local_pose = [
                    pose[0] - initial_pos_m[0],  # delta x
                    pose[1] - initial_pos_m[1],  # delta y
                    pose[2] - initial_pos_m[2],  # delta z
                    pose[3],                      # roll (保持不变)
                    pose[4],                      # pitch (保持不变)
                    pose[5]                       # yaw (保持不变)
                ]
                local_trajectory.append(local_pose)

        return local_trajectory

    def get_task_for_evaluation(self, task_name: str) -> Optional[Dict]:
        """
        获取用于Mode B评估的任务配置

        Args:
            task_name: 任务名称

        Returns:
            评估任务配置，包含：
            - instruction: 任务指令
            - use_obj: 是否需要物体
            - initial_position: 初始位置 [x, y, z] (米)
            - target_position: 目标位置 [x, y, z] (米)
            - ground_truth_trajectory: 参考轨迹 (局部坐标系，米)
        """
        task_data = self.load_task(task_name)
        if not task_data:
            return None

        # 转换为评估配置格式
        initial_pos = task_data["initial_pos"]
        target_pos = task_data["target_pos"]

        eval_config = {
            "instruction": task_data["instruction"],
            "use_obj": task_data["use_obj"],
            "initial_position": [
                initial_pos[0] / 100.0,  # 厘米转米
                initial_pos[1] / 100.0,
                initial_pos[2] / 100.0
            ],
            "target_position": [
                target_pos[0] / 100.0,  # 厘米转米
                target_pos[1] / 100.0,
                target_pos[2] / 100.0
            ],
            "ground_truth_trajectory": task_data["reference_trajectory_local"],
            "asset_position": [
                target_pos[0] / 100.0,  # 物体位置（如果use_obj=1）
                target_pos[1] / 100.0,
                target_pos[2] / 100.0
            ] if task_data["use_obj"] == 1 else None
        }

        return eval_config

    def get_nDTW_reference(self, task_name: str) -> Optional[List[List[float]]]:
        """
        获取用于nDTW计算的参考轨迹

        Args:
            task_name: 任务名称

        Returns:
            参考轨迹 [[x, y, z, roll, pitch, yaw], ...] (米，局部坐标系)
        """
        task_data = self.load_task(task_name)
        if not task_data:
            return None

        return task_data["reference_trajectory_local"]


def main():
    """测试Ground Truth加载器"""
    loader = GroundTruthLoader()

    # 列出所有任务
    tasks = loader.list_available_tasks()
    print(f"Found {len(tasks)} tasks")

    if tasks:
        # 测试加载第一个任务
        task_name = tasks[0]
        print(f"\nTesting task: {task_name}")

        task_data = loader.load_task(task_name)
        if task_data:
            print(f"  Instruction: {task_data['instruction']}")
            print(f"  Use Object: {task_data['use_obj']}")
            print(f"  Initial Pos: {task_data['initial_pos'][:3]}")
            print(f"  Trajectory Length: {len(task_data['reference_trajectory'])}")

        eval_config = loader.get_task_for_evaluation(task_name)
        if eval_config:
            print(f"\nEval Config:")
            print(f"  Instruction: {eval_config['instruction']}")
            print(f"  Initial: {eval_config['initial_position']}")
            print(f"  Target: {eval_config['target_position']}")
            print(f"  GT Trajectory: {len(eval_config['ground_truth_trajectory'])} steps")


if __name__ == "__main__":
    main()

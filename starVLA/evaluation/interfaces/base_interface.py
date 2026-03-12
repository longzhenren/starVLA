"""
闭环评估系统 - 基础接口定义
Closed-Loop Evaluation System - Base Interface

提供统一的环境交互接口，支持两种模式：
- 模式A：相机直接采集（Camera Direct）
- 模式B：pymavlink控制（Pymavlink Control）
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple
import numpy as np
from PIL import Image


class BaseEnvironmentInterface(ABC):
    """环境交互基础接口"""

    def __init__(self, env_id: int, config: Dict):
        """
        初始化环境接口

        Args:
            env_id: 环境ID
            config: 配置字典
        """
        self.env_id = env_id
        self.config = config
        self.is_initialized = False

    @abstractmethod
    def initialize(self) -> bool:
        """
        初始化环境

        Returns:
            是否成功初始化
        """
        pass

    @abstractmethod
    def reset(self, task_config: Dict) -> Dict:
        """
        重置环境到初始状态

        Args:
            task_config: 任务配置（包含初始位置、目标等）

        Returns:
            初始观测 {
                "image": PIL.Image,
                "depth": Optional[PIL.Image],
                "state": np.ndarray,  # [pos, vel, acc, att]
                "instruction": str
            }
        """
        pass

    @abstractmethod
    def step(self, action: np.ndarray) -> Tuple[Dict, float, bool, Dict]:
        """
        执行一步动作

        Args:
            action: 动作向量 [pos_delta, vel, acc, att_delta] or [pos, vel, acc]

        Returns:
            observation: 观测字典
            reward: 奖励值
            done: 是否结束
            info: 额外信息
        """
        pass

    @abstractmethod
    def get_state(self) -> Dict:
        """
        获取当前状态

        Returns:
            状态字典 {
                "position": [x, y, z],
                "velocity": [vx, vy, vz],
                "acceleration": [ax, ay, az],
                "attitude": [roll, pitch, yaw],
                "timestamp": float
            }
        """
        pass

    @abstractmethod
    def close(self):
        """关闭环境"""
        pass

    def check_success(self, current_pos: np.ndarray, target_pos: np.ndarray,
                     threshold: float = 0.5) -> bool:
        """
        检查是否成功到达目标

        Args:
            current_pos: 当前位置
            target_pos: 目标位置
            threshold: 距离阈值（米）

        Returns:
            是否成功
        """
        distance = np.linalg.norm(current_pos - target_pos)
        return distance < threshold

"""
模式A：相机直接采集接口
Camera Direct Interface

直接移动相机到指定位置采集图像和深度信息
参考：~/datacollect0204/batch_collector_v6.py
"""

import sys
import os
import time
import numpy as np
from typing import Dict, List, Optional, Tuple
from PIL import Image
from pathlib import Path

from .base_interface import BaseEnvironmentInterface


class CameraDirectInterface(BaseEnvironmentInterface):
    """
    模式A：相机直接采集

    特点：
    - 直接移动相机到目标位置
    - 无物理模拟，纯视觉采集
    - 适用于快速评估和数据采集
    """

    def __init__(self, env_id: int, config: Dict):
        super().__init__(env_id, config)

        # Isaac Sim相关
        self.simulation_app = None
        self.stage = None
        self.cameras = []
        self.render_products = []

        # 配置参数
        self.usd_path = config.get("usd_path")
        self.resolution = config.get("resolution", [600, 600])
        self.headless = config.get("headless", True)
        self.num_cameras = config.get("num_cameras", 1)

        # 当前状态
        self.current_position = np.zeros(3)
        self.current_attitude = np.array([1, 0, 0, 0])  # quaternion [w,x,y,z]
        self.timestamp = 0.0

    def initialize(self) -> bool:
        """初始化Isaac Sim环境"""
        try:
            # 延迟导入Isaac Sim（避免在非Isaac环境中导入失败）
            from isaacsim import SimulationApp

            self.simulation_app = SimulationApp({
                "headless": self.headless,
                "window_width": 1920,
                "window_height": 1080,
                "renderer": "RayTracedLighting",
            })

            import omni.timeline
            import omni.usd
            import omni.replicator.core as rep
            from omni.isaac.core.utils.prims import get_current_stage

            # 停止timeline
            omni.timeline.get_timeline_interface().stop()

            # 加载USD场景
            omni.usd.get_context().open_stage(self.usd_path)
            self.stage = get_current_stage()

            # 创建相机
            self._create_cameras()

            # 创建Writer类（动态创建以避免模块级导入问题）
            class SimpleImageWriter(rep.Writer):
                def __init__(self):
                    self.latest_rgb = None
                    self.latest_depth = None
                    self.annotators = ["rgb", "distance_to_image_plane"]
                    self.write_count = 0

                def write(self, data):
                    self.write_count += 1
                    print(f"[Writer] write() called (count={self.write_count}), data keys: {list(data.keys())}")

                    # Get RGB and depth data directly by key name
                    if 'rgb' in data:
                        self.latest_rgb = data['rgb'].copy() if data['rgb'] is not None else None
                        if self.latest_rgb is not None:
                            print(f"[Writer] Captured RGB image: shape={self.latest_rgb.shape}")

                    if 'distance_to_image_plane' in data:
                        self.latest_depth = data['distance_to_image_plane'].copy() if data['distance_to_image_plane'] is not None else None
                        if self.latest_depth is not None:
                            print(f"[Writer] Captured depth image: shape={self.latest_depth.shape}")

            # 注册并创建Writer实例
            rep.WriterRegistry.register(SimpleImageWriter)
            self.writer = SimpleImageWriter()
            print(f"[CameraDirectInterface] Created Writer with annotators: {self.writer.annotators}")
            self.writer.attach(self.render_products)
            print(f"[CameraDirectInterface] Attached Writer to {len(self.render_products)} render products")

            self.is_initialized = True
            print(f"[CameraDirectInterface] Env {self.env_id} initialized")
            return True

        except Exception as e:
            print(f"[CameraDirectInterface] Initialization failed: {e}")
            return False

    def _create_cameras(self):
        """创建相机"""
        from isaacsim.sensors.camera.camera import Camera
        import omni.replicator.core as rep

        for i in range(self.num_cameras):
            camera_prim_path = f"/World/EvalCamera_{i:02d}"
            camera = Camera(
                prim_path=camera_prim_path,
                frequency=30,
                resolution=tuple(self.resolution)
            )
            camera.initialize()
            camera.set_clipping_range(0.05, 20000.0)
            camera.set_focal_length(1.0)
            self.cameras.append(camera)

            # 创建render product
            rp = rep.create.render_product(camera_prim_path, tuple(self.resolution), name=f"RP_Eval_{i:02d}")
            self.render_products.append(rp)

    def reset(self, task_config: Dict) -> Dict:
        """
        重置环境

        Args:
            task_config: {
                "initial_position": [x, y, z],
                "initial_attitude": [w, x, y, z],
                "target_position": [x, y, z],
                "instruction": str
            }
        """
        # 设置初始位置
        self.current_position = np.array(task_config["initial_position"])
        self.current_attitude = np.array(task_config.get("initial_attitude", [1, 0, 0, 0]))
        self.timestamp = 0.0

        # 移动相机到初始位置并采集图像
        observation = self._capture_at_position(
            self.current_position,
            self.current_attitude
        )

        observation["instruction"] = task_config.get("instruction", "")
        observation["target_position"] = np.array(task_config["target_position"])

        return observation

    def step(self, action: np.ndarray) -> Tuple[Dict, float, bool, Dict]:
        """
        执行一步动作

        Args:
            action: [pos_delta_x, pos_delta_y, pos_delta_z, ...] or [pos_x, pos_y, pos_z, ...]

        Returns:
            observation, reward, done, info
        """
        # 解析动作（假设前3维是位置）
        if self.config.get("use_delta", False):
            # Delta模式：相对位置
            self.current_position += action[:3]
        else:
            # Absolute模式：绝对位置
            self.current_position = action[:3]

        # 更新时间戳
        self.timestamp += self.config.get("dt", 0.2)

        # 采集观测
        observation = self._capture_at_position(
            self.current_position,
            self.current_attitude
        )

        # 计算奖励（简单的距离奖励）
        target_pos = observation.get("target_position", np.zeros(3))
        distance = np.linalg.norm(self.current_position - target_pos)
        reward = -distance

        # 检查是否完成
        done = self.check_success(self.current_position, target_pos)

        info = {
            "distance_to_target": distance,
            "timestamp": self.timestamp
        }

        return observation, reward, done, info

    def _capture_at_position(self, position: np.ndarray,
                            attitude: np.ndarray) -> Dict:
        """
        在指定位置采集图像

        Args:
            position: [x, y, z]
            attitude: [w, x, y, z] quaternion

        Returns:
            observation dict
        """
        import omni.replicator.core as rep

        print(f"[Capture] Position: {position}, Attitude: {attitude}")

        # 设置相机位姿
        camera = self.cameras[0]

        # 转换四元数格式：[w, x, y, z] -> [x, y, z, w]
        quat_xyzw = np.array([attitude[1], attitude[2], attitude[3], attitude[0]])

        # 移动相机
        camera.set_world_pose(np.array(position), quat_xyzw)
        print(f"[Capture] Camera pose set")

        # 渲染
        print(f"[Capture] Calling rep.orchestrator.step()...")
        rep.orchestrator.step(delta_time=0.0, rt_subframes=1)
        print(f"[Capture] rep.orchestrator.step() completed")

        # 获取图像数据
        print(f"[Capture] Writer state: rgb={self.writer.latest_rgb is not None}, depth={self.writer.latest_depth is not None}, write_count={self.writer.write_count}")
        rgb_image = self.writer.latest_rgb if self.writer.latest_rgb is not None else np.zeros((self.resolution[1], self.resolution[0], 3), dtype=np.uint8)
        depth_image = self.writer.latest_depth if self.writer.latest_depth is not None else np.zeros((self.resolution[1], self.resolution[0]), dtype=np.float32)

        # 构建观测
        observation = {
            'image': rgb_image,
            'depth': depth_image,
            'position': position.copy(),
            'velocity': np.zeros(3),
            'acceleration': np.zeros(3),
            'attitude': attitude.copy(),
            'state': np.concatenate([position, np.zeros(3), np.zeros(3)]),
            'has_valid_image': self.writer.latest_rgb is not None
        }

        return observation

    def get_state(self) -> Dict:
        """获取当前状态"""
        from scipy.spatial.transform import Rotation

        rot = Rotation.from_quat([
            self.current_attitude[1],
            self.current_attitude[2],
            self.current_attitude[3],
            self.current_attitude[0]
        ])
        euler = rot.as_euler('xyz', degrees=False)

        return {
            "position": self.current_position.tolist(),
            "velocity": [0, 0, 0],  # Unknown in camera mode
            "acceleration": [0, 0, 0],  # Unknown in camera mode
            "attitude": euler.tolist(),
            "timestamp": self.timestamp
        }

    def close(self):
        """关闭环境"""
        if self.simulation_app:
            self.simulation_app.close()
        self.is_initialized = False
        print(f"[CameraDirectInterface] Env {self.env_id} closed")

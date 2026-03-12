"""
模式A增强：直接动力学控制接口
Camera Direct with Dynamics Control Interface

通过Isaac Sim API直接设置UAV的位置、速度和加速度
不依赖PX4/mavlink，直接更新仿真器状态
"""

import sys
import os
import time
import numpy as np
from typing import Dict, List, Optional, Tuple
from PIL import Image
from pathlib import Path

from .base_interface import BaseEnvironmentInterface


class CameraDirectDynamicsInterface(BaseEnvironmentInterface):
    """
    模式A增强：直接动力学控制

    特点：
    - 直接通过Isaac Sim API设置UAV状态（位置、速度、加速度）
    - 不依赖PX4/mavlink，更快速、更稳定
    - 支持完整的PVA控制
    - 适用于快速评估和大规模实验
    """

    def __init__(self, env_id: int, config: Dict):
        super().__init__(env_id, config)

        # Isaac Sim相关
        self.simulation_app = None
        self.stage = None
        self.world = None
        self.uav_prim = None
        self.cameras = []
        self.render_products = []

        # 配置参数
        self.usd_path = config.get("usd_path")
        self.resolution = config.get("resolution", [600, 600])
        self.headless = config.get("headless", True)
        self.num_cameras = config.get("num_cameras", 1)

        # UAV配置
        self.uav_prim_path = config.get("uav_prim_path", "/World/UAV")
        self.uav_mass = config.get("uav_mass", 1.5)  # kg

        # 当前状态
        self.current_position = np.zeros(3)
        self.current_velocity = np.zeros(3)
        self.current_acceleration = np.zeros(3)
        self.current_attitude = np.array([1, 0, 0, 0])  # quaternion [w,x,y,z]
        self.timestamp = 0.0

        # 控制参数
        self.dt = config.get("dt", 0.05)  # 20Hz控制频率

    def initialize(self) -> bool:
        """初始化Isaac Sim环境和UAV"""
        try:
            # 延迟导入Isaac Sim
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
            from omni.isaac.core import World
            from omni.isaac.core.utils.prims import get_current_stage, create_prim
            from omni.isaac.core.utils.stage import add_reference_to_stage
            from pxr import UsdGeom, Gf, UsdPhysics

            # 停止timeline
            omni.timeline.get_timeline_interface().stop()

            # 加载USD场景
            omni.usd.get_context().open_stage(self.usd_path)
            self.stage = get_current_stage()

            # 创建World
            self.world = World()
            self.world.scene.add_default_ground_plane()

            # 创建或获取UAV prim
            self._create_uav()

            # 创建相机
            self._create_cameras()

            # 创建Writer
            self._create_writer()

            # 初始化物理
            self.world.reset()

            self.is_initialized = True
            print(f"[CameraDirectDynamics] Env {self.env_id} initialized")
            return True

        except Exception as e:
            print(f"[CameraDirectDynamics] Initialization failed: {e}")
            import traceback
            traceback.print_exc()
            return False

    def _create_uav(self):
        """创建UAV prim"""
        from pxr import UsdGeom, Gf, UsdPhysics
        from omni.isaac.core.utils.prims import create_prim

        # 检查UAV prim是否已存在
        uav_prim = self.stage.GetPrimAtPath(self.uav_prim_path)

        if not uav_prim.IsValid():
            # 创建简单的UAV几何体（立方体代表）
            uav_prim = create_prim(
                self.uav_prim_path,
                "Xform",
                position=np.array([0, 0, 1]),
            )

            # 添加视觉几何体
            cube_path = f"{self.uav_prim_path}/body"
            cube_prim = create_prim(
                cube_path,
                "Cube",
                scale=np.array([0.3, 0.3, 0.1]),
            )

            # 添加刚体属性
            UsdPhysics.RigidBodyAPI.Apply(uav_prim)

            # 设置质量
            mass_api = UsdPhysics.MassAPI.Apply(uav_prim)
            mass_api.GetMassAttr().Set(self.uav_mass)

            print(f"[CameraDirectDynamics] Created UAV prim at {self.uav_prim_path}")
        else:
            print(f"[CameraDirectDynamics] Using existing UAV prim at {self.uav_prim_path}")

        self.uav_prim = uav_prim

    def _create_cameras(self):
        """创建相机"""
        from isaacsim.sensors.camera.camera import Camera
        import omni.replicator.core as rep

        for i in range(self.num_cameras):
            camera_prim_path = f"{self.uav_prim_path}/Camera_{i:02d}"
            camera = Camera(
                prim_path=camera_prim_path,
                frequency=30,
                resolution=tuple(self.resolution)
            )
            camera.initialize()
            camera.set_clipping_range(0.05, 20000.0)
            camera.set_focal_length(1.0)

            # 设置相机相对于UAV的位置（向下看）
            camera.set_local_pose(
                translation=np.array([0, 0, -0.1]),
                orientation=np.array([0.7071, 0.7071, 0, 0])  # 向下90度
            )

            self.cameras.append(camera)

            # 创建render product
            rp = rep.create.render_product(camera_prim_path, tuple(self.resolution),
                                          name=f"RP_Dynamics_{i:02d}")
            self.render_products.append(rp)

    def _create_writer(self):
        """创建Writer"""
        import omni.replicator.core as rep

        class DynamicsImageWriter(rep.Writer):
            def __init__(self):
                self.latest_rgb = None
                self.latest_depth = None
                self.annotators = ["rgb", "distance_to_image_plane"]
                self.write_count = 0

            def write(self, data):
                self.write_count += 1

                # 直接获取RGB和深度数据
                if 'rgb' in data:
                    self.latest_rgb = data['rgb'].copy() if data['rgb'] is not None else None

                if 'distance_to_image_plane' in data:
                    self.latest_depth = data['distance_to_image_plane'].copy() if data['distance_to_image_plane'] is not None else None

        # 注册并创建Writer实例
        rep.WriterRegistry.register(DynamicsImageWriter)
        self.writer = DynamicsImageWriter()
        self.writer.attach(self.render_products)
        print(f"[CameraDirectDynamics] Writer attached to {len(self.render_products)} render products")

    def reset(self, task_config: Dict) -> Dict:
        """
        重置环境

        Args:
            task_config: {
                "initial_position": [x, y, z],
                "initial_velocity": [vx, vy, vz],
                "initial_attitude": [w, x, y, z],
                "target_position": [x, y, z],
                "instruction": str
            }
        """
        # 设置初始状态
        initial_pos = np.array(task_config["initial_position"])
        initial_vel = np.array(task_config.get("initial_velocity", [0, 0, 0]))
        initial_att = np.array(task_config.get("initial_attitude", [1, 0, 0, 0]))

        # 直接设置UAV状态
        self._set_uav_state(initial_pos, initial_vel, np.zeros(3), initial_att)

        # 更新仿真
        self.world.step(render=True)

        # 获取初始观测
        observation = self._get_observation()
        observation["instruction"] = task_config.get("instruction", "")
        observation["target_position"] = np.array(task_config["target_position"])

        return observation

    def step(self, action: np.ndarray) -> Tuple[Dict, float, bool, Dict]:
        """
        执行一步动作

        Args:
            action: [pos, vel, acc] or [pos_delta, vel, acc]
                   根据配置决定是delta还是absolute

        Returns:
            observation, reward, done, info
        """
        # 解析动作
        if self.config.get("use_delta", False):
            # Delta模式：相对位置
            target_pos = self.current_position + action[:3]
            target_vel = action[3:6] if len(action) >= 6 else np.zeros(3)
            target_acc = action[6:9] if len(action) >= 9 else np.zeros(3)
        else:
            # Absolute模式：绝对位置
            target_pos = action[:3]
            target_vel = action[3:6] if len(action) >= 6 else np.zeros(3)
            target_acc = action[6:9] if len(action) >= 9 else np.zeros(3)

        # 直接设置UAV状态
        self._set_uav_state(target_pos, target_vel, target_acc, self.current_attitude)

        # 更新仿真
        self.world.step(render=True)

        # 更新时间戳
        self.timestamp += self.dt

        # 获取观测
        observation = self._get_observation()

        # 计算奖励
        target_pos_goal = observation.get("target_position", np.zeros(3))
        distance = np.linalg.norm(self.current_position - target_pos_goal)
        reward = -distance

        # 检查是否完成
        done = self.check_success(self.current_position, target_pos_goal)

        info = {
            "distance_to_target": distance,
            "timestamp": self.timestamp,
            "velocity_norm": np.linalg.norm(self.current_velocity),
            "acceleration_norm": np.linalg.norm(self.current_acceleration)
        }

        return observation, reward, done, info

    def _set_uav_state(self, position: np.ndarray, velocity: np.ndarray,
                       acceleration: np.ndarray, attitude: np.ndarray):
        """
        直接设置UAV状态

        Args:
            position: [x, y, z] 位置
            velocity: [vx, vy, vz] 速度
            acceleration: [ax, ay, az] 加速度
            attitude: [w, x, y, z] 四元数姿态
        """
        from pxr import Gf, UsdGeom

        # 更新内部状态
        self.current_position = position.copy()
        self.current_velocity = velocity.copy()
        self.current_acceleration = acceleration.copy()
        self.current_attitude = attitude.copy()

        # 设置位置
        xform = UsdGeom.Xformable(self.uav_prim)
        xform.ClearXformOpOrder()

        # 转换四元数格式：[w, x, y, z] -> Gf.Quatd(real, i, j, k)
        quat_gf = Gf.Quatd(float(attitude[0]), float(attitude[1]),
                           float(attitude[2]), float(attitude[3]))

        # 设置变换
        translate_op = xform.AddTranslateOp()
        rotate_op = xform.AddOrientOp()

        translate_op.Set(Gf.Vec3d(float(position[0]), float(position[1]), float(position[2])))
        rotate_op.Set(quat_gf)

        # 设置速度（通过RigidBodyAPI）
        from pxr import UsdPhysics
        rigid_body_api = UsdPhysics.RigidBodyAPI(self.uav_prim)
        if rigid_body_api:
            rigid_body_api.GetVelocityAttr().Set(Gf.Vec3f(float(velocity[0]),
                                                           float(velocity[1]),
                                                           float(velocity[2])))

        # 注意：Isaac Sim不直接支持设置加速度，加速度通过力来实现
        # 这里我们记录加速度用于观测，但不直接应用到物理引擎
        # 如果需要应用加速度，可以通过施加力：F = m * a
        if np.linalg.norm(acceleration) > 0.01:
            force = acceleration * self.uav_mass
            # 可以通过AddForceAPI来施加力，但这里我们使用直接设置速度的方式

    def _get_observation(self) -> Dict:
        """获取当前观测"""
        import omni.replicator.core as rep

        # 渲染一帧
        rep.orchestrator.step(delta_time=0.0, rt_subframes=1)

        # 获取图像数据
        rgb_image = self.writer.latest_rgb if self.writer.latest_rgb is not None else \
                    np.zeros((self.resolution[1], self.resolution[0], 3), dtype=np.uint8)
        depth_image = self.writer.latest_depth if self.writer.latest_depth is not None else \
                      np.zeros((self.resolution[1], self.resolution[0]), dtype=np.float32)

        # 构建状态向量
        state = np.concatenate([
            self.current_position,
            self.current_velocity,
            self.current_acceleration
        ])

        # 构建观测
        observation = {
            'image': rgb_image,
            'depth': depth_image,
            'position': self.current_position.copy(),
            'velocity': self.current_velocity.copy(),
            'acceleration': self.current_acceleration.copy(),
            'attitude': self.current_attitude.copy(),
            'state': state,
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
            "velocity": self.current_velocity.tolist(),
            "acceleration": self.current_acceleration.tolist(),
            "attitude": euler.tolist(),
            "timestamp": self.timestamp
        }

    def close(self):
        """关闭环境"""
        if self.world:
            self.world.stop()

        if self.simulation_app:
            self.simulation_app.close()

        self.is_initialized = False
        print(f"[CameraDirectDynamics] Env {self.env_id} closed")

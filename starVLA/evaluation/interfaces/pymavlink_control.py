"""
模式B：Pymavlink控制接口
Pymavlink Control Interface

使用pymavlink发送控制命令并获取传感器状态
参考：~/PegasusSimulator-5.1-rl/examples/simple_trajectory_collector.py
"""

import sys
import os
import time
import math
import numpy as np
from typing import Dict, List, Optional, Tuple
from PIL import Image
import threading

from .base_interface import BaseEnvironmentInterface


class PymavlinkControlInterface(BaseEnvironmentInterface):
    """
    模式B：Pymavlink控制

    特点：
    - 使用pymavlink发送控制命令
    - 真实物理模拟
    - 获取传感器状态
    - 适用于真实闭环评估
    """

    def __init__(self, env_id: int, config: Dict):
        super().__init__(env_id, config)

        # Pymavlink连接
        self.mavlink_conn = None
        self.px4_port = 14580 + env_id

        # HTTP API配置
        self.http_base = config.get("http_base", f"http://127.0.0.1:8081")

        # 状态
        self.current_state = {
            "position": np.zeros(3),
            "velocity": np.zeros(3),
            "acceleration": np.zeros(3),
            "attitude": np.zeros(3),  # [roll, pitch, yaw]
            "timestamp": 0.0
        }

        # 控制参数
        self.control_dt = config.get("control_dt", 0.05)  # 20Hz
        self.control_thread = None
        self.control_running = False

    def initialize(self) -> bool:
        """初始化pymavlink连接"""
        try:
            from pymavlink import mavutil

            # 连接到PX4
            conn_str = f"udpout:127.0.0.1:{self.px4_port}"
            self.mavlink_conn = mavutil.mavlink_connection(conn_str, source_system=255)

            print(f"[PymavlinkControl] Env {self.env_id} connected to {conn_str}")

            # 等待心跳
            self._wait_for_heartbeat(timeout=10.0)

            self.is_initialized = True
            return True

        except Exception as e:
            print(f"[PymavlinkControl] Initialization failed: {e}")
            return False

    def _wait_for_heartbeat(self, timeout: float = 10.0):
        """等待PX4心跳"""
        start_time = time.time()
        while time.time() - start_time < timeout:
            msg = self.mavlink_conn.recv_match(type='HEARTBEAT', blocking=True, timeout=1.0)
            if msg:
                print(f"[PymavlinkControl] Heartbeat received from system {msg.get_srcSystem()}")
                return
        raise TimeoutError("No heartbeat received from PX4")

    def reset(self, task_config: Dict) -> Dict:
        """
        重置环境

        Args:
            task_config: {
                "initial_position": [x, y, z],
                "target_position": [x, y, z],
                "instruction": str
            }
        """
        # 通过HTTP API重置PX4
        self._http_px4_recover()

        # 等待系统就绪
        time.sleep(2.0)

        # 起飞到初始位置
        initial_pos = np.array(task_config["initial_position"])
        self._takeoff_to_position(initial_pos)

        # 获取初始观测
        observation = self._get_observation()
        observation["instruction"] = task_config.get("instruction", "")
        observation["target_position"] = np.array(task_config["target_position"])

        return observation

    def step(self, action: np.ndarray) -> Tuple[Dict, float, bool, Dict]:
        """
        执行一步动作

        Args:
            action: [pos_delta, vel, acc, att_delta] or [pos, vel, acc]
                   根据配置决定是delta还是absolute
        """
        # 解析动作
        if self.config.get("use_delta", False):
            # Delta模式
            target_pos = self.current_state["position"] + action[:3]
            target_vel = action[3:6] if len(action) >= 6 else np.zeros(3)
            target_acc = action[6:9] if len(action) >= 9 else np.zeros(3)
        else:
            # Absolute模式
            target_pos = action[:3]
            target_vel = action[3:6] if len(action) >= 6 else np.zeros(3)
            target_acc = action[6:9] if len(action) >= 9 else np.zeros(3)

        # 发送PVA setpoint
        self._send_pva_setpoint(target_pos, target_vel, target_acc)

        # 等待一个控制周期
        time.sleep(self.control_dt)

        # 获取观测
        observation = self._get_observation()

        # 计算奖励
        target_pos_goal = observation.get("target_position", np.zeros(3))
        distance = np.linalg.norm(self.current_state["position"] - target_pos_goal)
        reward = -distance

        # 检查是否完成
        done = self.check_success(self.current_state["position"], target_pos_goal)

        info = {
            "distance_to_target": distance,
            "timestamp": self.current_state["timestamp"]
        }

        return observation, reward, done, info

    def _send_pva_setpoint(self, pos: np.ndarray, vel: np.ndarray, acc: np.ndarray):
        """
        发送PVA setpoint

        坐标变换：ENU -> NED
        """
        from pymavlink import mavutil

        # ENU -> NED 坐标变换
        ned_x = pos[1]
        ned_y = pos[0]
        ned_z = -pos[2]
        ned_vx = vel[1]
        ned_vy = vel[0]
        ned_vz = -vel[2]
        ned_ax = acc[1]
        ned_ay = acc[0]
        ned_az = -acc[2]

        # Yaw变换（简化：保持当前yaw）
        ned_yaw = 0.0
        ned_yaw_rate = 0.0

        self.mavlink_conn.mav.set_position_target_local_ned_send(
            0,  # time_boot_ms
            self.env_id + 1,  # target_system
            1,  # target_component
            mavutil.mavlink.MAV_FRAME_LOCAL_NED,
            0x0000,  # type_mask (Full PVA)
            ned_x, ned_y, ned_z,
            ned_vx, ned_vy, ned_vz,
            ned_ax, ned_ay, ned_az,
            ned_yaw, ned_yaw_rate
        )

    def _get_observation(self) -> Dict:
        """获取当前观测"""
        # 通过HTTP API获取位姿
        pose_data = self._http_get_pose()

        if pose_data:
            self.current_state["position"] = np.array(pose_data.get("position", [0, 0, 0]))
            self.current_state["velocity"] = np.array(pose_data.get("velocity", [0, 0, 0]))
            self.current_state["acceleration"] = np.array(pose_data.get("acceleration", [0, 0, 0]))
            self.current_state["attitude"] = np.array(pose_data.get("attitude", [0, 0, 0]))
            self.current_state["timestamp"] = pose_data.get("timestamp", 0.0)

        # 通过HTTP API获取图像
        image_data = self._http_get_image()

        state = np.concatenate([
            self.current_state["position"],
            self.current_state["velocity"],
            self.current_state["acceleration"],
            self.current_state["attitude"]
        ])

        return {
            "image": image_data.get("rgb", Image.new('RGB', (600, 600), 'gray')),
            "depth": image_data.get("depth", Image.new('L', (600, 600), 'gray')),
            "state": state,
            "position": self.current_state["position"],
            "velocity": self.current_state["velocity"],
            "attitude": self.current_state["attitude"]
        }

    def _takeoff_to_position(self, target_pos: np.ndarray):
        """起飞到指定位置"""
        # 通过HTTP API发送起飞命令
        import urllib.request
        import json

        url = f"{self.http_base}/uav/{self.env_id}/takeoff"
        payload = {
            "position": target_pos.tolist(),
            "yaw_deg": 0.0
        }

        data = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        req = urllib.request.Request(url, data=data, method="POST", headers=headers)

        try:
            with urllib.request.urlopen(req, timeout=30.0) as resp:
                result = json.loads(resp.read())
                print(f"[PymavlinkControl] Takeoff result: {result}")
        except Exception as e:
            print(f"[PymavlinkControl] Takeoff failed: {e}")

    def _http_px4_recover(self):
        """通过HTTP API恢复PX4"""
        import urllib.request
        import json

        url = f"{self.http_base}/uav/{self.env_id}/px4/recover"
        req = urllib.request.Request(url, data=b'{}', method="POST",
                                     headers={"Content-Type": "application/json"})

        try:
            with urllib.request.urlopen(req, timeout=120.0) as resp:
                result = json.loads(resp.read())
                print(f"[PymavlinkControl] PX4 recover: {result}")
        except Exception as e:
            print(f"[PymavlinkControl] PX4 recover failed: {e}")

    def _http_get_pose(self) -> Optional[Dict]:
        """通过HTTP API获取位姿"""
        import urllib.request
        import json

        url = f"{self.http_base}/uav/{self.env_id}/pose"
        try:
            with urllib.request.urlopen(url, timeout=0.5) as resp:
                return json.loads(resp.read())
        except:
            return None

    def _http_get_image(self) -> Dict:
        """通过HTTP API获取图像"""
        import urllib.request
        import json
        import base64
        from io import BytesIO

        url = f"{self.http_base}/uav/{self.env_id}/image"
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                data = json.loads(resp.read())

                # 解码base64图像
                rgb_b64 = data.get("rgb")
                depth_b64 = data.get("depth")

                rgb_image = None
                depth_image = None

                if rgb_b64:
                    rgb_bytes = base64.b64decode(rgb_b64)
                    rgb_image = Image.open(BytesIO(rgb_bytes))

                if depth_b64:
                    depth_bytes = base64.b64decode(depth_b64)
                    depth_image = Image.open(BytesIO(depth_bytes))

                return {"rgb": rgb_image, "depth": depth_image}
        except:
            return {}

    def get_state(self) -> Dict:
        """获取当前状态"""
        return self.current_state.copy()

    def close(self):
        """关闭环境"""
        self.control_running = False
        if self.control_thread:
            self.control_thread.join(timeout=1.0)

        if self.mavlink_conn:
            self.mavlink_conn.close()

        self.is_initialized = False
        print(f"[PymavlinkControl] Env {self.env_id} closed")

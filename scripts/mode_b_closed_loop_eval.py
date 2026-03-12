#!/usr/bin/env python3
"""
Mode B闭环评估 - 基于PegasusSimulator-5.1控制逻辑
Closed-Loop Evaluation using PegasusSimulator HTTP API and PX4 MAVLink

参考: ~/PegasusSimulator-5.1/examples/simple_trajectory_collector.py
"""

import sys
import os

# CRITICAL: Set HF_HUB_OFFLINE=1 BEFORE any imports that could trigger transformers
# This prevents tokenizer's _patch_mistral_regex from calling model_info() which requires network
os.environ['HF_HUB_OFFLINE'] = '1'

import time
import json
import math
import urllib.request
import urllib.error
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import torch
from PIL import Image

# Add project root
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from starVLA.evaluation import ModelInference, EvaluationMetrics

# ============================================================================
# HTTP工具函数 (照搬PegasusSimulator-5.1)
# ============================================================================

def convert_numpy_to_python(obj):
    """递归转换numpy类型为Python原生类型，用于JSON序列化"""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, dict):
        return {key: convert_numpy_to_python(value) for key, value in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_numpy_to_python(item) for item in obj]
    else:
        return obj

def ts_log(prefix: str, msg: str, level: str = "INFO"):
    """带时间戳的日志"""
    now = time.time()
    ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now))
    msec = int((now - int(now)) * 1000)
    print(f"[{ts}.{msec:03d}] [{level}] {prefix} {msg}", flush=True)


def _http_json(method: str, url: str, payload: Optional[Dict] = None,
               timeout: float = 30.0) -> Tuple[int, Dict]:
    """HTTP JSON请求 (照搬原版)"""
    if payload is not None:
        data = json.dumps(convert_numpy_to_python(payload)).encode("utf-8")
        headers = {"Content-Type": "application/json"}
    else:
        data = None
        headers = {}

    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read()
            return resp.getcode(), json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        return e.code, {"error": str(e)}
    except Exception as e:
        return 500, {"error": str(e)}


def _fetch_pose_only(image_base: str, uav_id: int, timeout: float = 0.5) -> Optional[Dict]:
    """获取位姿 (照搬原版)"""
    code, data = _http_json("GET", f"{image_base}/uav/{uav_id}/pose", timeout=timeout)
    if code == 200:
        return data
    return None


def _fetch_image(image_base: str, uav_id: int, timeout: float = 2.0) -> Optional[Image.Image]:
    """从HTTP API获取相机图像"""
    import base64
    import io

    try:
        code, data = _http_json("GET", f"{image_base}/uav/{uav_id}/image", timeout=timeout)
        if code == 200 and isinstance(data, dict) and "data" in data:
            # 解码base64图像
            img_b64 = data["data"]
            img_bytes = base64.b64decode(img_b64)
            img = Image.open(io.BytesIO(img_bytes))
            return img
        return None
    except Exception as e:
        ts_log(f"[UAV{uav_id}]", f"Failed to fetch image: {e}", "WARN")
        return None


def _check_http_gateway(image_base: str, max_retries: int = 300) -> bool:
    """检查HTTP网关是否可用 (照搬auto_collect_10k.sh逻辑)"""
    ts_log("[HTTP]", f"Waiting for HTTP service ready (max {max_retries}s)...")

    for i in range(1, max_retries + 1):
        try:
            code, data = _http_json("GET", f"{image_base}/health", timeout=1.0)
            if code == 200:
                ts_log("[HTTP]", f"HTTP service ready ({i}s)")
                return True
        except Exception:
            pass

        if i % 30 == 0:
            ts_log("[HTTP]", f"[{i}s] Still waiting...")

        time.sleep(1)

    ts_log("[HTTP]", "HTTP service timeout", "ERROR")
    return False


def _check_px4_ready(image_base: str, uav_id: int, timeout: float = 180.0) -> bool:
    """检查PX4是否ready (照搬auto_collect_10k.sh逻辑)"""
    ts_log(f"[UAV{uav_id}]", f"Waiting for PX4 ready (max {timeout}s)...")

    # 先等待10秒让PX4启动
    time.sleep(10)

    start_time = time.time()
    for i in range(1, int(timeout) + 1):
        try:
            code, obj = _http_json("GET", f"{image_base}/uav/{uav_id}/px4/ready", timeout=2.0)
            # 检查JSON中的ready字段
            if 200 <= code < 300 and isinstance(obj, dict):
                if obj.get("ready") is True or obj.get("ready") == "true":
                    ts_log(f"[UAV{uav_id}]", f"PX4 ready! ({i}s)")
                    # 额外等待2秒让EKF稳定
                    time.sleep(2.0)
                    return True
        except Exception:
            pass

        if i % 20 == 0:
            ts_log(f"[UAV{uav_id}]", f"[{i}s] Still waiting for PX4...")

        time.sleep(1.0)

    ts_log(f"[UAV{uav_id}]", f"PX4 ready timeout after {timeout}s", "ERROR")
    return False


def _sim_px4_recover(image_base: str, uav_id: int, timeout: float = 120.0) -> bool:
    """通过仿真端HTTP接口恢复PX4 (照搬原版)"""
    url = f"{image_base}/uav/{uav_id}/px4/recover"
    ts_log(f"[UAV{uav_id}]", f"Calling PX4 recover: {url}")
    code, obj = _http_json("POST", url, payload={}, timeout=timeout)

    if 200 <= code < 300 and isinstance(obj, dict) and obj.get("status") == "success":
        ts_log(f"[UAV{uav_id}]", f"PX4 recover success: ready={obj.get('ready')}")
        return True

    ts_log(f"[UAV{uav_id}]", f"PX4 recover failed: code={code} resp={obj}", "WARN")
    return False


# ============================================================================
# MAVLink控制器 (照搬PegasusSimulator-5.1)
# ============================================================================

class MavlinkSetpointSender:
    """MAVLink UDP Setpoint发送器"""

    def __init__(self, uav_id: int):
        self.uav_id = uav_id
        self.px4_port = 14580 + uav_id
        self._conn = None

    def connect(self) -> bool:
        """连接到PX4"""
        try:
            from pymavlink import mavutil
            conn_str = f"udpout:127.0.0.1:{self.px4_port}"
            self._conn = mavutil.mavlink_connection(conn_str, source_system=255)
            ts_log(f"[UAV{self.uav_id}]", f"MAVLink connected to {conn_str}")
            return True
        except Exception as e:
            ts_log(f"[UAV{self.uav_id}]", f"MAVLink connection failed: {e}", "ERROR")
            return False

    def send_pva(self, x, y, z, vx, vy, vz, ax, ay, az, yaw_rad, yaw_rate_rad):
        """发送PVA setpoint (照搬原版坐标变换)"""
        if not self._conn:
            return

        from pymavlink import mavutil

        # ENU -> NED 坐标变换
        ned_x = y
        ned_y = x
        ned_z = -z
        ned_vx = vy
        ned_vy = vx
        ned_vz = -vz
        ned_ax = ay
        ned_ay = ax
        ned_az = -az

        # Yaw变换: ENU -> NED
        ned_yaw = 0.5 * math.pi - yaw_rad + math.pi
        ned_yaw = (ned_yaw + math.pi) % (2 * math.pi) - math.pi
        ned_yaw_rate = -yaw_rate_rad

        self._conn.mav.set_position_target_local_ned_send(
            0, self.uav_id + 1, 1,
            mavutil.mavlink.MAV_FRAME_LOCAL_NED,
            0x0000,  # Full PVA
            ned_x, ned_y, ned_z,
            ned_vx, ned_vy, ned_vz,
            ned_ax, ned_ay, ned_az,
            ned_yaw, ned_yaw_rate
        )


# ============================================================================
# 闭环评估器
# ============================================================================

class ClosedLoopEvaluator:
    """Mode B闭环评估器"""

    def __init__(self, checkpoint_path: str, image_base: str = "http://127.0.0.1:8081",
                 uav_id: int = 0):
        self.checkpoint_path = checkpoint_path
        self.image_base = image_base
        self.uav_id = uav_id

        # 加载模型
        self.model_inf = None
        self.mavlink_sender = None
        self.metrics = EvaluationMetrics()

    def initialize(self) -> bool:
        """初始化评估器"""
        ts_log("[Evaluator]", "Initializing...")

        # 1. 检查HTTP网关
        if not _check_http_gateway(self.image_base):
            ts_log("[Evaluator]", "HTTP gateway not available", "ERROR")
            return False

        # 2. 加载模型
        ts_log("[Evaluator]", f"Loading model: {self.checkpoint_path}")
        try:
            self.model_inf = ModelInference(
                checkpoint_path=self.checkpoint_path,
                device="cuda:0" if torch.cuda.is_available() else "cpu"
            )
            ts_log("[Evaluator]", "Model loaded successfully")
        except Exception as e:
            ts_log("[Evaluator]", f"Model loading failed: {e}", "ERROR")
            return False

        # 3. 恢复PX4
        if not _sim_px4_recover(self.image_base, self.uav_id):
            ts_log("[Evaluator]", "PX4 recover failed", "ERROR")
            return False

        # 4. 等待PX4 ready
        if not _check_px4_ready(self.image_base, self.uav_id, timeout=60.0):
            ts_log("[Evaluator]", "PX4 not ready", "ERROR")
            return False

        # 5. 连接MAVLink
        self.mavlink_sender = MavlinkSetpointSender(self.uav_id)
        if not self.mavlink_sender.connect():
            ts_log("[Evaluator]", "MAVLink connection failed", "ERROR")
            return False

        ts_log("[Evaluator]", "Initialization complete")
        return True

    def evaluate_task(self, task: Dict, max_steps: int = 50) -> Dict:
        """
        评估单个任务 - 使用正确的起飞流程

        Args:
            task: {
                "initial_position": [x, y, z],
                "target_position": [x, y, z],
                "instruction": str
            }
            max_steps: 最大控制步数
        """
        ts_log(f"[Task]", f"Instruction: {task['instruction']}")

        initial_pos = np.array(task["initial_position"])
        target_pos = np.array(task["target_position"])
        instruction = task["instruction"]

        ts_log(f"[Task]", f"Initial pos: ({initial_pos[0]:.2f},{initial_pos[1]:.2f},{initial_pos[2]:.2f})")
        ts_log(f"[Task]", f"Target pos: ({target_pos[0]:.2f},{target_pos[1]:.2f},{target_pos[2]:.2f})")

        try:
            # ========== Step 0: Kill PX4 + 清理锁文件 ==========
            ts_log(f"[Task]", "Step 0: Killing PX4 and cleaning up...")
            code, resp = _http_json("POST", f"{self.image_base}/uav/{self.uav_id}/px4/kill", payload={}, timeout=30.0)
            if code == 200:
                ts_log(f"[Task]", f"PX4 killed: {resp.get('message', 'success')}")
            else:
                ts_log(f"[Task]", f"PX4 kill failed: code={code}", "WARN")

            time.sleep(0.5)

            # ========== Step 1: Teleport to GROUND level ==========
            GROUND_Z = 0.06
            TARGET_ALT = initial_pos[2]
            ALT_TOLERANCE = 0.15

            teleport_pos = [initial_pos[0], initial_pos[1], GROUND_Z]
            ts_log(f"[Task]", f"Step 1: Teleporting to ground ({teleport_pos[0]:.2f},{teleport_pos[1]:.2f},{teleport_pos[2]:.2f})...")

            # Teleport
            reset_url = f"{self.image_base}/uav/{self.uav_id}/reset"
            reset_payload = json.dumps(convert_numpy_to_python({"position": teleport_pos, "yaw_deg": 0.0})).encode('utf-8')
            req = urllib.request.Request(reset_url, data=reset_payload, headers={'Content-Type': 'application/json'}, method='POST')
            with urllib.request.urlopen(req, timeout=10.0) as resp:
                reset_result = json.loads(resp.read().decode('utf-8'))
                ts_log(f"[Task]", f"Teleport result: {reset_result.get('status', 'unknown')}")

            # Verify teleport (only check XY, Z will be at ground)
            time.sleep(0.5)
            MAX_TELEPORT_RETRIES = 5
            TELEPORT_TOLERANCE = 0.5

            for attempt in range(MAX_TELEPORT_RETRIES):
                pose = _fetch_pose_only(self.image_base, self.uav_id, timeout=5.0) or {}
                current_pos = pose.get("position") or [0, 0, 0]
                xy_dist = math.sqrt((current_pos[0] - teleport_pos[0])**2 + (current_pos[1] - teleport_pos[1])**2)

                if xy_dist < TELEPORT_TOLERANCE:
                    ts_log(f"[Task]", f"Teleport verified: pos=({current_pos[0]:.2f},{current_pos[1]:.2f},{current_pos[2]:.2f}), xy_dist={xy_dist:.3f}m")
                    break
                else:
                    ts_log(f"[Task]", f"Teleport retry {attempt+1}/{MAX_TELEPORT_RETRIES}, xy_dist={xy_dist:.2f}m")
                    req = urllib.request.Request(reset_url, data=reset_payload, headers={'Content-Type': 'application/json'}, method='POST')
                    with urllib.request.urlopen(req, timeout=10.0) as resp:
                        pass
                    time.sleep(1.0)

            # Get final position after teleport
            pose = _fetch_pose_only(self.image_base, self.uav_id, timeout=5.0) or {}
            current_pos = np.array(pose.get("position") or teleport_pos)
            ts_log(f"[Task]", f"Teleport complete: pos=({current_pos[0]:.2f},{current_pos[1]:.2f},{current_pos[2]:.2f})")

            # ========== Step 2: Wait for physics to settle ==========
            ts_log(f"[Task]", "Step 2: Waiting 2s for physics to settle...")
            time.sleep(2.0)

            # ========== Step 3: Start PX4 ==========
            ts_log(f"[Task]", "Step 3: Starting PX4...")

            # Rebuild temp dir to clear EKF state
            code, resp = _http_json("POST", f"{self.image_base}/uav/{self.uav_id}/px4/rebuild_temp", payload={}, timeout=10.0)
            if code == 200:
                ts_log(f"[Task]", f"PX4 temp dir rebuilt: {resp.get('message', 'success')}")

            # Start PX4
            px4_start_success = False
            for attempt in range(3):
                code, resp = _http_json("POST", f"{self.image_base}/uav/{self.uav_id}/px4/start", payload={}, timeout=30.0)
                if code == 200:
                    ts_log(f"[Task]", f"PX4 started: {resp.get('message', 'success')}")
                    px4_start_success = True
                    break
                else:
                    ts_log(f"[Task]", f"PX4 start failed (attempt {attempt+1}/3): code={code}", "WARN")
                    time.sleep(2.0)

            if not px4_start_success:
                return {"success": False, "error": "PX4 start failed"}

            # Wait for PX4 ready
            ts_log(f"[Task]", "Step 4: Waiting for PX4 ready...")
            px4_ready_timeout = 60.0
            px4_ready_start = time.time()
            px4_ready = False
            while time.time() - px4_ready_start < px4_ready_timeout:
                try:
                    code, obj = _http_json("GET", f"{self.image_base}/uav/{self.uav_id}/px4/ready", timeout=5.0)
                    if 200 <= code < 300 and isinstance(obj, dict) and obj.get("ready") is True:
                        ts_log(f"[Task]", "PX4 ready!")
                        px4_ready = True
                        break
                except Exception as e:
                    pass
                time.sleep(1.0)

            if not px4_ready:
                return {"success": False, "error": "PX4 ready timeout"}

            # Extra wait for EKF stabilization
            time.sleep(2.0)

            # Set EKF origin
            code, resp = _http_json("POST", f"{self.image_base}/uav/{self.uav_id}/px4/set_ekf_origin", payload={}, timeout=10.0)
            if code == 200:
                ts_log(f"[Task]", f"EKF origin set: {resp.get('message', 'success')}")

            # Calculate position offset (teleport error)
            pose = _fetch_pose_only(self.image_base, self.uav_id, timeout=5.0) or {}
            current_pos = np.array(pose.get("position") or [0, 0, 0])
            position_offset = [
                current_pos[0] - initial_pos[0],
                current_pos[1] - initial_pos[1],
                0.0
            ]

            ts_log(f"[Task]", f"Position offset: ({position_offset[0]:.3f},{position_offset[1]:.3f})")

            # Takeoff target (relative coordinates)
            takeoff_target = [position_offset[0], position_offset[1], TARGET_ALT]

            # ========== Step 5: Takeoff sequence ==========
            current_alt = current_pos[2]
            ts_log(f"[Task]", f"Current altitude: {current_alt:.2f}m, target: {TARGET_ALT:.2f}m")

            if current_alt < TARGET_ALT - ALT_TOLERANCE:
                ts_log(f"[Task]", "Step 5: Starting takeoff sequence...")

                # Connect MAVLink
                from pymavlink import mavutil
                px4_send_port = 14580 + self.uav_id
                send_conn_str = f"udpout:127.0.0.1:{px4_send_port}"
                mav_send = mavutil.mavlink_connection(send_conn_str, source_system=255)
                mav_send.target_system = self.uav_id + 1
                mav_send.target_component = 1
                ts_log(f"[Task]", f"MAVLink connected: {send_conn_str}")

                # ENU -> NED transformation
                ned_x = takeoff_target[1]
                ned_y = takeoff_target[0]
                ned_z = -takeoff_target[2]
                ned_yaw = 0.5 * math.pi
                ned_yaw = (ned_yaw + math.pi) % (2 * math.pi) - math.pi

                def send_setpoint():
                    mav_send.mav.set_position_target_local_ned_send(
                        0, self.uav_id + 1, 1,
                        mavutil.mavlink.MAV_FRAME_LOCAL_NED,
                        0x0DF8,  # Position only
                        ned_x, ned_y, ned_z,
                        0, 0, 0, 0, 0, 0,
                        ned_yaw, 0
                    )

                # 5.1: Send pre-ARM setpoints (30x, ~1.5s)
                ts_log(f"[Task]", "Sending pre-ARM setpoints (30x)...")
                for _ in range(30):
                    send_setpoint()
                    time.sleep(0.05)

                # 5.2: ARM via controller HTTP API
                ts_log(f"[Task]", "Arming via controller HTTP API...")
                control_base = f"http://127.0.0.1:{5009 + self.uav_id}"
                arm_success = False
                for attempt in range(15):
                    try:
                        arm_cmd = {"cmd": "arm"}
                        code, resp = _http_json("POST", f"{control_base}/command", payload=arm_cmd, timeout=5.0)
                    except Exception as e:
                        pass

                    # Continue sending setpoints
                    for _ in range(20):
                        send_setpoint()
                        time.sleep(0.05)

                    # Check ARM status
                    try:
                        status_cmd = {"cmd": "get_status"}
                        code, resp = _http_json("POST", f"{control_base}/command", payload=status_cmd, timeout=2.0)
                        armed = resp.get('status', {}).get('armed')
                        if code == 200 and armed:
                            arm_success = True
                            ts_log(f"[Task]", f"Armed confirmed! (attempt {attempt+1})")
                            break
                    except Exception as e:
                        pass

                if not arm_success:
                    return {"success": False, "error": "ARM failed"}

                # 5.3: Send post-ARM setpoints (60x, ~3s)
                ts_log(f"[Task]", "Sending post-ARM setpoints (60x)...")
                for _ in range(60):
                    send_setpoint()
                    time.sleep(0.05)

                # 5.4: Set OFFBOARD mode
                ts_log(f"[Task]", "Setting OFFBOARD mode...")
                offboard_success = False
                for attempt in range(10):
                    try:
                        mode_cmd = {"cmd": "set_mode", "mode": "OFFBOARD"}
                        code, resp = _http_json("POST", f"{control_base}/command", payload=mode_cmd, timeout=5.0)
                    except Exception as e:
                        pass

                    # Continue sending setpoints
                    for _ in range(20):
                        send_setpoint()
                        time.sleep(0.05)

                    # Check mode status
                    try:
                        status_cmd = {"cmd": "get_status"}
                        code, resp = _http_json("POST", f"{control_base}/command", payload=status_cmd, timeout=2.0)
                        mode = resp.get("status", {}).get("mode", "")
                        if code == 200 and "OFFBOARD" in mode.upper():
                            offboard_success = True
                            ts_log(f"[Task]", f"OFFBOARD confirmed! (attempt {attempt+1})")
                            break
                    except Exception as e:
                        pass

                if not offboard_success:
                    return {"success": False, "error": "OFFBOARD failed"}

                # 5.5: Climb to target altitude
                ts_log(f"[Task]", f"Climbing to {TARGET_ALT:.1f}m...")
                takeoff_start = time.time()
                reached_altitude = False
                last_log_time = 0

                while time.time() - takeoff_start < 45.0:
                    send_setpoint()

                    now = time.time()
                    if now - last_log_time >= 0.5:
                        try:
                            pose = _fetch_pose_only(self.image_base, self.uav_id) or {}
                            current_alt = (pose.get("position") or [0, 0, 0])[2]
                            ts_log(f"[Task]", f"Climbing: {current_alt:.2f}m / {TARGET_ALT:.2f}m")
                            if current_alt >= TARGET_ALT - ALT_TOLERANCE:
                                reached_altitude = True
                                ts_log(f"[Task]", "Target altitude reached!")
                                break
                        except Exception as e:
                            pass
                        last_log_time = now

                    time.sleep(0.02)

                if not reached_altitude:
                    return {"success": False, "error": "Takeoff altitude not reached"}

                # 5.6: Stabilize
                ts_log(f"[Task]", "Stabilizing...")
                for _ in range(25):
                    send_setpoint()
                    time.sleep(0.02)

                ts_log(f"[Task]", "Takeoff complete!")

            # ========== Step 6: Closed-loop control ==========
            ts_log(f"[Task]", "Step 6: Starting closed-loop control...")

            # Get current position after takeoff
            pose = _fetch_pose_only(self.image_base, self.uav_id, timeout=5.0) or {}
            current_pos = np.array(pose.get("position", [0, 0, 0]))
            current_vel = np.array(pose.get("velocity", [0, 0, 0]))
            current_acc = np.array(pose.get("acceleration", [0, 0, 0]))

            # Set trajectory origin for local frame
            trajectory_origin = current_pos.copy()

            trajectory = [current_pos.copy()]
            success = False
            control_dt = 0.2

            for step in range(max_steps):
                # Fetch camera image
                current_image = _fetch_image(self.image_base, self.uav_id, timeout=1.0)
                if current_image is None:
                    ts_log(f"[Task]", f"Failed to fetch image at step {step}, using fallback", "WARN")
                    current_image = Image.new('RGB', (600, 600), color=(128, 128, 128))

                # Convert to local frame
                local_pos = current_pos - trajectory_origin
                current_state = np.concatenate([local_pos, current_vel, current_acc])

                # Model inference
                try:
                    pred_action = self.model_inf.predict(
                        image=current_image,
                        instruction=instruction,
                        state=current_state.reshape(1, -1),
                        return_numpy=True
                    )

                    if len(pred_action.shape) == 2:
                        next_action = pred_action[0]
                    else:
                        next_action = pred_action

                    # Extract PVA (delta position)
                    pred_pos_delta = next_action[:3]
                    pred_vel = next_action[3:6] if len(next_action) >= 6 else np.zeros(3)
                    pred_acc = next_action[6:9] if len(next_action) >= 9 else np.zeros(3)

                    if step < 5:
                        ts_log(f"[Task]", f"Step {step}: delta=[{pred_pos_delta[0]:.4f},{pred_pos_delta[1]:.4f},{pred_pos_delta[2]:.4f}]")

                    # Convert to absolute position
                    pred_pos_absolute = current_pos + pred_pos_delta

                    # Send MAVLink setpoint
                    self.mavlink_sender.send_pva(
                        pred_pos_absolute[0], pred_pos_absolute[1], pred_pos_absolute[2],
                        pred_vel[0], pred_vel[1], pred_vel[2],
                        pred_acc[0], pred_acc[1], pred_acc[2],
                        0.0, 0.0
                    )

                    time.sleep(control_dt)

                    # Get new state
                    pose = _fetch_pose_only(self.image_base, self.uav_id)
                    if pose:
                        current_pos = np.array(pose.get("position", current_pos))
                        current_vel = np.array(pose.get("velocity", current_vel))
                        current_acc = np.array(pose.get("acceleration", current_acc))

                    trajectory.append(current_pos.copy())

                    # Check if target reached
                    distance = np.linalg.norm(current_pos - target_pos)
                    if distance < 0.5:
                        success = True
                        ts_log(f"[Task]", f"Success at step {step+1}, distance={distance:.3f}m")
                        break

                except Exception as e:
                    ts_log(f"[Task]", f"Control step {step} failed: {e}", "ERROR")
                    break

            final_distance = np.linalg.norm(current_pos - target_pos)

            return {
                "success": success,
                "steps": step + 1,
                "final_distance": float(final_distance),
                "trajectory": [pos.tolist() if isinstance(pos, np.ndarray) else pos for pos in trajectory]
            }

        except Exception as e:
            import traceback
            ts_log(f"[Task]", f"Task failed: {e}\n{traceback.format_exc()}", "ERROR")
            return {"success": False, "error": str(e)}


# ============================================================================
# 主函数
# ============================================================================

def main():
    """评估4个模型的闭环控制性能"""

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

    # 测试任务
    tasks = [
        {
            "initial_position": [0, 0, 1],
            "target_position": [5, 0, 1],
            "instruction": "Fly forward 5 meters"
        },
        {
            "initial_position": [0, 0, 1],
            "target_position": [0, 5, 1],
            "instruction": "Fly left 5 meters"
        },
        {
            "initial_position": [0, 0, 1],
            "target_position": [3, 3, 1],
            "instruction": "Fly diagonally to the target"
        }
    ]

    all_results = []

    for model in models:
        ts_log("[Main]", f"\n{'='*80}")
        ts_log("[Main]", f"Evaluating model: {model['name']}")
        ts_log("[Main]", f"{'='*80}\n")

        try:
            evaluator = ClosedLoopEvaluator(
                checkpoint_path=model["path"],
                image_base="http://127.0.0.1:8081",
                uav_id=0
            )

            if not evaluator.initialize():
                ts_log("[Main]", f"Evaluator initialization failed for {model['name']}", "ERROR")
                continue

            model_results = []
            for i, task in enumerate(tasks):
                ts_log("[Main]", f"\nTask {i+1}/{len(tasks)}")
                result = evaluator.evaluate_task(task, max_steps=50)
                model_results.append(result)

            # 统计结果
            successful = [r for r in model_results if r.get("success")]
            success_rate = len(successful) / len(model_results) if model_results else 0.0
            avg_steps = np.mean([r["steps"] for r in successful]) if successful else 0.0
            avg_final_distance = np.mean([r["final_distance"] for r in model_results])

            summary = {
                "model_name": model["name"],
                "success_rate": success_rate,
                "avg_steps": avg_steps,
                "avg_final_distance": avg_final_distance,
                "total_tasks": len(model_results),
                "successful_tasks": len(successful),
                "results": model_results
            }

            all_results.append(summary)

            ts_log("[Main]", f"\nModel {model['name']} Summary:")
            ts_log("[Main]", f"  Success Rate: {success_rate:.2%}")
            ts_log("[Main]", f"  Avg Steps: {avg_steps:.1f}")
            ts_log("[Main]", f"  Avg Final Distance: {avg_final_distance:.3f}m")

        except Exception as e:
            ts_log("[Main]", f"Model {model['name']} evaluation failed: {e}", "ERROR")
            import traceback
            traceback.print_exc()

    # 保存结果
    output_dir = Path("outputs/mode_b_evaluation")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "closed_loop_results.json"
    with open(output_file, 'w') as f:
        json.dump(convert_numpy_to_python(all_results), f, indent=2)

    ts_log("[Main]", f"\n✓ Results saved to: {output_file}")

    # 打印对比表格
    print(f"\n{'='*80}")
    print("Mode B闭环控制性能对比")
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

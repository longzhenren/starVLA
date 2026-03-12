#!/usr/bin/env python3
"""
Mode B闭环评估 - 对齐UAV-Flow-Eval
Closed-Loop Evaluation - Aligned with UAV-Flow-Eval

对齐内容 (Alignments):
1. Metrics: nDTW (Normalized Dynamic Time Warping)
2. Communication: HTTP POST with JSON (optional deployment mode)
3. Trajectory logging: UAV-Flow-Eval format

保持不变 (Unchanged):
- Data loader (current UAV dataset)
- Coordinate system (local frame)
- Control implementation (MAVLink PVA)
- Flight logic (PX4 SITL)

参考: ~/PegasusSimulator-5.1/examples/simple_trajectory_collector.py
参考: ~/UAV-Flow-Eval/batch_run_act_all.py, metric.py
"""

import sys
import os

# CRITICAL: Set HF_HUB_OFFLINE=1 BEFORE any imports that could trigger transformers
# This prevents tokenizer's _patch_mistral_regex from calling model_info() which requires network
os.environ['HF_HUB_OFFLINE'] = '1'

import time
import json
import math
import base64
import io
import urllib.request
import urllib.error
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
import torch
from PIL import Image
from scipy.spatial.distance import cdist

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


# ============================================================================
# UAV-Flow-Eval Aligned Metrics (nDTW)
# ============================================================================

def dtw_distance(vecs1: List[np.ndarray], vecs2: List[np.ndarray]) -> Optional[float]:
    """Compute DTW (Dynamic Time Warping) distance between two sequences.

    Aligned with UAV-Flow-Eval metric.py:dtw_distance()

    Args:
        vecs1: Sequence of vectors (list of np.ndarray) for path 1
        vecs2: Sequence of vectors (list of np.ndarray) for path 2

    Returns:
        DTW distance as float, or None if either sequence is empty
    """
    if len(vecs1) == 0 or len(vecs2) == 0:
        return None
    dist_matrix = cdist(vecs1, vecs2, metric='euclidean')
    n, m = dist_matrix.shape
    dtw = np.full((n+1, m+1), np.inf)
    dtw[0, 0] = 0
    for i in range(1, n+1):
        for j in range(1, m+1):
            cost = dist_matrix[i-1, j-1]
            dtw[i, j] = cost + min(dtw[i-1, j], dtw[i, j-1], dtw[i-1, j-1])
    return dtw[n, m]


def path_length(points: List[np.ndarray]) -> float:
    """Compute the polyline length for a sequence of points.

    Aligned with UAV-Flow-Eval metric.py:path_length()

    Args:
        points: List of np.ndarray points

    Returns:
        Total Euclidean length as float
    """
    if len(points) < 2:
        return 0
    length = 0
    for i in range(1, len(points)):
        length += np.linalg.norm(points[i] - points[i-1])
    return length


def ndtw(dtw_dist: Optional[float], gt_len: float, eta: float = 1) -> Optional[float]:
    """Compute normalized DTW (nDTW) score.

    nDTW = exp(- DTW / (eta * L_gt))

    Aligned with UAV-Flow-Eval metric.py:ndtw()

    Args:
        dtw_dist: DTW distance value
        gt_len: Ground-truth path length
        eta: Normalization hyper-parameter (default 1)

    Returns:
        nDTW score in [0,1], or None if inputs are invalid
    """
    if dtw_dist is None or gt_len == 0:
        return None
    return np.exp(-dtw_dist / (eta * gt_len))


def trajectory_to_state6d(trajectory: List[Dict], step: int = 5,
                          zero_pos: bool = False) -> List[np.ndarray]:
    """Convert trajectory to 6D state vectors for nDTW calculation.

    Format: [x, y, z, cos(roll), cos(yaw), cos(pitch)]

    Aligned with UAV-Flow-Eval metric.py:get_sampled_state6d_from_model_rule()

    Args:
        trajectory: List of trajectory points (dicts with 'state' key)
        step: Sampling stride over frames
        zero_pos: If True, set positions to zeros (for rotation-only tasks)

    Returns:
        List of np.ndarray vectors (length 6)
    """
    result = []
    for idx, item in enumerate(trajectory):
        if idx % step == 0:
            if zero_pos:
                pos = np.zeros(3)
            else:
                # Assume state format: [[x, y, z], [pitch, yaw, roll]]
                pos = np.array(item['state'][0]) / 100  # Convert cm to meters
            rot = np.array(item['state'][1])  # [pitch, yaw, roll]
            rot_cos = np.cos(np.deg2rad(rot))
            vec = np.concatenate([pos, rot_cos])
            result.append(vec)
    return result


# ============================================================================
# HTTP Inference Server Communication (Aligned with New Parquet Dataset Format)
# ============================================================================

def send_prediction_request(image: Image.Image, state: Dict[str, List[float]],
                           instruction: str, server_url: str) -> Optional[Dict[str, Any]]:
    """Send prediction request to HTTP inference server.

    使用新parquet数据集格式 (New Parquet Dataset Format):

    Request format:
    {
        "image": "base64_encoded_png",
        "state": {
            "pos": [x, y, z],
            "linvel": [vx, vy, vz],
            "linacc": [ax, ay, az]
        },
        "instruction": "instruction text"
    }

    Response format:
    {
        "action": [
            {
                "pos": [x, y, z],
                "linvel": [vx, vy, vz],
                "linacc": [ax, ay, az]
            },
            ...  # horizon steps
        ]
    }

    Args:
        image: PIL Image object, resized to 224x224
        state: Current state dict with keys: "pos", "linvel", "linacc"
        instruction: Text instruction
        server_url: Inference service /predict endpoint URL

    Returns:
        dict or None: Parsed JSON if successful, otherwise None on error
    """
    IMG_INPUT_SIZE = (224, 224)

    # Encode image to base64
    img_io = io.BytesIO()
    if image.size != IMG_INPUT_SIZE:
        image = image.resize(IMG_INPUT_SIZE)
    image.save(img_io, format='PNG')
    img_data = img_io.getvalue()
    img_base64 = base64.b64encode(img_data).decode('utf-8')

    # Build request payload with new parquet format
    payload = {
        'image': img_base64,
        'state': state,  # Dict with "pos", "linvel", "linacc" keys
        'instruction': instruction
    }

    headers = {'Content-Type': 'application/json'}

    try:
        import requests
        response = requests.post(
            server_url,
            data=json.dumps(payload),
            headers=headers,
            timeout=30,
        )
        response.raise_for_status()
        return response.json()
    except Exception as e:
        ts_log("[HTTP]", f"Request failed: {e}", "ERROR")
        return None


def state_pva_to_dict(pos: np.ndarray, vel: np.ndarray, acc: np.ndarray) -> Dict[str, List[float]]:
    """Convert PVA arrays to state dict for HTTP request.

    Args:
        pos: Position [x, y, z]
        vel: Velocity [vx, vy, vz]
        acc: Acceleration [ax, ay, az]

    Returns:
        State dict: {"pos": [...], "linvel": [...], "linacc": [...]}
    """
    return {
        "pos": pos.tolist() if isinstance(pos, np.ndarray) else list(pos),
        "linvel": vel.tolist() if isinstance(vel, np.ndarray) else list(vel),
        "linacc": acc.tolist() if isinstance(acc, np.ndarray) else list(acc)
    }


def action_dict_to_pva(action_dict: Dict[str, List[float]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert action dict from HTTP response to PVA arrays.

    Args:
        action_dict: Action dict with keys: "pos", "linvel", "linacc"

    Returns:
        Tuple of (pos, vel, acc) as numpy arrays
    """
    pos = np.array(action_dict.get("pos", [0, 0, 0]))
    vel = np.array(action_dict.get("linvel", [0, 0, 0]))
    acc = np.array(action_dict.get("linacc", [0, 0, 0]))
    return pos, vel, acc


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
# 仿真控制器 - 支持暂停/恢复（严格锁步）
# ============================================================================

class SimulationController:
    """仿真控制器 - 支持暂停/恢复/单步执行"""

    def __init__(self, image_base: str, uav_id: int):
        self.image_base = image_base
        self.uav_id = uav_id
        self.is_paused = False

    def pause(self) -> bool:
        """暂停仿真"""
        if self.is_paused:
            return True

        code, resp = _http_json("POST", f"{self.image_base}/simulation/pause", timeout=5.0)
        if code == 200:
            self.is_paused = True
            ts_log("[SimCtrl]", "Simulation PAUSED")
            return True
        else:
            ts_log("[SimCtrl]", f"Failed to pause simulation: {resp}", "WARN")
            return False

    def resume(self) -> bool:
        """恢复仿真"""
        if not self.is_paused:
            return True

        code, resp = _http_json("POST", f"{self.image_base}/simulation/resume", timeout=5.0)
        if code == 200:
            self.is_paused = False
            ts_log("[SimCtrl]", "Simulation RESUMED")
            return True
        else:
            ts_log("[SimCtrl]", f"Failed to resume simulation: {resp}", "WARN")
            return False

    def step(self, num_steps: int = 1) -> bool:
        """单步执行仿真（在暂停状态下）"""
        if not self.is_paused:
            ts_log("[SimCtrl]", "Cannot step: simulation not paused", "WARN")
            return False

        payload = {"steps": num_steps}
        code, resp = _http_json("POST", f"{self.image_base}/simulation/step", payload=payload, timeout=5.0)
        if code == 200:
            ts_log("[SimCtrl]", f"Stepped {num_steps} simulation steps")
            return True
        else:
            ts_log("[SimCtrl]", f"Failed to step simulation: {resp}", "WARN")
            return False


# ============================================================================
# 坐标系转换器 - 确保与训练时一致
# ============================================================================

class CoordinateTransformer:
    """坐标系转换器 - 与训练时LocalFrameTransformer完全一致

    注意: 只做平移变换，不做旋转变换 (align_heading=False)
    """

    def __init__(self, initial_pos: np.ndarray, initial_yaw: float = 0.0):
        """
        初始化坐标系转换器（与训练时一致：align_heading=False, preserve_z=False）

        Args:
            initial_pos: 初始位置（全局坐标系）
            initial_yaw: 初始偏航角（弧度）- 保留参数但不使用
        """
        self.initial_pos = initial_pos.copy()
        self.initial_yaw = initial_yaw  # 保留但不使用

        ts_log("[CoordTrans]", f"Initialized with origin: ({initial_pos[0]:.3f}, {initial_pos[1]:.3f}, {initial_pos[2]:.3f})")
        ts_log("[CoordTrans]", f"Initial yaw: {initial_yaw:.3f} rad ({math.degrees(initial_yaw):.1f} deg) - NOT USED")
        ts_log("[CoordTrans]", f"Using translation only (align_heading=False, preserve_z=False)")

    def global_to_local(self, global_pos: np.ndarray) -> np.ndarray:
        """
        全局坐标转局部坐标（与训练时一致）

        训练时变换：pos_local = pos_global - origin (只做平移，不做旋转)
        """
        return global_pos - self.initial_pos

    def local_to_global(self, local_pos: np.ndarray) -> np.ndarray:
        """
        局部坐标转全局坐标（逆变换）

        逆变换：pos_global = pos_local + origin
        """
        return local_pos + self.initial_pos

    def transform_velocity(self, vel_global: np.ndarray) -> np.ndarray:
        """
        速度坐标转换（与训练时一致）

        训练时变换：vel_local = vel_global (不做旋转)
        """
        return vel_global

    def transform_acceleration(self, acc_global: np.ndarray) -> np.ndarray:
        """
        加速度坐标转换（与训练时一致）

        训练时变换：acc_local = acc_global (不做旋转)
        """
        return acc_global

    def get_relative_target(self, global_target: np.ndarray) -> np.ndarray:
        """获取相对目标位置（局部坐标系）"""
        return self.global_to_local(global_target)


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
# 严格锁步闭环评估器
# ============================================================================

class LockstepEvaluator:
    """Mode B严格锁步闭环评估器 - 推理期间暂停仿真

    支持两种推理模式：
    1. Direct inference: 直接加载模型进行推理（本地测试）
    2. HTTP inference: 通过HTTP服务器进行推理（部署模式）
    """

    def __init__(self, checkpoint_path: Optional[str] = None,
                 server_url: Optional[str] = None,
                 image_base: str = "http://127.0.0.1:8081",
                 uav_id: int = 0, enable_lockstep: bool = True):
        self.checkpoint_path = checkpoint_path
        self.server_url = server_url
        self.image_base = image_base
        self.uav_id = uav_id
        self.enable_lockstep = enable_lockstep

        # 确定推理模式
        if checkpoint_path and server_url:
            ts_log("[Evaluator]", "Both checkpoint and server_url provided, using direct inference", "WARN")
            self.inference_mode = "direct"
        elif checkpoint_path:
            self.inference_mode = "direct"
        elif server_url:
            self.inference_mode = "http"
        else:
            raise ValueError("Must provide either checkpoint_path or server_url")

        ts_log("[Evaluator]", f"Inference mode: {self.inference_mode}")

        # 组件
        self.model_inf = None
        self.mavlink_sender = None
        self.sim_ctrl = SimulationController(image_base, uav_id)
        self.coord_trans = None
        self.metrics = EvaluationMetrics()

        # 统计
        self.total_inference_time = 0.0
        self.num_inferences = 0

    def initialize(self) -> bool:
        """初始化评估器"""
        ts_log("[Evaluator]", "Initializing...")

        # 1. 检查HTTP网关
        if not _check_http_gateway(self.image_base):
            ts_log("[Evaluator]", "HTTP gateway not available", "ERROR")
            return False

        # 2. 加载模型（仅在direct模式下）
        if self.inference_mode == "direct":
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
        else:
            # HTTP模式 - 不需要加载模型
            ts_log("[Evaluator]", f"Using HTTP inference server: {self.server_url}")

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

    def evaluate_task(self, task: Dict, max_steps: int = 50,
                     ground_truth_path: Optional[str] = None) -> Dict:
        """
        评估单个任务 - 使用正确的起飞流程

        Args:
            task: {
                "initial_position": [x, y, z],
                "target_position": [x, y, z],
                "instruction": str
            }
            max_steps: 最大控制步数
            ground_truth_path: 地面真值轨迹JSON文件路径（可选，用于计算nDTW）
        """
        ts_log(f"[Task]", f"Instruction: {task['instruction']}")

        initial_pos = np.array(task["initial_position"])
        target_pos = np.array(task["target_position"])
        instruction = task["instruction"]

        ts_log(f"[Task]", f"Initial pos: ({initial_pos[0]:.2f},{initial_pos[1]:.2f},{initial_pos[2]:.2f})")
        ts_log(f"[Task]", f"Target pos: ({target_pos[0]:.2f},{target_pos[1]:.2f},{target_pos[2]:.2f})")

        try:
            # ========== Step 0: Skip PX4 restart (keep PX4 running) ==========
            # NOTE: Restarting PX4 causes MAVLink port conflicts (port 4560 occupied by Isaac Sim)
            # Instead, we keep PX4 running and just reset UAV state
            ts_log(f"[Task]", "Step 0: Keeping PX4 running (no restart needed)...")
            time.sleep(0.5)

            # ========== Step 1: Teleport to GROUND level ==========
            GROUND_Z = 0.06
            TARGET_ALT = 1.0  # Fixed takeoff altitude (1m) - don't use initial_pos[2] which may be 0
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

            # ========== Step 3: Skip PX4 restart (keep PX4 running) ==========
            # NOTE: Restarting PX4 causes MAVLink port conflicts (port 4560 occupied by Isaac Sim)
            # PX4 is already running from initialization, no need to restart
            ts_log(f"[Task]", "Step 3: Skipping PX4 restart (PX4 already running)...")

            # ========== Step 4: Skip PX4 ready check (assume PX4 is ready) ==========
            # NOTE: Since we're not restarting PX4, it should already be ready from initialization
            ts_log(f"[Task]", "Step 4: Skipping PX4 ready check (PX4 already initialized)...")
            px4_ready = True  # Assume PX4 is ready since we didn't restart it

            # Extra wait for EKF stabilization
            time.sleep(2.0)

            # Set EKF origin
            code, resp = _http_json("POST", f"{self.image_base}/uav/{self.uav_id}/px4/set_ekf_origin", payload={}, timeout=10.0)
            if code == 200:
                ts_log(f"[Task]", f"EKF origin set: {resp.get('message', 'success')}")

            # Get current position
            pose = _fetch_pose_only(self.image_base, self.uav_id, timeout=5.0) or {}
            current_pos = np.array(pose.get("position") or [0, 0, 0])

            ts_log(f"[Task]", f"Current position: ({current_pos[0]:.3f}, {current_pos[1]:.3f}, {current_pos[2]:.3f})")
            ts_log(f"[Task]", f"Initial position: ({initial_pos[0]:.3f}, {initial_pos[1]:.3f}, {initial_pos[2]:.3f})")

            # ========== Step 5: Takeoff sequence with retry ==========
            current_alt = current_pos[2]
            ts_log(f"[Task]", f"Current altitude: {current_alt:.2f}m, target: {TARGET_ALT:.2f}m")

            if current_alt < TARGET_ALT - ALT_TOLERANCE:
                ts_log(f"[Task]", "Step 5: Starting takeoff sequence with retry mechanism...")

                # Connect MAVLink
                from pymavlink import mavutil
                px4_send_port = 14580 + self.uav_id
                send_conn_str = f"udpout:127.0.0.1:{px4_send_port}"
                mav_send = mavutil.mavlink_connection(send_conn_str, source_system=255)
                mav_send.target_system = self.uav_id + 1
                mav_send.target_component = 1
                ts_log(f"[Task]", f"MAVLink connected: {send_conn_str}")

                # Takeoff retry loop (max 3 attempts)
                MAX_TAKEOFF_ATTEMPTS = 3
                takeoff_success = False

                for takeoff_attempt in range(MAX_TAKEOFF_ATTEMPTS):
                    if takeoff_attempt > 0:
                        ts_log(f"[Task]", f"Takeoff attempt {takeoff_attempt + 1}/{MAX_TAKEOFF_ATTEMPTS}...")
                        # Reset UAV position before retry
                        code, resp = _http_json("POST", f"{self.image_base}/uav/{self.uav_id}/reset", payload={}, timeout=10.0)
                        time.sleep(2.0)
                        # Get updated position
                        pose = _fetch_pose_only(self.image_base, self.uav_id, timeout=5.0) or {}
                        current_pos = np.array(pose.get("position") or [0, 0, 0])
                        current_alt = current_pos[2]
                        ts_log(f"[Task]", f"Reset position: ({current_pos[0]:.3f}, {current_pos[1]:.3f}, {current_pos[2]:.3f})")

                    # Takeoff target: keep current XY, climb to TARGET_ALT
                    # Use current position directly (ENU frame)
                    takeoff_target_enu = [current_pos[0], current_pos[1], TARGET_ALT]

                    # ENU -> NED transformation
                    ned_x = takeoff_target_enu[1]
                    ned_y = takeoff_target_enu[0]
                    ned_z = -takeoff_target_enu[2]
                    ned_yaw = 0.5 * math.pi
                    ned_yaw = (ned_yaw + math.pi) % (2 * math.pi) - math.pi

                    ts_log(f"[Task]", f"Takeoff target (ENU): ({takeoff_target_enu[0]:.3f}, {takeoff_target_enu[1]:.3f}, {takeoff_target_enu[2]:.3f})")
                    ts_log(f"[Task]", f"Takeoff target (NED): ({ned_x:.3f}, {ned_y:.3f}, {ned_z:.3f})")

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
                        if takeoff_attempt < MAX_TAKEOFF_ATTEMPTS - 1:
                            ts_log(f"[Task]", f"ARM failed on attempt {takeoff_attempt + 1}, will retry...", "WARN")
                            continue
                        else:
                            return {"success": False, "error": "ARM failed after all takeoff attempts"}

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
                        if takeoff_attempt < MAX_TAKEOFF_ATTEMPTS - 1:
                            ts_log(f"[Task]", f"OFFBOARD failed on attempt {takeoff_attempt + 1}, will retry...", "WARN")
                            continue
                        else:
                            return {"success": False, "error": "OFFBOARD failed after all takeoff attempts"}

                    # 5.5: Climb to target altitude with timeout monitoring
                    ts_log(f"[Task]", f"Climbing to {TARGET_ALT:.1f}m...")
                    takeoff_start = time.time()
                    reached_altitude = False
                    last_log_time = 0
                    last_alt_check = 0
                    stall_start_time = None
                    last_altitude = 0

                    while time.time() - takeoff_start < 45.0:
                        send_setpoint()

                        now = time.time()
                        if now - last_log_time >= 0.5:
                            try:
                                pose = _fetch_pose_only(self.image_base, self.uav_id) or {}
                                current_alt = (pose.get("position") or [0, 0, 0])[2]
                                ts_log(f"[Task]", f"Climbing: {current_alt:.2f}m / {TARGET_ALT:.2f}m")

                                # Check if altitude reached
                                if current_alt >= TARGET_ALT - ALT_TOLERANCE:
                                    reached_altitude = True
                                    ts_log(f"[Task]", "Target altitude reached!")
                                    break

                                # Stall detection: if altitude hasn't changed significantly in 10 seconds
                                if now - last_alt_check >= 2.0:
                                    alt_change = abs(current_alt - last_altitude)
                                    if alt_change < 0.1:  # Less than 10cm change
                                        if stall_start_time is None:
                                            stall_start_time = now
                                        elif now - stall_start_time > 10.0:
                                            ts_log(f"[Task]", f"Altitude stalled at {current_alt:.2f}m for 10s", "WARN")
                                            break
                                    else:
                                        stall_start_time = None
                                    last_altitude = current_alt
                                    last_alt_check = now

                            except Exception as e:
                                pass
                            last_log_time = now

                        time.sleep(0.02)

                    if not reached_altitude:
                        if takeoff_attempt < MAX_TAKEOFF_ATTEMPTS - 1:
                            ts_log(f"[Task]", f"Altitude not reached on attempt {takeoff_attempt + 1}, will retry...", "WARN")
                            continue
                        else:
                            return {"success": False, "error": "Takeoff altitude not reached after all attempts"}

                    # 5.6: Stabilize
                    ts_log(f"[Task]", "Stabilizing...")
                    for _ in range(25):
                        send_setpoint()
                        time.sleep(0.02)

                    # Success!
                    takeoff_success = True
                    ts_log(f"[Task]", f"Takeoff complete on attempt {takeoff_attempt + 1}!")
                    break

                if not takeoff_success:
                    return {"success": False, "error": "Takeoff failed after all attempts"}

            # ========== Step 6: Lockstep closed-loop control ==========
            ts_log(f"[Task]", "Step 6: Starting lockstep closed-loop control...")
            ts_log(f"[Task]", f"Lockstep mode: {'ENABLED' if self.enable_lockstep else 'DISABLED'}")

            # Get current position after takeoff
            pose = _fetch_pose_only(self.image_base, self.uav_id, timeout=5.0) or {}
            current_pos = np.array(pose.get("position", [0, 0, 0]))
            current_vel = np.array(pose.get("velocity", [0, 0, 0]))
            current_acc = np.array(pose.get("acceleration", [0, 0, 0]))

            # Get current yaw angle (needed for coordinate transformation)
            current_att = pose.get("attitude", [1, 0, 0, 0])  # quaternion [w, x, y, z]
            if len(current_att) == 4:
                # Convert quaternion to yaw angle
                w, x, y, z = current_att[0], current_att[1], current_att[2], current_att[3]
                siny_cosp = 2 * (w * z + x * y)
                cosy_cosp = 1 - 2 * (y * y + z * z)
                current_yaw = np.arctan2(siny_cosp, cosy_cosp)
            else:
                current_yaw = 0.0
                ts_log(f"[Task]", "Warning: No attitude data, using yaw=0", "WARN")

            # Initialize coordinate transformer (local frame with current position as origin)
            # 与训练时一致：align_heading=True, preserve_z=False
            self.coord_trans = CoordinateTransformer(current_pos, current_yaw)
            local_target = self.coord_trans.get_relative_target(target_pos)
            ts_log(f"[Task]", f"Target (local): ({local_target[0]:.3f}, {local_target[1]:.3f}, {local_target[2]:.3f})")

            trajectory = [current_pos.copy()]
            success = False
            control_dt = 0.2  # 5Hz control frequency (matches training)

            for step in range(max_steps):
                ts_log(f"[Step]", f"Step {step+1}/{max_steps}")

                # ========== Lockstep: Pause simulation during inference ==========
                if self.enable_lockstep:
                    if not self.sim_ctrl.pause():
                        ts_log(f"[Step]", "Failed to pause simulation", "ERROR")
                        break

                # Fetch camera image
                current_image = _fetch_image(self.image_base, self.uav_id, timeout=1.0)
                if current_image is None:
                    ts_log(f"[Step]", f"Failed to fetch image, using fallback", "WARN")
                    current_image = Image.new('RGB', (600, 600), color=(128, 128, 128))

                # Convert to local frame (consistent with training)
                local_pos = self.coord_trans.global_to_local(current_pos)
                local_vel = self.coord_trans.transform_velocity(current_vel)
                local_acc = self.coord_trans.transform_acceleration(current_acc)

                # Construct state based on model's state_dim
                # PW mode (6D): [Δx, Δy, Δz, Δroll, Δpitch, Δyaw]
                # PVA mode (9D): [Δx, Δy, Δz, vx, vy, vz, ax, ay, az]
                # TODO: Get actual attitude information for PW mode
                # For now, use zero orientation delta as placeholder
                current_state = np.concatenate([local_pos, np.zeros(3)])  # 6D for PW mode

                ts_log(f"[Step]", f"Current pos (local): ({local_pos[0]:.3f}, {local_pos[1]:.3f}, {local_pos[2]:.3f})")

                # Model inference with timing (支持direct和HTTP两种模式)
                inference_start = time.time()
                try:
                    if self.inference_mode == "direct":
                        # Direct inference mode
                        pred_action = self.model_inf.predict(
                            image=current_image,
                            instruction=instruction,
                            state=current_state.reshape(1, -1),
                            return_numpy=True
                        )

                        inference_time = time.time() - inference_start
                        self.total_inference_time += inference_time
                        self.num_inferences += 1

                        ts_log(f"[Step]", f"Inference time: {inference_time*1000:.1f}ms")

                        if len(pred_action.shape) == 2:
                            next_action = pred_action[0]  # Use first step (MPC style)
                        else:
                            next_action = pred_action

                        # Extract PVA (delta position)
                        pred_pos_delta = next_action[:3]
                        pred_vel = next_action[3:6] if len(next_action) >= 6 else np.zeros(3)
                        pred_acc = next_action[6:9] if len(next_action) >= 9 else np.zeros(3)

                    else:
                        # HTTP inference mode
                        state_dict = state_pva_to_dict(local_pos, current_vel, current_acc)
                        response = send_prediction_request(
                            current_image, state_dict, instruction, self.server_url
                        )

                        inference_time = time.time() - inference_start
                        self.total_inference_time += inference_time
                        self.num_inferences += 1

                        ts_log(f"[Step]", f"Inference time: {inference_time*1000:.1f}ms")

                        if response is None:
                            ts_log(f"[Step]", "HTTP inference failed", "ERROR")
                            break

                        # Extract action from response
                        action_list = response.get('action', [])
                        if not action_list:
                            ts_log(f"[Step]", "Empty action list from HTTP response", "ERROR")
                            break

                        # Use first action (MPC style)
                        first_action = action_list[0]
                        pred_pos_delta, pred_vel, pred_acc = action_dict_to_pva(first_action)

                    if step < 5 or step % 10 == 0:
                        ts_log(f"[Step]", f"Predicted delta (local): ({pred_pos_delta[0]:.4f}, {pred_pos_delta[1]:.4f}, {pred_pos_delta[2]:.4f})")
                        ts_log(f"[Step]", f"Predicted vel: ({pred_vel[0]:.3f}, {pred_vel[1]:.3f}, {pred_vel[2]:.3f})")

                    # Convert delta from local frame to global frame
                    # 模型预测的delta是在局部坐标系中的，需要转换回全局坐标系
                    pred_pos_delta_global = self.coord_trans.local_to_global(pred_pos_delta) - self.coord_trans.initial_pos

                    # Convert to absolute position in global frame
                    pred_pos_absolute = current_pos + pred_pos_delta_global

                    ts_log(f"[Step]", f"Target pos (global): ({pred_pos_absolute[0]:.3f}, {pred_pos_absolute[1]:.3f}, {pred_pos_absolute[2]:.3f})")

                    # ========== Lockstep: Resume simulation after inference ==========
                    if self.enable_lockstep:
                        if not self.sim_ctrl.resume():
                            ts_log(f"[Step]", "Failed to resume simulation", "ERROR")
                            break

                    # Send MAVLink setpoint
                    self.mavlink_sender.send_pva(
                        pred_pos_absolute[0], pred_pos_absolute[1], pred_pos_absolute[2],
                        pred_vel[0], pred_vel[1], pred_vel[2],
                        pred_acc[0], pred_acc[1], pred_acc[2],
                        0.0, 0.0
                    )

                    # Wait for control period
                    time.sleep(control_dt)

                    # Get new state
                    pose = _fetch_pose_only(self.image_base, self.uav_id)
                    if pose:
                        current_pos = np.array(pose.get("position", current_pos))
                        current_vel = np.array(pose.get("velocity", current_vel))
                        current_acc = np.array(pose.get("acceleration", current_acc))

                    trajectory.append(current_pos.copy())

                    # Check if target reached (0.5m threshold)
                    distance = np.linalg.norm(current_pos - target_pos)
                    ts_log(f"[Step]", f"Distance to target: {distance:.3f}m")

                    if distance < 0.5:
                        success = True
                        ts_log(f"[Step]", f"✓ SUCCESS! Reached target in {step+1} steps (distance={distance:.3f}m)")
                        break

                except Exception as e:
                    ts_log(f"[Step]", f"Control step failed: {e}", "ERROR")
                    import traceback
                    ts_log(f"[Step]", traceback.format_exc(), "ERROR")
                    break

            # Final statistics
            final_distance = np.linalg.norm(current_pos - target_pos)
            avg_inference_time = self.total_inference_time / self.num_inferences if self.num_inferences > 0 else 0

            ts_log(f"[Task]", "="*80)
            ts_log(f"[Task]", "Task Summary")
            ts_log(f"[Task]", "="*80)
            ts_log(f"[Task]", f"Success: {success}")
            ts_log(f"[Task]", f"Final distance: {final_distance:.3f}m")
            ts_log(f"[Task]", f"Steps taken: {step+1}/{max_steps}")
            ts_log(f"[Task]", f"Avg inference time: {avg_inference_time*1000:.1f}ms")
            ts_log(f"[Task]", f"Control frequency: {1.0/control_dt:.1f}Hz (dt={control_dt}s)")

            # Calculate nDTW if ground truth provided
            ndtw_score = None
            if ground_truth_path and Path(ground_truth_path).exists():
                try:
                    ts_log(f"[Task]", "Calculating nDTW with ground truth...")
                    with open(ground_truth_path, 'r') as f:
                        gt_data = json.load(f)

                    # Convert trajectories to 6D state vectors
                    # Predicted trajectory: [x, y, z] positions
                    pred_trajectory_6d = []
                    for pos in trajectory:
                        pos_array = np.array(pos) if not isinstance(pos, np.ndarray) else pos
                        # Format: [x, y, z, cos(roll), cos(yaw), cos(pitch)]
                        # For now, assume zero rotation (cos(0) = 1)
                        vec = np.concatenate([pos_array / 100, np.ones(3)])  # Convert to meters
                        pred_trajectory_6d.append(vec)

                    # Ground truth trajectory from JSON
                    # Assuming format: [[x, y, z, pitch, yaw, roll], ...]
                    gt_trajectory = gt_data.get('reference_path_preprocessed', [])
                    gt_trajectory_6d = []
                    for idx, pose in enumerate(gt_trajectory):
                        if idx % 5 == 0:  # Sample every 5 steps
                            pos = np.array(pose[:3]) / 100  # Convert cm to meters
                            if len(pose) >= 6:
                                rot = np.array([pose[5], pose[4], pose[3]])  # [roll, yaw, pitch]
                            else:
                                rot = np.zeros(3)
                            rot_cos = np.cos(np.deg2rad(rot))
                            vec = np.concatenate([pos, rot_cos])
                            gt_trajectory_6d.append(vec)

                    # Calculate DTW and nDTW
                    if len(pred_trajectory_6d) > 0 and len(gt_trajectory_6d) > 0:
                        dtw_dist = dtw_distance(gt_trajectory_6d, pred_trajectory_6d)
                        gt_len = path_length(gt_trajectory_6d)
                        ndtw_score = ndtw(dtw_dist, gt_len, eta=1)

                        ts_log(f"[Task]", f"DTW distance: {dtw_dist:.4f}")
                        ts_log(f"[Task]", f"GT path length: {gt_len:.4f}")
                        ts_log(f"[Task]", f"nDTW score: {ndtw_score:.4f}")
                    else:
                        ts_log(f"[Task]", "Empty trajectory, cannot calculate nDTW", "WARN")

                except Exception as e:
                    ts_log(f"[Task]", f"nDTW calculation failed: {e}", "ERROR")
                    import traceback
                    ts_log(f"[Task]", traceback.format_exc(), "ERROR")

            return {
                "success": success,
                "steps": step + 1,
                "final_distance": float(final_distance),
                "trajectory": [pos.tolist() if isinstance(pos, np.ndarray) else pos for pos in trajectory],
                "avg_inference_time": avg_inference_time,
                "ndtw_score": float(ndtw_score) if ndtw_score is not None else None
            }

        except Exception as e:
            import traceback
            ts_log(f"[Task]", f"Task failed: {e}\n{traceback.format_exc()}", "ERROR")
            return {"success": False, "error": str(e)}


# ============================================================================
# 主函数
# ============================================================================

def main():
    """严格锁步闭环评估 - 支持单模型测试和批量评估"""
    import argparse

    parser = argparse.ArgumentParser(description="Mode B Lockstep Evaluation - Aligned with UAV-Flow-Eval")
    parser.add_argument("--checkpoint", type=str, default=None, help="Model checkpoint path (direct inference)")
    parser.add_argument("--server-url", type=str, default=None, help="HTTP inference server URL (deployment mode)")
    parser.add_argument("--ground-truth", type=str, default=None, help="Ground truth trajectory JSON path (for nDTW calculation)")
    parser.add_argument("--instruction", type=str, default="Fly forward 5 meters", help="Task instruction")
    parser.add_argument("--target-x", type=float, default=5.0, help="Target X coordinate")
    parser.add_argument("--target-y", type=float, default=0.0, help="Target Y coordinate")
    parser.add_argument("--target-z", type=float, default=1.0, help="Target Z coordinate")
    parser.add_argument("--enable-lockstep", action="store_true", default=True, help="Enable lockstep mode (pause during inference)")
    parser.add_argument("--disable-lockstep", action="store_true", help="Disable lockstep mode")
    parser.add_argument("--max-steps", type=int, default=50, help="Maximum control steps")
    parser.add_argument("--batch", action="store_true", help="Run batch evaluation on all models")

    args = parser.parse_args()

    # Handle lockstep flag
    enable_lockstep = args.enable_lockstep and not args.disable_lockstep

    # Single model evaluation
    if args.checkpoint or args.server_url:
        ts_log("[Main]", "="*80)
        ts_log("[Main]", "Single Model Lockstep Evaluation")
        ts_log("[Main]", "="*80)
        if args.checkpoint:
            ts_log("[Main]", f"Checkpoint: {args.checkpoint}")
        if args.server_url:
            ts_log("[Main]", f"Server URL: {args.server_url}")
        if args.ground_truth:
            ts_log("[Main]", f"Ground Truth: {args.ground_truth}")
        ts_log("[Main]", f"Lockstep mode: {'ENABLED' if enable_lockstep else 'DISABLED'}")
        ts_log("[Main]", "="*80)

        task = {
            "initial_position": [0.0, 0.0, 1.0],
            "target_position": [args.target_x, args.target_y, args.target_z],
            "instruction": args.instruction
        }

        evaluator = LockstepEvaluator(
            checkpoint_path=args.checkpoint,
            server_url=args.server_url,
            image_base="http://127.0.0.1:8081",
            uav_id=0,
            enable_lockstep=enable_lockstep
        )

        if not evaluator.initialize():
            ts_log("[Main]", "Initialization failed", "ERROR")
            return 1

        result = evaluator.evaluate_task(task, max_steps=args.max_steps,
                                        ground_truth_path=args.ground_truth)

        # Print result
        print("\n" + "="*80)
        print("EVALUATION RESULT")
        print("="*80)
        print(f"Success: {result['success']}")
        if 'final_distance' in result:
            print(f"Final Distance: {result['final_distance']:.3f}m")
        if 'steps' in result:
            print(f"Steps: {result['steps']}")
        if 'avg_inference_time' in result:
            print(f"Avg Inference Time: {result.get('avg_inference_time', 0)*1000:.1f}ms")
        if result.get('ndtw_score') is not None:
            print(f"nDTW Score: {result['ndtw_score']:.4f}")
        if 'error' in result:
            print(f"Error: {result['error']}")
        print("="*80)

        return 0 if result['success'] else 1

    # Batch evaluation
    if args.batch:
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
                evaluator = LockstepEvaluator(
                    checkpoint_path=model["path"],
                    image_base="http://127.0.0.1:8081",
                    uav_id=0,
                    enable_lockstep=enable_lockstep
                )

                if not evaluator.initialize():
                    ts_log("[Main]", f"Evaluator initialization failed for {model['name']}", "ERROR")
                    continue

                model_results = []
                for i, task in enumerate(tasks):
                    ts_log("[Main]", f"\nTask {i+1}/{len(tasks)}")
                    result = evaluator.evaluate_task(task, max_steps=args.max_steps)
                    model_results.append(result)

                # 统计结果
                successful = [r for r in model_results if r.get("success")]
                success_rate = len(successful) / len(model_results) if model_results else 0.0
                avg_steps = np.mean([r["steps"] for r in successful]) if successful else 0.0
                avg_final_distance = np.mean([r["final_distance"] for r in model_results])
                avg_inference_time = np.mean([r.get("avg_inference_time", 0) for r in model_results])

                # Calculate average nDTW (only for results with nDTW scores)
                ndtw_scores = [r.get("ndtw_score") for r in model_results if r.get("ndtw_score") is not None]
                avg_ndtw = np.mean(ndtw_scores) if ndtw_scores else None

                summary = {
                    "model_name": model["name"],
                    "success_rate": success_rate,
                    "avg_steps": avg_steps,
                    "avg_final_distance": avg_final_distance,
                    "avg_inference_time": avg_inference_time,
                    "avg_ndtw": avg_ndtw,
                    "total_tasks": len(model_results),
                    "successful_tasks": len(successful),
                    "results": model_results
                }

                all_results.append(summary)

                ts_log("[Main]", f"\nModel {model['name']} Summary:")
                ts_log("[Main]", f"  Success Rate: {success_rate:.2%}")
                ts_log("[Main]", f"  Avg Steps: {avg_steps:.1f}")
                ts_log("[Main]", f"  Avg Final Distance: {avg_final_distance:.3f}m")
                ts_log("[Main]", f"  Avg Inference Time: {avg_inference_time*1000:.1f}ms")
                if avg_ndtw is not None:
                    ts_log("[Main]", f"  Avg nDTW: {avg_ndtw:.4f}")

            except Exception as e:
                ts_log("[Main]", f"Model {model['name']} evaluation failed: {e}", "ERROR")
                import traceback
                traceback.print_exc()

        # 保存结果
        output_dir = Path("outputs/mode_b_evaluation")
        output_dir.mkdir(parents=True, exist_ok=True)

        output_file = output_dir / "lockstep_results.json"
        with open(output_file, 'w') as f:
            json.dump(convert_numpy_to_python(all_results), f, indent=2)

        ts_log("[Main]", f"\n✓ Results saved to: {output_file}")

        # 打印对比表格
        print(f"\n{'='*100}")
        print("Mode B严格锁步闭环控制性能对比 (Aligned with UAV-Flow-Eval)")
        print(f"{'='*100}")
        print(f"{'模型':<30} {'成功率':<12} {'平均步数':<12} {'最终距离(m)':<15} {'推理时间(ms)':<15} {'nDTW':<10}")
        print(f"{'-'*100}")

        for result in sorted(all_results, key=lambda x: x["success_rate"], reverse=True):
            ndtw_str = f"{result['avg_ndtw']:.4f}" if result.get('avg_ndtw') is not None else "N/A"
            print(f"{result['model_name']:<30} "
                  f"{result['success_rate']:>10.1%}  "
                  f"{result['avg_steps']:>10.1f}  "
                  f"{result['avg_final_distance']:>13.3f}  "
                  f"{result['avg_inference_time']*1000:>13.1f}  "
                  f"{ndtw_str:>8}")

        print(f"{'='*100}\n")

        return 0

    # No arguments provided
    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())

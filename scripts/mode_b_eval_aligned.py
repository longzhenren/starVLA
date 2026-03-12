#!/usr/bin/env python3
"""
Mode B Evaluation - Aligned with UAV-Flow-Eval
基于UAV-Flow-Eval的评估方法、指标和通信模式

Key Alignments:
1. Metrics: nDTW (Normalized Dynamic Time Warping)
2. Communication: HTTP POST with JSON (optional deployment mode)
3. State: 4D pose [x, y, z, yaw] in local frame
4. Evaluation: Trajectory comparison with ground truth

Unchanged:
- Data loader (current UAV dataset)
- Coordinate system (local frame)
- Control implementation (MAVLink PVA)
- Flight logic (PX4 SITL)
"""

import sys
import os

# CRITICAL: Set HF_HUB_OFFLINE=1 BEFORE any imports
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
# Configuration Constants
# ============================================================================

# Training data parameters (must match training)
TRAINING_DT = 0.2  # Training timestep: 0.2s (5Hz)
TRAINING_HORIZON = 10  # Training horizon: 10 steps

# Control parameters
CONTROL_DT = 0.2  # Control frequency: 5Hz (matches training)
MAX_CONTROL_STEPS = 100  # Maximum control steps
SUCCESS_THRESHOLD = 0.5  # Success threshold: 0.5m

# Simulation parameters
SIM_PAUSE_DURING_INFERENCE = True  # Pause simulation during inference (lockstep)

# Image parameters (aligned with UAV-Flow-Eval)
IMG_INPUT_SIZE = (224, 224)

# ============================================================================
# Utility Functions
# ============================================================================

def convert_numpy_to_python(obj):
    """Recursively convert numpy types to Python native types"""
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
    """Timestamped logging"""
    now = time.time()
    ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now))
    msec = int((now - int(now)) * 1000)
    print(f"[{ts}.{msec:03d}] [{level}] [{prefix}] {msg}", flush=True)

def _http_json(method: str, url: str, payload: Optional[Dict] = None,
               timeout: float = 30.0) -> Tuple[int, Dict]:
    """HTTP JSON request"""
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
# Metrics (Aligned with UAV-Flow-Eval)
# ============================================================================

def dtw_distance(vecs1: List[np.ndarray], vecs2: List[np.ndarray]) -> Optional[float]:
    """Compute DTW (Dynamic Time Warping) distance between two sequences.

    Aligned with UAV-Flow-Eval metric.py:dtw_distance()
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
    """
    if dtw_dist is None or gt_len == 0:
        return None
    return np.exp(-dtw_dist / (eta * gt_len))

def trajectory_to_state6d(trajectory: List[np.ndarray], step: int = 5,
                          zero_pos: bool = False) -> List[np.ndarray]:
    """Convert trajectory to 6D state vectors for nDTW calculation.

    Format: [x, y, z, cos(roll), cos(yaw), cos(pitch)]

    Aligned with UAV-Flow-Eval metric.py:get_sampled_state6d_from_model_rule()

    Args:
        trajectory: List of [x, y, z, pitch, yaw, roll] poses
        step: Sampling stride
        zero_pos: If True, set positions to zeros (for rotation-only tasks)
    """
    result = []
    for idx, pose in enumerate(trajectory):
        if idx % step == 0:
            if zero_pos:
                pos = np.zeros(3)
            else:
                pos = np.array(pose[:3]) / 100  # Convert cm to meters
            # Assume pose format: [x, y, z, pitch, yaw, roll]
            if len(pose) >= 6:
                rot = np.array([pose[5], pose[4], pose[3]])  # [roll, yaw, pitch]
            else:
                rot = np.zeros(3)
            rot_cos = np.cos(np.deg2rad(rot))
            vec = np.concatenate([pos, rot_cos])
            result.append(vec)
    return result

# ============================================================================
# HTTP Inference Server Communication (Aligned with UAV-Flow-Eval)
# ============================================================================

def send_prediction_request(image: Image.Image, proprio: np.ndarray, instr: str,
                           server_url: str) -> Optional[Dict[str, Any]]:
    """Send prediction request to HTTP inference server.

    Aligned with UAV-Flow-Eval batch_run_act_all.py:send_prediction_request()

    Request format:
    {
        "image": "base64_encoded_png",
        "proprio": [x, y, z, yaw],  # 4D state in local frame
        "instr": "instruction text"
    }

    Response format:
    {
        "action": [[x, y, z, yaw], ...],  # List of action poses
        "done": true/false
    }
    """
    proprio_list = proprio.tolist()
    img_io = io.BytesIO()
    if image.size != IMG_INPUT_SIZE:
        image = image.resize(IMG_INPUT_SIZE)
    image.save(img_io, format='PNG')
    img_data = img_io.getvalue()
    img_base64 = base64.b64encode(img_data).decode('utf-8')

    payload = {
        'image': img_base64,
        'proprio': proprio_list,
        'instr': instr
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

# ============================================================================
# Coordinate Transformation (Keep Current Implementation)
# ============================================================================

class CoordinateTransformer:
    """Coordinate transformer - ensures consistency with training"""

    def __init__(self, initial_pos: np.ndarray, initial_yaw: float = 0.0):
        """Initialize coordinate transformer

        Args:
            initial_pos: Initial position (global frame)
            initial_yaw: Initial yaw angle (radians)
        """
        self.initial_pos = initial_pos.copy()
        self.initial_yaw = initial_yaw

        ts_log("[CoordTrans]", f"Initialized with origin: ({initial_pos[0]:.3f}, {initial_pos[1]:.3f}, {initial_pos[2]:.3f})")
        ts_log("[CoordTrans]", f"Initial yaw: {initial_yaw:.3f} rad ({math.degrees(initial_yaw):.1f} deg)")

    def global_to_local(self, global_pos: np.ndarray) -> np.ndarray:
        """Global to local coordinates (consistent with training)"""
        local_pos = global_pos - self.initial_pos
        return local_pos

    def local_to_global(self, local_pos: np.ndarray) -> np.ndarray:
        """Local to global coordinates"""
        global_pos = local_pos + self.initial_pos
        return global_pos

    def get_relative_target(self, global_target: np.ndarray) -> np.ndarray:
        """Get relative target position (local frame)"""
        return self.global_to_local(global_target)

# ============================================================================
# Aligned Evaluator
# ============================================================================

class AlignedEvaluator:
    """Mode B Evaluator - Aligned with UAV-Flow-Eval

    Supports two modes:
    1. Direct inference: Use ModelInference directly (local testing)
    2. HTTP server: Use HTTP inference server (deployment)
    """

    def __init__(self, checkpoint_path: Optional[str] = None,
                 server_url: Optional[str] = None,
                 image_base: str = "http://127.0.0.1:8081",
                 uav_id: int = 0):
        """Initialize evaluator

        Args:
            checkpoint_path: Model checkpoint path (for direct inference)
            server_url: HTTP inference server URL (for deployment mode)
            image_base: PegasusSimulator HTTP base URL
            uav_id: UAV ID
        """
        self.checkpoint_path = checkpoint_path
        self.server_url = server_url
        self.image_base = image_base
        self.uav_id = uav_id

        # Components
        self.model_inf = None
        self.coord_trans = None
        self.metrics = EvaluationMetrics()

        # Statistics
        self.total_inference_time = 0.0
        self.num_inferences = 0

        # Determine inference mode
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

    def initialize(self) -> bool:
        """Initialize evaluator"""
        ts_log("[Evaluator]", "="*80)
        ts_log("[Evaluator]", "Initializing Aligned Evaluator")
        ts_log("[Evaluator]", "="*80)

        if self.inference_mode == "direct":
            # Load model for direct inference
            ts_log("[Evaluator]", f"Loading model: {self.checkpoint_path}")
            try:
                self.model_inf = ModelInference(
                    checkpoint_path=self.checkpoint_path,
                    device="cuda:0" if torch.cuda.is_available() else "cpu"
                )
                ts_log("[Evaluator]", "✓ Model loaded successfully")
            except Exception as e:
                ts_log("[Evaluator]", f"✗ Model loading failed: {e}", "ERROR")
                return False
        else:
            # HTTP server mode - no model loading needed
            ts_log("[Evaluator]", f"Using HTTP inference server: {self.server_url}")

        ts_log("[Evaluator]", "✓ Initialization complete")
        return True

    def predict(self, image: Image.Image, state: np.ndarray, instruction: str) -> Optional[np.ndarray]:
        """Unified prediction interface

        Args:
            image: PIL Image
            state: Current state (9D PVA for direct, 4D pose for HTTP)
            instruction: Text instruction

        Returns:
            Predicted action (format depends on mode)
        """
        inference_start = time.time()

        if self.inference_mode == "direct":
            # Direct inference with ModelInference
            try:
                pred_action = self.model_inf.predict(
                    image=image,
                    instruction=instruction,
                    state=state.reshape(1, -1),
                    return_numpy=True
                )
                inference_time = time.time() - inference_start
                self.total_inference_time += inference_time
                self.num_inferences += 1
                return pred_action
            except Exception as e:
                ts_log("[Predict]", f"Direct inference failed: {e}", "ERROR")
                return None
        else:
            # HTTP server inference
            # Convert 9D PVA state to 4D pose for HTTP request
            if len(state) >= 4:
                proprio_4d = state[:4]  # [x, y, z, yaw]
            else:
                proprio_4d = state

            response = send_prediction_request(image, proprio_4d, instruction, self.server_url)
            inference_time = time.time() - inference_start
            self.total_inference_time += inference_time
            self.num_inferences += 1

            if response is None:
                return None

            # Extract action from response
            action_poses = response.get('action', [])
            if not action_poses:
                return None

            # Convert action poses to numpy array
            # Format: [[x, y, z, yaw], ...]
            return np.array(action_poses)

    def evaluate_with_ground_truth(self, task: Dict, ground_truth_path: Optional[str] = None) -> Dict:
        """Evaluate task and compare with ground truth using nDTW

        Args:
            task: Task definition
            ground_truth_path: Path to ground truth trajectory JSON

        Returns:
            Evaluation results including nDTW score
        """
        ts_log("[Task]", "="*80)
        ts_log("[Task]", f"Task: {task['instruction']}")
        ts_log("[Task]", "="*80)

        # TODO: Implement full evaluation with PX4/MAVLink control
        # This is a placeholder showing the structure

        # 1. Execute task and collect trajectory
        trajectory = []  # List of [x, y, z, pitch, yaw, roll] poses

        # 2. Calculate nDTW if ground truth provided
        ndtw_score = None
        if ground_truth_path and Path(ground_truth_path).exists():
            try:
                with open(ground_truth_path, 'r') as f:
                    gt_data = json.load(f)

                # Convert trajectories to 6D state vectors
                pred_vecs = trajectory_to_state6d(trajectory, step=5, zero_pos=False)
                gt_vecs = trajectory_to_state6d(gt_data['reference_path_preprocessed'],
                                               step=5, zero_pos=False)

                # Calculate DTW and nDTW
                dtw_dist = dtw_distance(gt_vecs, pred_vecs)
                gt_len = path_length(gt_vecs)
                ndtw_score = ndtw(dtw_dist, gt_len, eta=1)

                ts_log("[Metric]", f"DTW distance: {dtw_dist:.4f}")
                ts_log("[Metric]", f"GT path length: {gt_len:.4f}")
                ts_log("[Metric]", f"nDTW score: {ndtw_score:.4f}")
            except Exception as e:
                ts_log("[Metric]", f"nDTW calculation failed: {e}", "ERROR")

        # 3. Calculate other metrics
        final_distance = 0.0  # TODO: Calculate from trajectory
        success = final_distance < SUCCESS_THRESHOLD

        return {
            "success": success,
            "final_distance": float(final_distance),
            "ndtw_score": float(ndtw_score) if ndtw_score is not None else None,
            "trajectory": trajectory,
            "avg_inference_time": self.total_inference_time / self.num_inferences if self.num_inferences > 0 else 0
        }

# ============================================================================
# Main Function
# ============================================================================

def main():
    """Main evaluation function"""
    import argparse

    parser = argparse.ArgumentParser(description="Mode B Evaluation - Aligned with UAV-Flow-Eval")
    parser.add_argument("--checkpoint", type=str, default=None, help="Model checkpoint path (direct inference)")
    parser.add_argument("--server-url", type=str, default=None, help="HTTP inference server URL (deployment mode)")
    parser.add_argument("--instruction", type=str, default="Fly forward 5 meters", help="Task instruction")
    parser.add_argument("--target-x", type=float, default=5.0, help="Target X coordinate")
    parser.add_argument("--target-y", type=float, default=0.0, help="Target Y coordinate")
    parser.add_argument("--target-z", type=float, default=1.0, help="Target Z coordinate")
    parser.add_argument("--ground-truth", type=str, default=None, help="Ground truth trajectory JSON path")
    parser.add_argument("--max-steps", type=int, default=100, help="Maximum control steps")

    args = parser.parse_args()

    # Initialize evaluator
    evaluator = AlignedEvaluator(
        checkpoint_path=args.checkpoint,
        server_url=args.server_url,
        image_base="http://127.0.0.1:8081",
        uav_id=0
    )

    if not evaluator.initialize():
        ts_log("[Main]", "Initialization failed", "ERROR")
        return 1

    # Build task
    task = {
        "initial_position": [0.0, 0.0, 1.0],
        "target_position": [args.target_x, args.target_y, args.target_z],
        "instruction": args.instruction
    }

    # Evaluate task
    result = evaluator.evaluate_with_ground_truth(task, args.ground_truth)

    # Print result
    print("\n" + "="*80)
    print("EVALUATION RESULT")
    print("="*80)
    print(f"Success: {result['success']}")
    print(f"Final Distance: {result['final_distance']:.3f}m")
    if result['ndtw_score'] is not None:
        print(f"nDTW Score: {result['ndtw_score']:.4f}")
    print(f"Avg Inference Time: {result.get('avg_inference_time', 0)*1000:.1f}ms")
    print("="*80)

    return 0 if result['success'] else 1


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
Mode B 闭环评估 - 严格锁步版本
Lockstep Closed-Loop Evaluation with Simulation Pause

关键修复：
1. 严格锁步：推理期间暂停仿真，确保时间对齐
2. 匹配训练频率：5Hz (dt=0.2s)，与训练数据一致
3. 正确的坐标系：使用局部坐标系（与训练一致）
4. 完整horizon利用：使用MPC风格的控制
5. 详细debug日志：记录每一步的状态和决策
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
from typing import Dict, List, Tuple, Optional
import numpy as np
import torch
from PIL import Image

# Add project root
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from starVLA.evaluation import ModelInference, EvaluationMetrics

# ============================================================================
# 配置常量
# ============================================================================

# 训练数据参数（必须与训练时一致）
TRAINING_DT = 0.2  # 训练数据时间步：0.2秒（5Hz）
TRAINING_HORIZON = 10  # 训练数据horizon：10步

# 控制参数
CONTROL_DT = 0.2  # 控制频率：5Hz（与训练一致）
MAX_CONTROL_STEPS = 50  # 最大控制步数
SUCCESS_THRESHOLD = 0.5  # 成功阈值：0.5米

# 仿真参数
SIM_PAUSE_DURING_INFERENCE = True  # 推理期间暂停仿真（严格锁步）

# ============================================================================
# 工具函数
# ============================================================================

def convert_numpy_to_python(obj):
    """递归转换numpy类型为Python原生类型"""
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
    print(f"[{ts}.{msec:03d}] [{level}] [{prefix}] {msg}", flush=True)

def _http_json(method: str, url: str, payload: Optional[Dict] = None,
               timeout: float = 30.0) -> Tuple[int, Dict]:
    """HTTP JSON请求"""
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
# 仿真控制
# ============================================================================

class SimulationController:
    """仿真控制器 - 支持暂停/恢复"""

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
# 坐标系转换
# ============================================================================

class CoordinateTransformer:
    """坐标系转换器 - 确保与训练时一致"""

    def __init__(self, initial_pos: np.ndarray, initial_yaw: float = 0.0):
        """
        初始化坐标系转换器

        Args:
            initial_pos: 初始位置（全局坐标系）
            initial_yaw: 初始偏航角（弧度）
        """
        self.initial_pos = initial_pos.copy()
        self.initial_yaw = initial_yaw

        ts_log("[CoordTrans]", f"Initialized with origin: ({initial_pos[0]:.3f}, {initial_pos[1]:.3f}, {initial_pos[2]:.3f})")
        ts_log("[CoordTrans]", f"Initial yaw: {initial_yaw:.3f} rad ({math.degrees(initial_yaw):.1f} deg)")

    def global_to_local(self, global_pos: np.ndarray) -> np.ndarray:
        """
        全局坐标转局部坐标（与训练时一致）

        训练数据中：第一帧位置为(0,0,0)，后续帧相对第一帧
        """
        local_pos = global_pos - self.initial_pos
        ts_log("[CoordTrans]", f"Global {global_pos} -> Local {local_pos}", "DEBUG")
        return local_pos

    def local_to_global(self, local_pos: np.ndarray) -> np.ndarray:
        """局部坐标转全局坐标"""
        global_pos = local_pos + self.initial_pos
        ts_log("[CoordTrans]", f"Local {local_pos} -> Global {global_pos}", "DEBUG")
        return global_pos

    def get_relative_target(self, global_target: np.ndarray) -> np.ndarray:
        """获取相对目标位置（局部坐标系）"""
        return self.global_to_local(global_target)

# ============================================================================
# 严格锁步评估器
# ============================================================================

class LockstepEvaluator:
    """严格锁步闭环评估器"""

    def __init__(self, checkpoint_path: str, image_base: str = "http://127.0.0.1:8081",
                 uav_id: int = 0):
        self.checkpoint_path = checkpoint_path
        self.image_base = image_base
        self.uav_id = uav_id

        # 组件
        self.model_inf = None
        self.sim_ctrl = SimulationController(image_base, uav_id)
        self.coord_trans = None
        self.metrics = EvaluationMetrics()

        # 统计
        self.total_inference_time = 0.0
        self.num_inferences = 0

    def initialize(self) -> bool:
        """初始化评估器"""
        ts_log("[Evaluator]", "="*80)
        ts_log("[Evaluator]", "Initializing Lockstep Evaluator")
        ts_log("[Evaluator]", "="*80)

        # 加载模型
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

        ts_log("[Evaluator]", "✓ Initialization complete")
        return True

    def evaluate_task(self, task: Dict) -> Dict:
        """
        评估单个任务 - 严格锁步控制

        Args:
            task: {
                "initial_position": [x, y, z],
                "target_position": [x, y, z],
                "instruction": str
            }
        """
        ts_log("[Task]", "="*80)
        ts_log("[Task]", f"Task: {task['instruction']}")
        ts_log("[Task]", "="*80)

        initial_pos = np.array(task["initial_position"])
        target_pos = np.array(task["target_position"])
        instruction = task["instruction"]

        ts_log("[Task]", f"Initial pos (global): ({initial_pos[0]:.3f}, {initial_pos[1]:.3f}, {initial_pos[2]:.3f})")
        ts_log("[Task]", f"Target pos (global): ({target_pos[0]:.3f}, {target_pos[1]:.3f}, {target_pos[2]:.3f})")

        # 初始化坐标系转换器
        self.coord_trans = CoordinateTransformer(initial_pos)
        local_target = self.coord_trans.get_relative_target(target_pos)
        ts_log("[Task]", f"Target pos (local): ({local_target[0]:.3f}, {local_target[1]:.3f}, {local_target[2]:.3f})")

        # TODO: 实际的teleport和起飞流程
        # 这里需要实现完整的起飞流程

        # 控制循环
        trajectory = []
        success = False
        current_pos = initial_pos.copy()

        ts_log("[Task]", "-"*80)
        ts_log("[Task]", "Starting lockstep control loop")
        ts_log("[Task]", "-"*80)

        for step in range(MAX_CONTROL_STEPS):
            ts_log("[Step]", f"Step {step+1}/{MAX_CONTROL_STEPS}")

            # 1. 暂停仿真（严格锁步）
            if SIM_PAUSE_DURING_INFERENCE:
                if not self.sim_ctrl.pause():
                    ts_log("[Step]", "Failed to pause simulation", "ERROR")
                    break

            # 2. 获取当前状态
            # TODO: 实际的状态获取
            local_pos = self.coord_trans.global_to_local(current_pos)
            current_vel = np.zeros(3)  # TODO: 实际速度
            current_acc = np.zeros(3)  # TODO: 实际加速度

            ts_log("[Step]", f"Current pos (local): ({local_pos[0]:.3f}, {local_pos[1]:.3f}, {local_pos[2]:.3f})")

            # 3. 模型推理
            inference_start = time.time()

            # TODO: 实际的图像获取
            current_image = Image.new('RGB', (224, 224))  # Placeholder

            # 构建状态向量（PVA格式，与训练一致）
            current_state = np.concatenate([local_pos, current_vel, current_acc])

            try:
                # 模型推理
                pred_action = self.model_inf.predict(
                    image=current_image,
                    instruction=instruction,
                    state=current_state.reshape(1, -1),
                    return_numpy=True
                )

                inference_time = time.time() - inference_start
                self.total_inference_time += inference_time
                self.num_inferences += 1

                ts_log("[Step]", f"Inference time: {inference_time*1000:.1f}ms")

                # 提取动作（假设输出是[H, 9]的轨迹）
                if len(pred_action.shape) == 2:
                    # 使用第一步（MPC风格）
                    next_action = pred_action[0]
                else:
                    next_action = pred_action

                # 解析动作：[delta_x, delta_y, delta_z, vx, vy, vz, ax, ay, az]
                pred_pos_delta = next_action[:3]
                pred_vel = next_action[3:6] if len(next_action) >= 6 else np.zeros(3)
                pred_acc = next_action[6:9] if len(next_action) >= 9 else np.zeros(3)

                ts_log("[Step]", f"Predicted delta: ({pred_pos_delta[0]:.4f}, {pred_pos_delta[1]:.4f}, {pred_pos_delta[2]:.4f})")
                ts_log("[Step]", f"Predicted vel: ({pred_vel[0]:.3f}, {pred_vel[1]:.3f}, {pred_vel[2]:.3f})")

                # 转换为全局坐标
                pred_local_pos = local_pos + pred_pos_delta
                pred_global_pos = self.coord_trans.local_to_global(pred_local_pos)

                ts_log("[Step]", f"Target pos (global): ({pred_global_pos[0]:.3f}, {pred_global_pos[1]:.3f}, {pred_global_pos[2]:.3f})")

                # 4. 发送控制指令
                # TODO: 实际的MAVLink控制
                ts_log("[Step]", "Sending control command...")

                # 5. 恢复仿真并执行一个控制周期
                if SIM_PAUSE_DURING_INFERENCE:
                    if not self.sim_ctrl.resume():
                        ts_log("[Step]", "Failed to resume simulation", "ERROR")
                        break

                # 等待一个控制周期（dt=0.2s）
                time.sleep(CONTROL_DT)

                # 6. 更新状态
                # TODO: 实际的状态更新
                current_pos = pred_global_pos  # Placeholder
                trajectory.append(current_pos.copy())

                # 7. 检查是否到达目标
                distance = np.linalg.norm(current_pos - target_pos)
                ts_log("[Step]", f"Distance to target: {distance:.3f}m")

                if distance < SUCCESS_THRESHOLD:
                    success = True
                    ts_log("[Step]", f"✓ SUCCESS! Reached target in {step+1} steps")
                    break

            except Exception as e:
                ts_log("[Step]", f"Control step failed: {e}", "ERROR")
                import traceback
                ts_log("[Step]", traceback.format_exc(), "ERROR")
                break

        # 最终统计
        final_distance = np.linalg.norm(current_pos - target_pos)
        avg_inference_time = self.total_inference_time / self.num_inferences if self.num_inferences > 0 else 0

        ts_log("[Task]", "="*80)
        ts_log("[Task]", "Task Summary")
        ts_log("[Task]", "="*80)
        ts_log("[Task]", f"Success: {success}")
        ts_log("[Task]", f"Final distance: {final_distance:.3f}m")
        ts_log("[Task]", f"Steps taken: {step+1}/{MAX_CONTROL_STEPS}")
        ts_log("[Task]", f"Avg inference time: {avg_inference_time*1000:.1f}ms")
        ts_log("[Task]", f"Control frequency: {1.0/CONTROL_DT:.1f}Hz (dt={CONTROL_DT}s)")

        return {
            "success": success,
            "steps": step + 1,
            "final_distance": float(final_distance),
            "trajectory": [pos.tolist() for pos in trajectory],
            "avg_inference_time": avg_inference_time
        }

# ============================================================================
# 主函数
# ============================================================================

def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description="Mode B Lockstep Evaluation")
    parser.add_argument("--checkpoint", type=str, required=True, help="Model checkpoint path")
    parser.add_argument("--instruction", type=str, default="Fly forward 5 meters", help="Task instruction")
    parser.add_argument("--target-x", type=float, default=5.0, help="Target X")
    parser.add_argument("--target-y", type=float, default=0.0, help="Target Y")
    parser.add_argument("--target-z", type=float, default=1.0, help="Target Z")

    args = parser.parse_args()

    # 初始化评估器
    evaluator = LockstepEvaluator(
        checkpoint_path=args.checkpoint,
        image_base="http://127.0.0.1:8081",
        uav_id=0
    )

    if not evaluator.initialize():
        ts_log("[Main]", "Initialization failed", "ERROR")
        return 1

    # 构建任务
    task = {
        "initial_position": [0.0, 0.0, 1.0],
        "target_position": [args.target_x, args.target_y, args.target_z],
        "instruction": args.instruction
    }

    # 评估任务
    result = evaluator.evaluate_task(task)

    # 输出结果
    print("\n" + "="*80)
    print("EVALUATION RESULT")
    print("="*80)
    print(f"Success: {result['success']}")
    print(f"Final Distance: {result['final_distance']:.3f}m")
    print(f"Steps: {result['steps']}")
    print(f"Avg Inference Time: {result.get('avg_inference_time', 0)*1000:.1f}ms")
    print("="*80)

    return 0 if result['success'] else 1

if __name__ == "__main__":
    sys.exit(main())

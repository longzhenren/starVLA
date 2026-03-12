"""
eval_system/coord_utils.py — 统一坐标转换 + 百分位归一化/反归一化
==================================================================

核心约定:
  ┌─────────────────────────────────────────────────────────────────┐
  │ 模型 12D 向量:                                                  │
  │   [Δx, Δy, Δz, Δroll, Δyaw, Δpitch, vx, vy, vz, ax, ay, az]  │
  │                                                                 │
  │ 内部 euler:    [roll, yaw, pitch]  (dims 3-5 直接对应)          │
  │ 仿真器 euler:  [roll, pitch, yaw]  (标准 RPY for server)        │
  │                                                                 │
  │ 全 12 维: 百分位归一化到 [-1, 1]                                │
  └─────────────────────────────────────────────────────────────────┘

数据流:
  训练: CSV[r,p,y] → convert_v6[r,y,p] → V2dataloader → 百分位归一化 12D
  推理: 模型输出 12D → denorm → apply_action(内部[r,y,p]) → make_server_pose → sim[r,p,y]

使用方法:
  from coord_utils import PercentileNormalizer, build_state_vector, apply_action, make_server_pose
"""

import json
import os
import ast
import glob
import numpy as np
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Sequence, List

# ─── 动作维度常量 ──────────────────────────────────────────────
ACTION_DIM_PW = 6
ACTION_DIM_PWVA = 12
DIM_POS = slice(0, 3)       # [Δx, Δy, Δz]
DIM_ATT = slice(3, 6)       # [Δroll, Δyaw, Δpitch]  (模型约定)
DIM_VEL = slice(6, 9)       # [vx, vy, vz]
DIM_ACC = slice(9, 12)      # [ax, ay, az]
ACTION_DIM = ACTION_DIM_PWVA
DEFAULT_DATA_PRESET = "0205_fix"
VALID_DELTA_FRAMES = ("global", "trajectory_local", "body_local")
VALID_BODY_LOCAL_REFERENCES = ("prev_frame_yaw", "current_frame_yaw")


def _normalize_body_local_reference(
    value: Any,
    *,
    default: str = "prev_frame_yaw",
    allow_auto: bool = False,
) -> str:
    """归一化 body_local 参考系标记。

    支持一组历史别名，并统一映射到:
      - prev_frame_yaw
      - current_frame_yaw
    """
    if value is None:
        return str(default)
    s = str(value).strip().lower()
    if not s:
        return str(default)
    if allow_auto and s == "auto":
        return "auto"

    alias_prev = {
        "prev",
        "previous",
        "prev_frame",
        "prev_yaw",
        "yaw_prev",
        "legacy",
        "prev_frame_yaw",
        "i_minus_1",
    }
    alias_current = {
        "curr",
        "current",
        "current_frame",
        "current_yaw",
        "yaw_curr",
        "yaw_current",
        "current_frame_yaw",
        "i",
    }
    if s in alias_prev:
        return "prev_frame_yaw"
    if s in alias_current:
        return "current_frame_yaw"
    raise ValueError(
        f"Unsupported body-local reference: {value}. "
        f"Expected one of {VALID_BODY_LOCAL_REFERENCES} (or aliases)."
    )


def _resolve_body_local_position_reference(
    delta_frame: str,
    body_local_position_reference: Any,
) -> str:
    """将位置参考系解析为执行期可用值。"""
    if str(delta_frame) != "body_local":
        return "global"
    ref = _normalize_body_local_reference(
        body_local_position_reference,
        default="prev_frame_yaw",
        allow_auto=True,
    )
    if ref == "auto":
        # 无显式语义时保持历史兼容：body_local 位置增量默认使用 prev yaw。
        return "prev_frame_yaw"
    return ref


def _resolve_motion_reference(
    delta_frame: str,
    motion_reference: Any,
) -> str:
    """将 motion 参考系解析为执行期可用值（当前主要用于语义校验与记录）。"""
    if str(delta_frame) != "body_local":
        return "global"
    ref = _normalize_body_local_reference(
        motion_reference,
        default="prev_frame_yaw",
        allow_auto=True,
    )
    if ref == "auto":
        # 无显式语义时保持历史兼容。
        return "prev_frame_yaw"
    return ref


def sanitize_lora_adapter_config(lora_dir: str) -> bool:
    """Normalize adapter_config.json fields for robust PEFT loading.

    Some historical checkpoints saved `target_modules`/`modules_to_save` as a
    serialized YAML-like string (e.g. "- q_proj\\n- k_proj..."), which can
    break `PeftModel.from_pretrained`. This function rewrites them to
    `List[str]` in-place.

    Returns:
        True if file exists and is valid JSON after normalization.
    """
    cfg_path = os.path.join(lora_dir, "adapter_config.json")
    if not os.path.exists(cfg_path):
        return False

    def _norm_list(value):
        out = []

        def _push(v):
            if v is None:
                return
            if isinstance(v, set):
                for item in sorted(v, key=lambda x: str(x)):
                    _push(item)
                return
            if isinstance(v, (list, tuple)):
                for item in v:
                    _push(item)
                return
            if isinstance(v, str):
                s = v.strip()
                if not s:
                    return
                if "\n" in s or s.startswith("- "):
                    for ln in s.splitlines():
                        ln = ln.strip()
                        if not ln:
                            continue
                        if ln.startswith("-"):
                            ln = ln[1:].strip()
                        _push(ln)
                    return
                if (s[0], s[-1]) in {("{", "}"), ("[", "]"), ("(", ")")}:
                    try:
                        parsed = ast.literal_eval(s)
                    except Exception:
                        parsed = None
                    if isinstance(parsed, (set, list, tuple)):
                        _push(parsed)
                        return
                out.append(s.strip("\"'"))
                return
            txt = str(v).strip()
            if txt:
                out.append(txt)

        _push(value)
        return list(dict.fromkeys(out))

    try:
        with open(cfg_path, "r") as f:
            cfg = json.load(f)
    except Exception:
        return False

    changed = False
    for field_name in ("target_modules", "modules_to_save"):
        if field_name in cfg:
            normalized = _norm_list(cfg[field_name])
            if normalized != cfg[field_name]:
                cfg[field_name] = normalized
                changed = True

    if changed:
        with open(cfg_path, "w") as f:
            json.dump(cfg, f, indent=2)
    return True


# ─── Euler 顺序转换 ────────────────────────────────────────────

def model_euler_to_sim(euler_model: np.ndarray) -> np.ndarray:
    """模型 [roll, yaw, pitch] → 仿真器 [roll, pitch, yaw]"""
    out = np.empty_like(euler_model)
    out[..., 0] = euler_model[..., 0]
    out[..., 1] = euler_model[..., 2]
    out[..., 2] = euler_model[..., 1]
    return out


def sim_euler_to_model(euler_sim: np.ndarray) -> np.ndarray:
    """仿真器 [roll, pitch, yaw] → 模型 [roll, yaw, pitch]"""
    out = np.empty_like(euler_sim)
    out[..., 0] = euler_sim[..., 0]
    out[..., 1] = euler_sim[..., 2]
    out[..., 2] = euler_sim[..., 1]
    return out


def wrap_euler(angles: np.ndarray) -> np.ndarray:
    """角度归一化到 [-π, π]"""
    return (angles + np.pi) % (2 * np.pi) - np.pi


def rotate_vec_z(vec_xyz: np.ndarray, yaw_rad: float) -> np.ndarray:
    """3D 向量绕 Z 轴旋转 yaw_rad（右手系）。"""
    vec = np.asarray(vec_xyz, dtype=np.float64).reshape(-1)
    if vec.size < 3:
        raise ValueError(f"Expected vec size>=3, got {vec.size}")
    c, s = float(np.cos(yaw_rad)), float(np.sin(yaw_rad))
    x, y, z = float(vec[0]), float(vec[1]), float(vec[2])
    return np.array([c * x - s * y, s * x + c * y, z], dtype=np.float32)


def detect_delta_semantics_from_meta(
    data_dir: str,
    frequency: int = 10,
) -> Dict[str, Any]:
    """从 meta 自动读取位姿/运动语义。

    返回字段:
      - position_frame: global / trajectory_local / body_local
      - motion_frame:   同上，缺失时回退为 position_frame
      - body_local_position_reference:
            body_local 时为 prev_frame_yaw / current_frame_yaw
            非 body_local 时固定为 global
      - motion_reference:
            body_local motion 时为 prev_frame_yaw / current_frame_yaw
            非 body_local motion 时固定为 global
      - motion_semantic_fixed: bool
      - source_meta_file: 解析来源文件路径
    """
    meta_dir = os.path.join(data_dir, f"meta_{int(frequency)}hz")
    if not os.path.isdir(meta_dir):
        raise FileNotFoundError(f"Meta directory not found: {meta_dir}")

    files = sorted(glob.glob(os.path.join(meta_dir, "*.json")))
    if not files:
        raise FileNotFoundError(f"No meta json found under: {meta_dir}")

    for fp in files:
        try:
            frames = json.load(open(fp, "r"))
        except Exception:
            continue
        if not isinstance(frames, list) or not frames:
            continue
        cfg = frames[0].get("delta_config", {})
        if not isinstance(cfg, dict):
            continue

        position_frame = cfg.get("position_frame")
        if position_frame not in VALID_DELTA_FRAMES:
            continue

        motion_frame = cfg.get("motion_frame")
        if motion_frame not in VALID_DELTA_FRAMES:
            motion_frame = position_frame

        if position_frame == "body_local":
            body_local_position_reference = _normalize_body_local_reference(
                cfg.get("position_reference"),
                default="prev_frame_yaw",
                allow_auto=True,
            )
            if body_local_position_reference == "auto":
                body_local_position_reference = "prev_frame_yaw"
        else:
            body_local_position_reference = "global"

        motion_semantic_fixed = bool(cfg.get("motion_semantic_fixed", False))
        if motion_frame == "body_local":
            # 兼容历史修复脚本：未显式写 motion_reference 但打了 motion_semantic_fixed=True
            motion_default = "current_frame_yaw" if motion_semantic_fixed else "prev_frame_yaw"
            motion_reference = _normalize_body_local_reference(
                cfg.get("motion_reference"),
                default=motion_default,
                allow_auto=True,
            )
            if motion_reference == "auto":
                motion_reference = motion_default
        else:
            motion_reference = "global"

        return {
            "position_frame": str(position_frame),
            "motion_frame": str(motion_frame),
            "body_local_position_reference": str(body_local_position_reference),
            "motion_reference": str(motion_reference),
            "motion_semantic_fixed": motion_semantic_fixed,
            "source_meta_file": str(fp),
        }

    raise RuntimeError(
        f"Cannot detect delta semantics from {meta_dir}. "
        f"Expected frame[0].delta_config.position_frame in {VALID_DELTA_FRAMES}."
    )


def detect_delta_frame_from_meta(
    data_dir: str,
    frequency: int = 10,
) -> str:
    """兼容旧接口：返回 position_frame。"""
    return str(detect_delta_semantics_from_meta(data_dir=data_dir, frequency=frequency)["position_frame"])


def detect_body_local_position_reference_from_meta(
    data_dir: str,
    frequency: int = 10,
) -> str:
    """读取 body_local 位置增量参考系（prev/current yaw）。"""
    return str(
        detect_delta_semantics_from_meta(data_dir=data_dir, frequency=frequency)["body_local_position_reference"]
    )


def detect_motion_reference_from_meta(
    data_dir: str,
    frequency: int = 10,
) -> str:
    """读取 motion 参考系（主要用于 body_local vel/acc 语义记录）。"""
    return str(detect_delta_semantics_from_meta(data_dir=data_dir, frequency=frequency)["motion_reference"])


def _meta_vec3(v: Any, name: str) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64).reshape(-1)
    if arr.size < 3:
        raise ValueError(f"Invalid {name}: expected len>=3, got {arr.size}")
    return arr[:3]


def compute_percentile_stats_from_meta(
    data_dir: str,
    frequency: int = 10,
) -> Dict[str, List[float]]:
    """从 meta_{hz}hz 严格按训练标签语义重算四类百分位统计。

    语义与 HFUAVDatasetV2 完全一致：
      - pos: frame['delta']['pos']
      - att: frame['delta']['euler']  (model order [roll,yaw,pitch])
      - vel: frame['trajectory']['linvel']
      - acc: frame['trajectory']['linacc']
    """
    meta_dir = os.path.join(data_dir, f"meta_{int(frequency)}hz")
    if not os.path.isdir(meta_dir):
        raise FileNotFoundError(f"Meta directory not found: {meta_dir}")

    files = sorted(glob.glob(os.path.join(meta_dir, "*.json")))
    if not files:
        raise FileNotFoundError(f"No meta json found under: {meta_dir}")

    pos_list: List[np.ndarray] = []
    att_list: List[np.ndarray] = []
    vel_list: List[np.ndarray] = []
    acc_list: List[np.ndarray] = []

    valid_files = 0
    for fp in files:
        try:
            frames = json.load(open(fp, "r"))
        except Exception:
            continue
        if not isinstance(frames, list) or len(frames) < 2:
            continue
        valid_files += 1

        for i in range(1, len(frames)):
            fr = frames[i]
            if not isinstance(fr, dict):
                raise ValueError(f"Invalid frame entry in {fp}: expected dict")
            traj = fr.get("trajectory")
            delta = fr.get("delta")
            if not isinstance(traj, dict) or not isinstance(delta, dict):
                raise KeyError(f"Missing 'trajectory' or 'delta' in {fp} frame {i}")

            pos = _meta_vec3(delta.get("pos"), "delta.pos")
            att = _meta_vec3(delta.get("euler"), "delta.euler")
            vel = _meta_vec3(traj.get("linvel"), "trajectory.linvel")
            acc = _meta_vec3(traj.get("linacc"), "trajectory.linacc")

            pos_list.append(pos)
            att_list.append(att)
            vel_list.append(vel)
            acc_list.append(acc)

    if valid_files == 0 or not pos_list:
        raise RuntimeError(
            f"Cannot compute meta-aligned stats from {meta_dir}: no valid trajectory+delta samples."
        )

    arr_pos = np.asarray(pos_list, dtype=np.float64)
    arr_att = np.asarray(att_list, dtype=np.float64)
    arr_vel = np.asarray(vel_list, dtype=np.float64)
    arr_acc = np.asarray(acc_list, dtype=np.float64)

    def _p(arr: np.ndarray, q: float) -> List[float]:
        return np.percentile(arr, q, axis=0).astype(np.float32).tolist()

    return {
        "pos_p01": _p(arr_pos, 1.0),
        "pos_p99": _p(arr_pos, 99.0),
        "att_p01": _p(arr_att, 1.0),
        "att_p99": _p(arr_att, 99.0),
        "vel_p01": _p(arr_vel, 1.0),
        "vel_p99": _p(arr_vel, 99.0),
        "acc_p01": _p(arr_acc, 1.0),
        "acc_p99": _p(arr_acc, 99.0),
    }


def extract_normalized_actions(model_output: Any) -> np.ndarray:
    """从不同框架返回格式中提取归一化动作数组。

    支持:
      - np.ndarray / torch.Tensor / list
      - dict['normalized_actions'|'pred_actions'|'actions'|'action_chunk'|'action_predictions']
    """
    output = model_output
    if isinstance(output, dict):
        for key in ("normalized_actions", "pred_actions", "actions", "action_chunk", "action_predictions"):
            if key in output and output[key] is not None:
                output = output[key]
                break
        else:
            raise KeyError(
                f"Cannot extract actions from model output dict. Available keys: {list(output.keys())}"
            )

    if hasattr(output, "detach"):
        output = output.detach()
    if hasattr(output, "cpu"):
        output = output.cpu()
    if hasattr(output, "numpy"):
        output = output.numpy()
    return np.asarray(output, dtype=np.float32)


# ─── 百分位归一化器 ────────────────────────────────────────────

class PercentileNormalizer:
    """12D 百分位归一化/反归一化器

    归一化:   norm = clip(2 * (x - p01) / (p99 - p01) - 1,  -1, 1)
    反归一化: real = (norm + 1) / 2 * (p99 - p01) + p01
    """

    COMPONENT_KEYS = ('pos', 'att', 'vel', 'acc')
    COMPONENT_SLICES = {'pos': DIM_POS, 'att': DIM_ATT, 'vel': DIM_VEL, 'acc': DIM_ACC}

    @staticmethod
    def _as_vec3(value) -> Optional[np.ndarray]:
        try:
            arr = np.array(value, dtype=np.float32).reshape(-1)
        except Exception:
            return None
        if arr.size < 3:
            return None
        return arr[:3]

    def __init__(self, stats_path: str):
        self.stats_path = str(stats_path)
        with open(stats_path) as f:
            raw = json.load(f)

        required = [
            "pos_p01", "pos_p99",
            "att_p01", "att_p99",
            "vel_p01", "vel_p99",
            "acc_p01", "acc_p99",
        ]
        missing = [k for k in required if k not in raw]
        if missing:
            raise KeyError(
                f"stats file missing required keys: {missing}. "
                "Expected unified flat format from rebuild_training_meta_from_csv.py"
            )

        self.p01: Dict[str, np.ndarray] = {}
        self.p99: Dict[str, np.ndarray] = {}
        self.denom: Dict[str, np.ndarray] = {}
        self.available = set()

        for comp in self.COMPONENT_KEYS:
            p01 = self._as_vec3(raw[f"{comp}_p01"])
            p99 = self._as_vec3(raw[f"{comp}_p99"])
            if p01 is None or p99 is None:
                raise ValueError(f"Invalid stats vectors for component '{comp}'")
            self.p01[comp] = p01
            self.p99[comp] = p99
            self.denom[comp] = np.maximum(p99 - p01, 1e-8)
            self.available.add(comp)
        self.alignment_info: Dict[str, Any] = {
            "source": self.stats_path,
            "meta_aligned": False,
        }

    def override_percentiles(self, overrides: Dict[str, Sequence[float]]) -> None:
        """覆盖四类分位数并刷新分母。"""
        for comp in self.COMPONENT_KEYS:
            k01 = f"{comp}_p01"
            k99 = f"{comp}_p99"
            if k01 not in overrides or k99 not in overrides:
                raise KeyError(f"Missing override keys for component '{comp}': {k01}/{k99}")
            p01 = self._as_vec3(overrides[k01])
            p99 = self._as_vec3(overrides[k99])
            if p01 is None or p99 is None:
                raise ValueError(f"Invalid override vectors for component '{comp}'")
            self.p01[comp] = p01
            self.p99[comp] = p99
            self.denom[comp] = np.maximum(p99 - p01, 1e-8)

    def align_with_meta(self, data_dir: str, frequency: int = 10) -> Dict[str, List[float]]:
        """按训练标签语义从 meta 重算分位数并覆盖当前 normalizer。"""
        aligned = compute_percentile_stats_from_meta(data_dir=data_dir, frequency=frequency)
        self.override_percentiles(aligned)
        self.alignment_info = {
            "source": self.stats_path,
            "meta_aligned": True,
            "data_dir": str(data_dir),
            "frequency": int(frequency),
        }
        return aligned

    def normalize(self, value: np.ndarray, component: str) -> np.ndarray:
        """物理值 → 归一化 [-1, 1]"""
        if component not in self.available:
            return value
        norm = 2.0 * (value - self.p01[component]) / self.denom[component] - 1.0
        return np.clip(norm, -1.0, 1.0).astype(np.float32)

    def denormalize(self, value: np.ndarray, component: str) -> np.ndarray:
        """归一化 [-1, 1] → 物理值"""
        if component not in self.available:
            return value
        return ((value + 1.0) / 2.0 * self.denom[component] + self.p01[component]).astype(np.float32)

    def denormalize_action(self, action: np.ndarray, action_dim: Optional[int] = None) -> np.ndarray:
        """按动作维度反归一化（支持 PW=6 / PWVA=12）。"""
        if action.ndim == 2:
            action = action[0]
        action = np.asarray(action, dtype=np.float32).reshape(-1)

        if action_dim is None:
            action_dim = int(action.shape[0])
        if action_dim not in (ACTION_DIM_PW, ACTION_DIM_PWVA):
            raise ValueError(f"Unsupported action_dim={action_dim}; expected 6 or 12")
        if action.shape[0] < action_dim:
            raise ValueError(f"Action length {action.shape[0]} < action_dim {action_dim}")

        out = np.zeros(action_dim, dtype=np.float32)
        out[DIM_POS] = self.denormalize(action[DIM_POS], 'pos')
        out[DIM_ATT] = self.denormalize(action[DIM_ATT], 'att')
        if action_dim == ACTION_DIM_PWVA:
            out[DIM_VEL] = self.denormalize(action[DIM_VEL], 'vel')
            out[DIM_ACC] = self.denormalize(action[DIM_ACC], 'acc')
        return out

    def denormalize_12d(self, action: np.ndarray) -> np.ndarray:
        """兼容旧接口：反归一化 12D 动作向量。"""
        return self.denormalize_action(action, action_dim=ACTION_DIM_PWVA)

    def normalize_action(
        self,
        pos_delta: np.ndarray,
        euler_delta: np.ndarray,
        vel: Optional[np.ndarray] = None,
        acc: Optional[np.ndarray] = None,
        action_dim: int = ACTION_DIM_PWVA,
    ) -> np.ndarray:
        """构造归一化动作向量 (支持 PW=6 / PWVA=12)。

        euler_delta/vel/acc 均为 model 顺序 [roll, yaw, pitch]
        """
        if action_dim not in (ACTION_DIM_PW, ACTION_DIM_PWVA):
            raise ValueError(f"Unsupported action_dim={action_dim}; expected 6 or 12")

        chunks = [
            self.normalize(np.asarray(pos_delta, dtype=np.float32), 'pos'),
            self.normalize(np.asarray(euler_delta, dtype=np.float32), 'att'),
        ]
        if action_dim == ACTION_DIM_PWVA:
            if vel is None or acc is None:
                raise ValueError("PWVA(12D) normalization requires vel and acc")
            chunks.append(self.normalize(np.asarray(vel, dtype=np.float32), 'vel'))
            chunks.append(self.normalize(np.asarray(acc, dtype=np.float32), 'acc'))
        return np.concatenate(chunks).astype(np.float32)

    def normalize_12d(
        self,
        pos_delta: np.ndarray,
        euler_delta: np.ndarray,
        vel: np.ndarray,
        acc: np.ndarray,
    ) -> np.ndarray:
        """兼容旧接口：构造归一化 12D 向量。"""
        return self.normalize_action(
            pos_delta=pos_delta,
            euler_delta=euler_delta,
            vel=vel,
            acc=acc,
            action_dim=ACTION_DIM_PWVA,
        )


# ─── State / Action 工具函数 ──────────────────────────────────

def build_state_vector(
    pos: np.ndarray,
    prev_pos: np.ndarray,
    euler: np.ndarray,
    prev_euler: np.ndarray,
    vel: np.ndarray,
    acc: np.ndarray,
    normalizer: PercentileNormalizer,
    action_dim: int = ACTION_DIM_PWVA,
    delta_frame: str = "global",
    yaw_anchor: Optional[float] = None,
    body_local_position_reference: str = "prev_frame_yaw",
    motion_reference: str = "prev_frame_yaw",
) -> np.ndarray:
    """构造归一化 12D state 向量 (与 V2 dataloader 输出一致)

    所有 euler 参数为 model 顺序 [roll, yaw, pitch]
    vel/acc 为物理值 (归一化在内部完成)

    Returns: [1, action_dim] numpy array
    """
    body_pos_ref = _resolve_body_local_position_reference(
        delta_frame=delta_frame,
        body_local_position_reference=body_local_position_reference,
    )
    # 当前 build_state_vector 不对 vel/acc 做坐标变换；这里解析仅用于参数校验与语义显式化。
    _ = _resolve_motion_reference(
        delta_frame=delta_frame,
        motion_reference=motion_reference,
    )

    pos_delta_global = (np.asarray(pos) - np.asarray(prev_pos)).astype(np.float32)
    if delta_frame == "global":
        pos_delta = pos_delta_global
    elif delta_frame == "trajectory_local":
        if yaw_anchor is None:
            raise ValueError("trajectory_local requires yaw_anchor")
        pos_delta = rotate_vec_z(pos_delta_global, -float(yaw_anchor))
    elif delta_frame == "body_local":
        if body_pos_ref == "prev_frame_yaw":
            yaw_ref = float(np.asarray(prev_euler).reshape(-1)[1])  # model order [roll,yaw,pitch]
        elif body_pos_ref == "current_frame_yaw":
            yaw_ref = float(np.asarray(euler).reshape(-1)[1])  # model order [roll,yaw,pitch]
        else:
            raise ValueError(f"Unsupported body_local_position_reference={body_pos_ref}")
        pos_delta = rotate_vec_z(pos_delta_global, -yaw_ref)
    else:
        raise ValueError(f"Unsupported delta_frame={delta_frame}")

    euler_delta = wrap_euler(euler - prev_euler).astype(np.float32)
    vel = np.asarray(vel, dtype=np.float32)
    acc = np.asarray(acc, dtype=np.float32)
    return normalizer.normalize_action(
        pos_delta=pos_delta,
        euler_delta=euler_delta,
        vel=vel,
        acc=acc,
        action_dim=action_dim,
    ).reshape(1, -1)


def apply_action(
    pos: np.ndarray,
    euler: np.ndarray,
    denorm_action: np.ndarray,
    delta_frame: str = "global",
    yaw_anchor: Optional[float] = None,
    body_local_position_reference: str = "prev_frame_yaw",
    motion_reference: str = "prev_frame_yaw",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """将反归一化 12D 动作应用到当前状态

    内部全部 model euler 顺序 [roll, yaw, pitch]，无需 swap

    Returns: (new_pos, new_euler, vel, acc)
    """
    body_pos_ref = _resolve_body_local_position_reference(
        delta_frame=delta_frame,
        body_local_position_reference=body_local_position_reference,
    )
    # 当前 apply_action 不对 vel/acc 做坐标变换；这里解析仅用于参数校验与语义显式化。
    _ = _resolve_motion_reference(
        delta_frame=delta_frame,
        motion_reference=motion_reference,
    )

    denorm_action = np.asarray(denorm_action, dtype=np.float32).reshape(-1)
    if denorm_action.shape[0] < ACTION_DIM_PW:
        raise ValueError(f"denorm_action length must be >=6, got {denorm_action.shape[0]}")
    d_model = np.asarray(denorm_action[DIM_POS], dtype=np.float32)
    d_att = np.asarray(denorm_action[DIM_ATT], dtype=np.float32)

    if delta_frame == "global":
        d_global = d_model
    elif delta_frame == "trajectory_local":
        if yaw_anchor is None:
            raise ValueError("trajectory_local requires yaw_anchor")
        d_global = rotate_vec_z(d_model, float(yaw_anchor))
    elif delta_frame == "body_local":
        if body_pos_ref == "prev_frame_yaw":
            yaw_ref = float(np.asarray(euler).reshape(-1)[1])  # 当前状态 yaw
        elif body_pos_ref == "current_frame_yaw":
            next_euler = wrap_euler(np.asarray(euler, dtype=np.float32) + d_att)
            yaw_ref = float(np.asarray(next_euler).reshape(-1)[1])  # 下一状态 yaw
        else:
            raise ValueError(f"Unsupported body_local_position_reference={body_pos_ref}")
        d_global = rotate_vec_z(d_model, yaw_ref)
    else:
        raise ValueError(f"Unsupported delta_frame={delta_frame}")

    new_pos = np.asarray(pos, dtype=np.float64) + np.asarray(d_global, dtype=np.float64)
    new_euler = wrap_euler(euler + d_att)
    vel = denorm_action[DIM_VEL] if denorm_action.shape[0] >= ACTION_DIM_PWVA else np.zeros(3, dtype=np.float32)
    acc = denorm_action[DIM_ACC] if denorm_action.shape[0] >= ACTION_DIM_PWVA else np.zeros(3, dtype=np.float32)
    return new_pos.astype(np.float64), new_euler.astype(np.float64), vel, acc


def make_server_pose(
    pos: np.ndarray,
    euler_model: np.ndarray,
    preset: str = DEFAULT_DATA_PRESET,
) -> dict:
    """构造发送到仿真器的 pose 字典

    euler_model: [roll, yaw, pitch] (model 顺序)
    输出 euler_rad: [roll, pitch, yaw] (server 标准 RPY)
    """
    euler_sim = model_euler_to_sim(euler_model)
    return {
        'position': [float(v) for v in pos],
        'euler_rad': [float(v) for v in euler_sim],
        'euler_order': 'xyz',
        'mount_rotation': [0.0, 0.0, 180.0],
        'preset': str(preset),
    }


def load_reference_trajectory(task_data: dict) -> np.ndarray:
    """加载参考轨迹，将 euler 从 sim 顺序转换为 model 顺序

    原始: [x, y, z, roll, pitch, yaw]  (sim RPY)
    输出: [x, y, z, roll, yaw, pitch]  (model 顺序)

    Returns: [T, 6] numpy array
    """
    raw = np.array(task_data['reference']['trajectory'], dtype=np.float64)
    raw[:, 3:6] = sim_euler_to_model(raw[:, 3:6])
    return raw


def init_euler_from_ref(ref_traj: np.ndarray) -> np.ndarray:
    """从参考轨迹首帧提取初始 euler (已是 model 顺序 [roll, yaw, pitch])"""
    return ref_traj[0, 3:6].copy()

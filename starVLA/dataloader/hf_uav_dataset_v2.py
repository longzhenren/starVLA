# Copyright 2026 UAV-VLA Amur@BUAA-ColaLAB
# HuggingFace UAV Dataset Loader V2 - Disk Backend (Map-style)

import os
import json
import math
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field
from PIL import Image
import torch
from torch.utils.data import Dataset

@dataclass
class GlobalNormalizationStats:
    """Global normalization statistics for all action components."""
    vel_mean: np.ndarray = None  # [3]
    vel_std: np.ndarray = None   # [3]
    acc_mean: np.ndarray = None  # [3]
    acc_std: np.ndarray = None   # [3]

    vel_p01: np.ndarray = None   # [3]
    vel_p99: np.ndarray = None   # [3]
    acc_p01: np.ndarray = None   # [3]
    acc_p99: np.ndarray = None   # [3]

    pos_p01: np.ndarray = None   # [3] position delta percentiles
    pos_p99: np.ndarray = None   # [3]
    att_p01: np.ndarray = None   # [3] attitude delta percentiles (roll, yaw, pitch) — JSON meta顺序
    att_p99: np.ndarray = None   # [3]

    def to_dict(self) -> Dict:
        d = {}
        for key in ['vel_mean', 'vel_std', 'acc_mean', 'acc_std',
                     'vel_p01', 'vel_p99', 'acc_p01', 'acc_p99',
                     'pos_p01', 'pos_p99', 'att_p01', 'att_p99']:
            val = getattr(self, key)
            d[key] = val.tolist() if val is not None else None
        return d

    @classmethod
    def from_dict(cls, data: Dict) -> 'GlobalNormalizationStats':
        required = [
            "vel_mean", "vel_std", "vel_p01", "vel_p99",
            "acc_mean", "acc_std", "acc_p01", "acc_p99",
            "pos_p01", "pos_p99", "att_p01", "att_p99",
        ]
        missing = [k for k in required if k not in data]
        if missing:
            raise KeyError(
                f"stats file missing required keys: {missing}. "
                "Expected unified flat format from rebuild_training_meta_from_csv.py"
            )

        def get_arr(key: str) -> np.ndarray:
            arr = np.array(data[key], dtype=np.float32).reshape(-1)
            if arr.size < 3:
                raise ValueError(f"Invalid stats vector for '{key}': expected length>=3, got {arr.size}")
            return arr[:3]

        return cls(
            vel_mean=get_arr("vel_mean"),
            vel_std=get_arr("vel_std"),
            acc_mean=get_arr("acc_mean"),
            acc_std=get_arr("acc_std"),
            vel_p01=get_arr("vel_p01"),
            vel_p99=get_arr("vel_p99"),
            acc_p01=get_arr("acc_p01"),
            acc_p99=get_arr("acc_p99"),
            pos_p01=get_arr("pos_p01"),
            pos_p99=get_arr("pos_p99"),
            att_p01=get_arr("att_p01"),
            att_p99=get_arr("att_p99"),
        )
        
@dataclass
class HFUAVDatasetConfig:
    """Configuration for HuggingFace UAV Dataset V2."""
    dataset_name: str = "AmurBear/uav-flow3"
    data_dir: str = "" # 必须提供本地处理后的数据路径
    hf_token: Optional[str] = None
    split: str = "train"
    streaming: bool = False # Disk模式下不再使用streaming

    # Temporal configuration
    horizon: int = 16  # Prediction horizon H
    history_window: int = 4  # Historical action window K
    stride: int = 1  # Sliding window stride

    # Image configuration
    image_size: Tuple[int, int] = (224, 224)
    use_depth: bool = False

    # Data configuration
    max_samples: Optional[int] = None
    output_mode: str = "PWVA"  # Output mode: PW (6D) or PWVA (12D)
    shuffle_trajectories: bool = True # Map-style dataset 支持原生 Shuffle
    
    # Frequency configuration (New!)
    frequency: int = 10 # 20 or 10

    # Delta mode configuration
    use_delta_pos: bool = True  # Use position delta
    use_delta_att: bool = True  # Use attitude delta

    # Padding and normalization
    enable_tail_padding: bool = True  # Enable padding for trajectory tail
    filter_all_masked_samples: bool = True  # Drop samples whose action_mask is all zeros
    normalize_actions: bool = True  # Apply normalization to vel/acc
    global_stats: Optional[GlobalNormalizationStats] = None  # Pre-computed stats
    # 统一归一化方案：percentile (1%/99%) → [-1, 1]
    norm_method: str = "percentile"


class HFUAVDatasetV2(Dataset):
    """
    HuggingFace UAV Dataset V2 - Disk Backend.
    
    Reads processed data from disk (images/ + meta_Xhz/).
    Supports random access and shuffling via torch.utils.data.Dataset.
    """
    _ALIGNED_STATS_CACHE: Dict[Tuple[str, int], Dict[str, np.ndarray]] = {}

    def __init__(self, config: HFUAVDatasetConfig, cache_samples: bool = False):
        super().__init__()
        self.config = config
        
        # 强制更新核心参数以匹配 config
        self.K = config.history_window
        self.H = config.horizon
        self.hz = getattr(config, 'frequency', 20)
        self.suffix = f"_{self.hz}hz"
        if getattr(self.config, "norm_method", "percentile") != "percentile":
            print("[HFUAVDatasetV2] Warning: only percentile normalization is supported; forcing norm_method='percentile'.")
            self.config.norm_method = "percentile"
        
        print(f"[HFUAVDatasetV2] Initializing Disk Dataset with Frequency: {self.hz}Hz")
        print(f"[HFUAVDatasetV2] Data Dir: {config.data_dir}")

        if not config.data_dir or not os.path.exists(config.data_dir):
            raise ValueError(f"Data directory does not exist: {config.data_dir}")

        # 1. 加载 Index Map
        index_filename = f"index_map{self.suffix}.json"
        index_path = os.path.join(config.data_dir, index_filename)
        if not os.path.exists(index_path):
             raise FileNotFoundError(f"Index file missing: {index_path}. Please run restructure_dataset.py first.")
             
        print(f"[HFUAVDatasetV2] Loading index from {index_filename}...")
        with open(index_path, "r") as f:
            self.index_map = json.load(f)

        # 2. 预加载元数据 (Meta Cache)
        # 将所有 JSON 加载到内存，避免 getitem 时频繁打开小文件
        self.meta_cache = {}
        meta_dirname = f"meta{self.suffix}"
        meta_dir = os.path.join(config.data_dir, meta_dirname)
        print(f"[HFUAVDatasetV2] Pre-loading metadata from: {meta_dirname}...")
        
        # 只加载需要的轨迹
        needed_ids = set(x["traj_id"] for x in self.index_map)
        for tid in needed_ids:
            path = os.path.join(meta_dir, f"{tid}.json")
            if os.path.exists(path):
                with open(path, "r") as f:
                    self.meta_cache[tid] = json.load(f)
            else:
                print(f"Warning: Meta file missing for {tid}")

        if self.config.filter_all_masked_samples:
            original_count = len(self.index_map)
            self.index_map = self._filter_index_map_for_nonempty_future(self.index_map)
            dropped = original_count - len(self.index_map)
            if dropped > 0:
                print(
                    f"[HFUAVDatasetV2] Filtered {dropped}/{original_count} all-masked tail samples "
                    "(no valid future frame)."
                )
            if not self.index_map:
                raise RuntimeError(
                    "All samples were filtered out as all-masked. "
                    "Please check index_map/meta consistency."
                )

        # 3. 加载/设置 全局统计量
        self.global_stats = None
        if config.global_stats is None:
            stats_filename = f"stats{self.suffix}.json"
            stats_path = os.path.join(config.data_dir, stats_filename)
            if os.path.exists(stats_path):
                print(f"[HFUAVDatasetV2] Loading stats from {stats_filename}")
                with open(stats_path, 'r') as f:
                    self.global_stats = GlobalNormalizationStats.from_dict(json.load(f))
                    self.config.global_stats = self.global_stats
            else:
                if self.config.normalize_actions:
                    raise FileNotFoundError(
                        f"Stats file missing: {stats_path}. "
                        "Normalization is enabled and requires unified stats_{hz}hz.json."
                    )
        else:
            self.global_stats = config.global_stats

        if self.config.normalize_actions and self.global_stats is None:
            raise RuntimeError(
                "normalize_actions=True but global_stats is None. "
                "Please provide unified stats file or preloaded GlobalNormalizationStats."
            )

        if self.config.normalize_actions and self.global_stats is not None:
            self._align_global_stats_with_meta()

        print(f"[HFUAVDatasetV2] Ready. Total samples: {len(self.index_map)}")

    def __len__(self):
        # 支持 max_samples 截断
        if self.config.max_samples:
            return min(len(self.index_map), self.config.max_samples)
        return len(self.index_map)

    def _filter_index_map_for_nonempty_future(self, index_map: List[Dict]) -> List[Dict]:
        """
        Keep only samples with at least one valid future step.
        This prevents fully-masked action targets (all action_mask == 0).
        """
        filtered = []
        for info in index_map:
            traj_id = info.get("traj_id")
            curr_idx = int(info.get("list_idx", -1))
            frames = self.meta_cache.get(traj_id)
            if not isinstance(frames, list):
                continue
            if curr_idx < 0:
                continue
            if curr_idx + 1 >= len(frames):
                continue
            filtered.append(info)
        return filtered

    def _detect_delta_frame_from_meta_cache(self) -> str:
        for frames in self.meta_cache.values():
            if not isinstance(frames, list) or not frames:
                continue
            cfg = frames[0].get("delta_config", {})
            if not isinstance(cfg, dict):
                continue
            frame = cfg.get("position_frame")
            if frame in ("global", "trajectory_local", "body_local"):
                return frame
        raise RuntimeError(
            "Cannot detect delta_frame from meta cache. "
            "Expected frame[0].delta_config.position_frame in {'global','trajectory_local','body_local'}."
        )

    def _compute_meta_aligned_percentiles(self) -> Dict[str, np.ndarray]:
        cache_key = (os.path.abspath(self.config.data_dir), int(self.hz))
        cached = self._ALIGNED_STATS_CACHE.get(cache_key)
        if cached is not None:
            return {k: np.array(v, dtype=np.float32).copy() for k, v in cached.items()}

        pos_list = []
        att_list = []
        vel_list = []
        acc_list = []

        for frames in self.meta_cache.values():
            if not isinstance(frames, list) or len(frames) < 2:
                continue
            for i in range(1, len(frames)):
                frame = frames[i]
                traj = self._frame_payload(frame)
                delta = self._frame_delta(frame)
                pos_list.append(self._get_vec3(delta, "pos"))
                att_list.append(self._get_vec3(delta, "euler"))
                vel_list.append(self._get_vec3(traj, "linvel"))
                acc_list.append(self._get_vec3(traj, "linacc"))

        if not pos_list:
            raise RuntimeError("Failed to compute meta-aligned percentiles: no valid delta samples found.")

        arr_pos = np.asarray(pos_list, dtype=np.float32)
        arr_att = np.asarray(att_list, dtype=np.float32)
        arr_vel = np.asarray(vel_list, dtype=np.float32)
        arr_acc = np.asarray(acc_list, dtype=np.float32)

        def _p(arr: np.ndarray, q: float) -> np.ndarray:
            return np.percentile(arr, q, axis=0).astype(np.float32)

        aligned = {
            "pos_p01": _p(arr_pos, 1.0),
            "pos_p99": _p(arr_pos, 99.0),
            "att_p01": _p(arr_att, 1.0),
            "att_p99": _p(arr_att, 99.0),
            "vel_p01": _p(arr_vel, 1.0),
            "vel_p99": _p(arr_vel, 99.0),
            "acc_p01": _p(arr_acc, 1.0),
            "acc_p99": _p(arr_acc, 99.0),
        }
        self._ALIGNED_STATS_CACHE[cache_key] = {k: v.copy() for k, v in aligned.items()}
        return aligned

    def _align_global_stats_with_meta(self) -> None:
        delta_frame = self._detect_delta_frame_from_meta_cache()
        aligned = self._compute_meta_aligned_percentiles()

        old_pos_p01 = self.global_stats.pos_p01.copy()
        old_pos_p99 = self.global_stats.pos_p99.copy()

        self.global_stats.pos_p01 = aligned["pos_p01"]
        self.global_stats.pos_p99 = aligned["pos_p99"]
        self.global_stats.att_p01 = aligned["att_p01"]
        self.global_stats.att_p99 = aligned["att_p99"]
        self.global_stats.vel_p01 = aligned["vel_p01"]
        self.global_stats.vel_p99 = aligned["vel_p99"]
        self.global_stats.acc_p01 = aligned["acc_p01"]
        self.global_stats.acc_p99 = aligned["acc_p99"]
        self.config.global_stats = self.global_stats

        pos_shift = float(np.linalg.norm(self.global_stats.pos_p01 - old_pos_p01) +
                          np.linalg.norm(self.global_stats.pos_p99 - old_pos_p99))
        print(
            f"[HFUAVDatasetV2] Stats aligned from meta (delta_frame={delta_frame}, hz={self.hz}, "
            f"pos_shift_l2_sum={pos_shift:.6f})"
        )

    def _wrap_angle(self, angle: float) -> float:
        """Wrap angle to [-pi, pi] range."""
        return (angle + math.pi) % (2 * math.pi) - math.pi

    def _normalize_value(self, val_array: np.ndarray, key: str) -> np.ndarray:
        """Percentile normalization: map physical value to [-1, 1]."""
        if not self.config.normalize_actions or self.global_stats is None:
            return val_array

        p01 = getattr(self.global_stats, f"{key}_p01")
        p99 = getattr(self.global_stats, f"{key}_p99")
        if p01 is not None and p99 is not None:
            denom = p99 - p01
            denom = np.where(denom < 1e-8, 1e-8, denom)
            norm_val = 2.0 * (val_array - p01) / denom - 1.0
            return np.clip(norm_val, -1.0, 1.0)

        return val_array

    @staticmethod
    def _frame_payload(frame_meta: Dict) -> Dict:
        """Get strict per-frame trajectory payload from meta."""
        if not isinstance(frame_meta, dict):
            raise TypeError(f"frame_meta must be dict, got: {type(frame_meta)}")
        traj = frame_meta.get("trajectory")
        if not isinstance(traj, dict):
            raise KeyError("Missing required 'trajectory' dict in frame_meta.")
        return traj

    @staticmethod
    def _frame_delta(frame_meta: Dict) -> Dict:
        """Get strict per-frame delta payload from meta."""
        if not isinstance(frame_meta, dict):
            raise TypeError(f"frame_meta must be dict, got: {type(frame_meta)}")
        delta = frame_meta.get("delta")
        if not isinstance(delta, dict):
            raise KeyError("Missing required 'delta' dict in frame_meta.")
        return delta

    @staticmethod
    def _get_vec3(payload: Dict, key: str) -> np.ndarray:
        val = payload.get(key)
        if val is None or len(val) < 3:
            raise KeyError(f"Missing or invalid field '{key}' in frame payload")
        return np.array(val[:3], dtype=np.float32)

    @classmethod
    def _get_delta_vec3(cls, frame_meta: Dict, key: str) -> np.ndarray:
        delta = cls._frame_delta(frame_meta)
        val = delta.get(key)
        if val is None or len(val) < 3:
            raise KeyError(f"Missing or invalid delta field '{key}' in frame_meta['delta']")
        return np.array(val[:3], dtype=np.float32)

    @staticmethod
    def _get_euler_ryp(payload: Dict) -> np.ndarray:
        if "euler" in payload and payload["euler"] is not None and len(payload["euler"]) >= 3:
            return np.array(payload["euler"][:3], dtype=np.float32)
        raise KeyError("Missing Euler angles in frame payload (required key: 'euler' in [roll,yaw,pitch]).")
    
    def _extract_component(self, frame_meta: Dict, prev_frame_meta: Optional[Dict] = None) -> List[float]:
        """
        Extract state/action component with Delta and Normalization.

        PWVA output vector (12D):
          Index:  [0   1   2  |  3     4     5      |  6   7   8  |  9   10  11 ]
          含义:   [Δx  Δy  Δz |  Δroll Δyaw  Δpitch |  vx  vy  vz |  ax  ay  az ]
          来源:   ----pos----   ----JSON euler 顺序----  ---linvel---  ---linacc---

        ⚠️ att 维度顺序 = JSON meta 的 euler 字段 = [roll, yaw, pitch]
           这与标准 RPY [roll, pitch, yaw] 不同！pitch 和 yaw 互换了！
           推理时 apply_action 必须做 yaw/pitch 交换:
             eval_euler[0] (roll)  += model_output[3] (Δroll)
             eval_euler[1] (pitch) += model_output[5] (Δpitch)
             eval_euler[2] (yaw)   += model_output[4] (Δyaw)
           参见: starVLA/utils/euler_conventions.py

        All 12 dimensions are percentile-normalized to [-1, 1] when
        normalize_actions=True and global_stats contains the relevant
        percentile statistics.
        """
        components = []

        curr = self._frame_payload(frame_meta)
        _ = prev_frame_meta  # kept for call-site compatibility; deltas come from frame_meta['delta']

        # 1. Position (delta or absolute)
        if self.config.use_delta_pos:
            pos = self._get_delta_vec3(frame_meta, "pos")
        else:
            pos = self._get_vec3(curr, "pos")
        pos = self._normalize_value(pos, 'pos')
        components.extend(pos.tolist() if isinstance(pos, np.ndarray) else pos)

        # 2. Attitude — euler angles in JSON meta order: (roll, yaw, pitch)
        if self.config.output_mode in ["PW", "PWVA"]:
            if self.config.use_delta_att:
                att = self._get_delta_vec3(frame_meta, "euler")
                att = np.array([self._wrap_angle(float(a)) for a in att], dtype=np.float32)
            else:
                att = self._get_euler_ryp(curr)
            att = att[:3]
            att = self._normalize_value(att, 'att')
            components.extend(att.tolist() if isinstance(att, np.ndarray) else att)

        # 3. Velocity
        if self.config.output_mode in ["PWVA"]:
            vel = self._get_vec3(curr, "linvel")
            vel = self._normalize_value(vel, 'vel')
            components.extend(vel.tolist() if isinstance(vel, np.ndarray) else vel)

        # 4. Acceleration
        if self.config.output_mode in ["PWVA"]:
            acc = self._get_vec3(curr, "linacc")
            acc = self._normalize_value(acc, 'acc')
            components.extend(acc.tolist() if isinstance(acc, np.ndarray) else acc)

        return components

    @staticmethod
    def _vec3_to_list(payload: Dict, key: str) -> Optional[List[float]]:
        """Best-effort extract vec3 as python float list."""
        if not isinstance(payload, dict):
            return None
        val = payload.get(key)
        if val is None or len(val) < 3:
            return None
        return [float(val[0]), float(val[1]), float(val[2])]

    def _build_prompt_context(self, frames_list: List[Dict], curr_idx: int) -> Dict:
        """
        Build compact global context for VLM prompt injection.
        This context is purely auxiliary text conditioning and does not affect
        the numeric action/state tensors used for supervision.
        """
        first_idx = 0
        first_meta = frames_list[first_idx] if frames_list else {}
        curr_meta = frames_list[curr_idx]
        first_traj = self._frame_payload(first_meta) if first_meta else {}
        curr_traj = self._frame_payload(curr_meta)
        first_timestamp = float(first_meta.get("timestamp", 0.0)) if isinstance(first_meta, dict) else 0.0
        curr_timestamp = float(curr_meta.get("timestamp", 0.0)) if isinstance(curr_meta, dict) else 0.0
        # Goal reached status:
        # 1) Prefer explicit per-frame flag if available.
        # 2) Fallback to terminal frame flag (only true at final frame).
        explicit_flag = None
        for key in ("goal_reached", "reached_goal", "success", "is_success", "done", "terminal"):
            if key in curr_meta:
                explicit_flag = bool(curr_meta.get(key))
                break
        if explicit_flag is None:
            goal_reached = bool(curr_idx >= (len(frames_list) - 1))
        else:
            goal_reached = explicit_flag

        hist_start = max(0, curr_idx - self.K)
        history_frames = []
        for i in range(hist_start, curr_idx):
            h_meta = frames_list[i]
            hist_traj = self._frame_payload(frames_list[i])
            history_frames.append(
                {
                    "frame_idx": int(i),
                    "timestamp": float(h_meta.get("timestamp", 0.0)) if isinstance(h_meta, dict) else 0.0,
                    "trajectory": {
                        "pos": self._vec3_to_list(hist_traj, "pos"),
                        "euler": self._vec3_to_list(hist_traj, "euler"),  # [roll, yaw, pitch]
                        "linvel": self._vec3_to_list(hist_traj, "linvel"),
                        "linacc": self._vec3_to_list(hist_traj, "linacc"),
                    },
                }
            )

        return {
            "frame_idx": int(curr_idx),
            "timestamp": curr_timestamp,
            "takeoff_start_timestamp": first_timestamp,
            "first_frame": {
                "timestamp": first_timestamp,
                "trajectory": {
                    "pos": self._vec3_to_list(first_traj, "pos"),
                    "euler": self._vec3_to_list(first_traj, "euler"),  # [roll, yaw, pitch]
                    "linvel": self._vec3_to_list(first_traj, "linvel"),
                    "linacc": self._vec3_to_list(first_traj, "linacc"),
                }
            },
            "current_frame": {
                "timestamp": curr_timestamp,
                "trajectory": {
                    "pos": self._vec3_to_list(curr_traj, "pos"),
                    "euler": self._vec3_to_list(curr_traj, "euler"),  # [roll, yaw, pitch]
                    "linvel": self._vec3_to_list(curr_traj, "linvel"),
                    "linacc": self._vec3_to_list(curr_traj, "linacc"),
                }
            },
            "goal_reached": goal_reached,
            "history_global": history_frames,
        }

    def __getitem__(self, idx):
        """Random access to samples."""
        # 1. 获取索引信息
        info = self.index_map[idx]
        traj_id = info["traj_id"]
        curr_idx = info["list_idx"]       # 在 meta list 中的索引
        frame_idx_real = info["frame_idx"] # 真实图片文件名 ID
        
        frames_list = self.meta_cache[traj_id]
        
        # 2. 加载 RGB 图像 (共享目录 images/)
        img_path = os.path.join(self.config.data_dir, "images", traj_id, f"{frame_idx_real:06d}.jpg")
        try:
            image = Image.open(img_path).convert("RGB")
            # 即使转换脚本Resize过，这里再次确保尺寸，防止意外
            if self.config.image_size and image.size != self.config.image_size:
                image = image.resize(self.config.image_size, Image.BILINEAR)
        except Exception as e:
            print(f"Error loading RGB: {img_path}, {e}")
            # 容错：返回下一个样本
            return self.__getitem__((idx + 1) % len(self))

        # 3. 加载 Depth 图像 (共享目录 depth_images/)
        depth_image = None
        if self.config.use_depth:
            depth_path = os.path.join(self.config.data_dir, "depth_images", traj_id, f"{frame_idx_real:06d}.png")
            if os.path.exists(depth_path):
                try:
                    depth_image = Image.open(depth_path)
                    if self.config.image_size and depth_image.size != self.config.image_size:
                        depth_image = depth_image.resize(self.config.image_size, Image.BILINEAR)
                except Exception as e:
                    print(f"Error loading Depth: {depth_path}, {e}")
            else:
                # 如果配置要求depth但文件缺失，决定是否跳过或padding，这里选择跳过
                return self.__getitem__((idx + 1) % len(self))

        # 4. 构建 State, History, Action
        # 注意：curr_idx 是当前 meta_list (10hz/20hz) 中的索引
        
        # A. Current State [1, D]
        # index_map 保证了 curr_idx >= K
        curr_meta = frames_list[curr_idx]
        prev_meta = frames_list[curr_idx - 1]
        
        state_vec = self._extract_component(curr_meta, prev_meta)
        state = np.array(state_vec, dtype=np.float32).reshape(1, -1)

        # B. History Actions [K, D]
        # 范围: [curr - K, curr)
        hist_vecs = []
        for i in range(curr_idx - self.K, curr_idx):
            h_curr = frames_list[i]
            h_prev = frames_list[i - 1] if i > 0 else None
            hist_vecs.append(self._extract_component(h_curr, h_prev))
        
        history_actions = np.array(hist_vecs, dtype=np.float32)

        # C. Future Actions [H, D]
        # 范围: [curr + 1, curr + H + 1)
        action_vecs = []
        action_mask = []
        
        for i in range(1, self.H + 1):
            fut_idx = curr_idx + i
            
            if fut_idx < len(frames_list):
                # 有效帧
                f_curr = frames_list[fut_idx]
                f_prev = frames_list[fut_idx - 1]
                action_vecs.append(self._extract_component(f_curr, f_prev))
                action_mask.append(1.0)
            else:
                # Padding Logic
                if self.config.enable_tail_padding and action_vecs:
                    action_vecs.append(action_vecs[-1]) # Repeat last
                    action_mask.append(0.0)             # Mask 0
                else:
                    # Fallback (Edge case)
                    zeros = np.zeros(len(state_vec), dtype=np.float32)
                    action_vecs.append(zeros)
                    action_mask.append(0.0)

        action = np.array(action_vecs, dtype=np.float32)
        action_mask = np.array(action_mask, dtype=np.float32)

        # Defensive check: this should be prevented by index-map filtering.
        if float(action_mask.sum()) <= 0.0:
            return self.__getitem__((idx + 1) % len(self))

        # 5. 组装样本 (为了兼容 Collate fn，image 包裹在 list 中)
        sample = {
            "image": [image],          # List[PIL Image]
            "lang": str(curr_meta.get("instruction", "")),
            "state": state,            # [1, D]
            "history_actions": history_actions, # [K, D]
            "action": action,          # [H, D]
            "action_mask": action_mask,# [H]
            "traj_id": traj_id,
            "step_idx": frame_idx_real,
            "prompt_context": self._build_prompt_context(frames_list, curr_idx),
        }
        
        if depth_image is not None:
            sample["depth_image"] = depth_image

        return sample

def hf_uav_collate_fn_v2(batch: List[Dict]) -> Dict:
    """
    Collate function for HF UAV dataset V2.
    Converts PIL images to Tensors and stacks other fields.
    """
    import torch
    from torchvision import transforms

    # 定义图像转换（PIL -> Tensor）
    to_tensor = transforms.ToTensor()

    # 过滤掉整条 future 全被 mask 的样本，避免 batch 出现零监督信号。
    valid_batch = []
    for sample in batch:
        mask = sample.get("action_mask")
        if mask is None:
            valid_batch.append(sample)
            continue
        if isinstance(mask, np.ndarray):
            valid = float(mask.sum()) > 0.0
        elif isinstance(mask, torch.Tensor):
            valid = float(mask.sum().item()) > 0.0
        else:
            valid = float(np.asarray(mask, dtype=np.float32).sum()) > 0.0
        if valid:
            valid_batch.append(sample)

    if not valid_batch:
        raise RuntimeError(
            "hf_uav_collate_fn_v2 received a batch where all samples are fully masked."
        )

    # 初始化输出字典
    collated = {
        "image": [],
        "lang": [],
        "state": [],
        "history_actions": [],
        "action": [],
        "action_mask": [],
        "traj_id": [],
        "step_idx": [],
        "prompt_context": [],
    }

    for sample in valid_batch:
        # 转换图像为tensor
        if "image" in sample and sample["image"]:
            images = sample["image"]
            if isinstance(images, list):
                # 转换每个PIL Image为tensor
                tensor_images = []
                for img in images:
                    if isinstance(img, Image.Image):
                        tensor_images.append(to_tensor(img))
                    else:
                        tensor_images.append(img)
                collated["image"].append(tensor_images)
            else:
                if isinstance(images, Image.Image):
                    collated["image"].append([to_tensor(images)])
                else:
                    collated["image"].append([images])

        # 添加其他字段
        collated["lang"].append(sample["lang"])
        collated["state"].append(torch.from_numpy(sample["state"]))
        collated["history_actions"].append(torch.from_numpy(sample["history_actions"]))
        collated["action"].append(torch.from_numpy(sample["action"]))
        collated["action_mask"].append(torch.from_numpy(sample["action_mask"]))
        collated["traj_id"].append(sample["traj_id"])
        collated["step_idx"].append(sample["step_idx"])
        collated["prompt_context"].append(sample.get("prompt_context", {}))

        # 处理可选的 depth_image
        if "depth_image" in sample and sample["depth_image"] is not None:
            if "depth_image" not in collated:
                collated["depth_image"] = []
            if isinstance(sample["depth_image"], Image.Image):
                collated["depth_image"].append(to_tensor(sample["depth_image"]))
            else:
                collated["depth_image"].append(sample["depth_image"])

    # 合并 tensor 字段
    # 注意：collated["image"] 是 List[List[Tensor]]。
    # 这里我们假设 batch size N, sequence length 1 (current frame).
    # 如果后续模型需要 [N, C, H, W]，取 element [0] 堆叠
    # 如果 collate fn 预期返回 List[List[Tensor]] 给 accelerate，保持原样。
    # 通常做法是堆叠：
    image_tensor_lists = collated["image"]
    # 假设每个sample只有一个curr image, 堆叠为 [N, 1, C, H, W] 或 [N, C, H, W]
    # 这里为了兼容性，保持 List[List[Tensor]] 或者做简单堆叠取决于你的 Trainer 代码
    # 按照原代码逻辑，似乎没有做堆叠，这里我们不对 image 做 stack，保持 List 结构以便调试或后续处理
    # 如果确定需要 stack：
    # collated["image"] = torch.stack([imgs[0] for imgs in image_tensor_lists]) 
    
    collated["state"] = torch.stack(collated["state"], dim=0)
    collated["history_actions"] = torch.stack(collated["history_actions"], dim=0)
    collated["action"] = torch.stack(collated["action"], dim=0)
    collated["action_mask"] = torch.stack(collated["action_mask"], dim=0)

    if "depth_image" in collated and collated["depth_image"]:
        collated["depth_image"] = torch.stack(collated["depth_image"], dim=0)

    return collated

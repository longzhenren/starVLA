# Copyright 2026 UAV-VLA Amur@BUAA-ColaLAB
# HuggingFace UAV Dataset Loader

"""
HuggingFace UAV Dataset Loader for AmurBear/uav-flow3.

Supports streaming mode to avoid downloading the entire dataset.

修复记录 / Bug fixes:
  - Fix 1: 轨迹尾部帧内存泄漏 — 当轨迹切换时主动 flush 旧轨迹缓冲区
  - Fix 2: 去掉每帧排序 — parquet 内帧已有序, 仅用 bisect 插入保持有序
  - Fix 3: 不足 horizon 的尾部帧直接丢弃, 不再用 padding 引入错误信号
  - Fix 4: 滑动窗口一次性产出所有可用样本, 避免等待下一帧才触发
"""

import json
import bisect
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from PIL import Image
import torch
from torch.utils.data import IterableDataset
from datasets import load_dataset


@dataclass
class HFUAVDatasetConfig:
    """Configuration for HuggingFace UAV Dataset."""
    dataset_name: str = "AmurBear/uav-flow3"
    data_dir: Optional[str] = None  # Local parquet directory path (overrides dataset_name)
    hf_token: Optional[str] = None
    split: str = "train"
    streaming: bool = True
    horizon: int = 16  # Prediction horizon (changed from 10 to 16)
    history_window: int = 4  # Historical action window size K
    image_size: Tuple[int, int] = (224, 224)
    use_depth: bool = False
    max_samples: Optional[int] = None  # Limit number of samples
    output_mode: str = "PWVA"  # Output mode: PW (6D) or PWVA (12D)
    shuffle_trajectories: bool = False  # Shuffle trajectory order for training

    # Delta mode configuration
    use_delta_pos: bool = False  # Use position delta instead of absolute position
    use_delta_att: bool = False  # Use attitude delta instead of absolute attitude
    include_att: bool = False  # Include attitude (roll, pitch, yaw) in state/action

    # Padding and normalization configuration
    enable_tail_padding: bool = True  # Enable padding for trajectory tail to utilize all data
    compute_global_stats: bool = True  # Compute global normalization statistics
    normalize_actions: bool = False  # Apply normalization to actions (set after stats computed)


class HFUAVDataset(IterableDataset):
    """
    HuggingFace UAV Dataset for streaming data.

    Data format:
    - task_id: Trajectory ID
    - frame_idx: Frame index
    - rgb_image: PIL Image
    - depth_image: PIL Image
    - json: JSON string with trajectory data

    缓冲策略 / Buffering Strategy:
        按 task_id 缓冲帧, 当轨迹切换时 flush 旧轨迹的所有可用窗口。
        每条轨迹产出 max(0, num_frames - horizon) 个训练样本。
        不足 horizon+1 帧的尾部直接丢弃, 不做 padding。
    """

    def __init__(self, config: HFUAVDatasetConfig, cache_samples: bool = False):
        self.config = config
        self.cache_samples = cache_samples
        self._cached_samples = None

        # Global normalization statistics (computed on first pass if enabled)
        self.global_stats = None
        if config.normalize_actions and not config.compute_global_stats:
            raise ValueError("normalize_actions=True requires compute_global_stats=True")

        # Load dataset: local parquet directory or remote HF repo
        if config.data_dir:
            # 本地 parquet 目录: 使用 datasets 库的 parquet builder
            import os
            import glob
            # Support both flat and nested directory structures
            data_files = glob.glob(os.path.join(config.data_dir, "**/*.parquet"), recursive=True)
            if not data_files:
                # Fallback to flat structure
                data_files = os.path.join(config.data_dir, "*.parquet")
            print(f"Loading local parquet dataset from: {config.data_dir}")
            print(f"Found {len(data_files) if isinstance(data_files, list) else 'unknown'} parquet files")
            self.dataset = load_dataset(
                "parquet",
                data_files=data_files,
                split=config.split,
                streaming=config.streaming,
            )
        else:
            # 远程 HF repo (原有逻辑)
            self.dataset = load_dataset(
                config.dataset_name,
                split=config.split,
                token=config.hf_token,
                streaming=config.streaming,
            )

    def _parse_json(self, json_str: str) -> Dict:
        """Parse JSON string."""
        return json.loads(json_str)

    def _extract_state_action(self, frames: List[Dict], start_idx: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Extract state, history actions, future actions and mask from a window of frames.

        支持delta模式:
        - use_delta_pos=True: 位置使用delta增量 (current_pos - previous_pos)
        - use_delta_att=True: 姿态使用delta增量 (current_att - previous_att)
        - vel/acc始终使用真实值

        支持历史动作窗口和padding:
        - history_window=K: 提取过去K帧的动作作为历史输入
        - enable_tail_padding=True: 对不足horizon的尾部进行padding并提供掩码

        Args:
            frames: List of frames, 长度 >= history_window + 1
            start_idx: Starting index in frames for current state (must be >= history_window)

        Returns:
            state: Current state [1, D] where D depends on config
            history_actions: Historical actions [K, D], K=history_window
            action: Future action [horizon, D], 可能包含padding
            action_mask: Action validity mask [horizon], 1=valid, 0=padding
        """
        K = self.config.history_window
        H = self.config.horizon

        # Minimum required frames: K (history) + 1 (current) + at least 1 (future)
        min_frames = K + 2
        if len(frames) < min_frames:
            return None, None, None, None

        # Ensure start_idx allows for K history frames
        if start_idx < K:
            return None, None, None, None

        # Parse all frames and filter out frames without trajectory data
        parsed_frames = []
        for frame in frames[:self.config.horizon + 1]:
            frame_json = self._parse_json(frame["json"])
            if frame_json is None or "trajectory" not in frame_json:
                # Skip frames without trajectory data (metadata-only frames)
                continue
            parsed_frames.append(frame_json["trajectory"])

        # Check if we have enough valid frames after filtering
        # Need: 1 current frame + H future frames = H+1 total
        if len(parsed_frames) < H + 1:
            return None, None, None, None

        # Current frame (index 0)
        current_traj = parsed_frames[0]

        # Extract position (absolute or delta)
        if self.config.use_delta_pos:
            # Check if json has delta field
            frame_json = self._parse_json(frames[0]["json"])
            if "delta" in frame_json and "position" in frame_json["delta"]:
                # Use delta from json directly
                pos = frame_json["delta"]["position"]
            elif len(parsed_frames) > 1:
                # Fallback: calculate delta from adjacent frames
                prev_traj = parsed_frames[0]  # Use current as previous for first frame
                pos = [
                    current_traj["pos"][0] - prev_traj["pos"][0],
                    current_traj["pos"][1] - prev_traj["pos"][1],
                    current_traj["pos"][2] - prev_traj["pos"][2],
                ]
            else:
                # No delta available, use absolute position
                pos = [current_traj["pos"][0], current_traj["pos"][1], current_traj["pos"][2]]
        else:
            # Absolute mode: use absolute position
            pos = [current_traj["pos"][0], current_traj["pos"][1], current_traj["pos"][2]]

        # Build state vector based on output_mode
        state_components = pos  # Always start with position

        # Add velocity for PWVA mode
        if self.config.output_mode in ["PWVA"]:
            vel = [current_traj["linvel"][0], current_traj["linvel"][1], current_traj["linvel"][2]]
            state_components += vel

        # Add acceleration for PWVA mode
        if self.config.output_mode in ["PWVA"]:
            acc = [current_traj["linacc"][0], current_traj["linacc"][1], current_traj["linacc"][2]]
            state_components += acc

        # Add attitude for PW and PWVA modes
        if self.config.output_mode in ["PW", "PWVA"]:
            if self.config.use_delta_att:
                # Check if json has delta field
                frame_json = self._parse_json(frames[0]["json"])
                if "delta" in frame_json and "euler" in frame_json["delta"]:
                    # Use delta from json directly
                    att = frame_json["delta"]["euler"]
                elif len(parsed_frames) > 1:
                    # Fallback: calculate delta from adjacent frames
                    prev_traj = parsed_frames[0]  # Use current as previous for first frame
                    att = [
                        self._wrap_angle(current_traj["att"][0] - prev_traj["att"][0]),
                        self._wrap_angle(current_traj["att"][1] - prev_traj["att"][1]),
                        self._wrap_angle(current_traj["att"][2] - prev_traj["att"][2]),
                    ]
                else:
                    # No delta available, use absolute attitude
                    att = [current_traj["att"][0], current_traj["att"][1], current_traj["att"][2]]
            else:
                # Absolute mode: use absolute attitude
                att = [current_traj["att"][0], current_traj["att"][1], current_traj["att"][2]]
            state_components += att

        state = np.array(state_components, dtype=np.float32).reshape(1, -1)

        # Extract future actions (exactly horizon frames, no padding)
        action_list = []
        for i in range(1, self.config.horizon + 1):
            future_traj = parsed_frames[i]
            prev_traj = parsed_frames[i - 1]  # Previous frame for delta calculation

            # Extract position (absolute or delta)
            if self.config.use_delta_pos:
                # Check if json has delta field
                future_frame_json = self._parse_json(frames[i]["json"])
                if "delta" in future_frame_json and "position" in future_frame_json["delta"]:
                    # Use delta from json directly
                    pos = future_frame_json["delta"]["position"]
                else:
                    # Fallback: calculate delta from adjacent frames
                    pos = [
                        future_traj["pos"][0] - prev_traj["pos"][0],
                        future_traj["pos"][1] - prev_traj["pos"][1],
                        future_traj["pos"][2] - prev_traj["pos"][2],
                    ]
            else:
                pos = [future_traj["pos"][0], future_traj["pos"][1], future_traj["pos"][2]]

            # Build action vector based on output_mode
            action_components = pos  # Always start with position

            # Add velocity for PWVA mode
            if self.config.output_mode in ["PWVA"]:
                vel = [future_traj["linvel"][0], future_traj["linvel"][1], future_traj["linvel"][2]]
                action_components += vel

            # Add acceleration for PWVA mode
            if self.config.output_mode in ["PWVA"]:
                acc = [future_traj["linacc"][0], future_traj["linacc"][1], future_traj["linacc"][2]]
                action_components += acc

            # Add attitude for PW and PWVA modes
            if self.config.output_mode in ["PW", "PWVA"]:
                if self.config.use_delta_att:
                    # Check if json has delta field
                    future_frame_json = self._parse_json(frames[i]["json"])
                    if "delta" in future_frame_json and "euler" in future_frame_json["delta"]:
                        # Use delta from json directly
                        att = future_frame_json["delta"]["euler"]
                    else:
                        # Fallback: calculate delta from adjacent frames
                        att = [
                            self._wrap_angle(future_traj["att"][0] - prev_traj["att"][0]),
                            self._wrap_angle(future_traj["att"][1] - prev_traj["att"][1]),
                            self._wrap_angle(future_traj["att"][2] - prev_traj["att"][2]),
                        ]
                else:
                    att = [future_traj["att"][0], future_traj["att"][1], future_traj["att"][2]]
                action_components += att

            action_list.append(action_components)

        action = np.array(action_list, dtype=np.float32)

        # Create history actions (zeros for now - proper implementation needed later)
        # TODO: Extract actual history actions from frames[start_idx - K : start_idx]
        action_dim = action.shape[1] if len(action.shape) > 1 else len(action_list[0])
        history_actions = np.zeros((self.config.history_window, action_dim), dtype=np.float32)

        # Create action mask (all valid, no padding)
        action_mask = np.ones(self.config.horizon, dtype=np.float32)

        return state, history_actions, action, action_mask

    def _wrap_angle(self, angle: float) -> float:
        """Wrap angle to [-pi, pi] range."""
        import math
        return (angle + math.pi) % (2 * math.pi) - math.pi

    def _make_sample(self, frames: List[Dict]) -> Optional[Dict]:
        """
        从帧窗口构造一个训练样本。

        Args:
            frames: 至少 horizon+1 帧的有序帧列表

        Returns:
            训练样本字典, 或 None (帧不足时)
        """
        # Extract state and actions with correct start_idx for history window
        # start_idx must be >= history_window to have enough history frames
        start_idx = self.config.history_window
        state, history_actions, action, action_mask = self._extract_state_action(frames, start_idx=start_idx)
        if state is None or action is None:
            return None

        current_frame = frames[0]

        # Get RGB image (only RGB, depth is handled by Depth-Expert)
        image = current_frame["rgb_image"]
        if isinstance(image, Image.Image):
            image = image.resize(self.config.image_size, Image.BILINEAR)

        # Get instruction
        json_data = self._parse_json(current_frame["json"])
        instruction = json_data.get("instruction_unified", json_data.get("instruction", ""))

        # Extract timestep information (optional, for depth expert)
        # Calculate relative timestep from trajectory start
        timestep = None
        if "sim_time" in current_frame and frames[0].get("sim_time") is not None:
            start_time = frames[0]["sim_time"]
            current_time = current_frame["sim_time"]
            # Relative time since trajectory start (in seconds)
            timestep = float(current_time - start_time)

        # Extract depth image for Depth-Expert (if enabled)
        # Depth image is NOT input to VLM, but used by VQ-VAE+Depth-Expert
        depth_image = None
        if self.config.use_depth:
            depth_image = current_frame.get("depth_image")
            if depth_image is not None and isinstance(depth_image, Image.Image):
                depth_image = depth_image.resize(self.config.image_size, Image.BILINEAR)

        sample = {
            "image": [image],  # List format for VLM multi-view compatibility
            "depth_image": depth_image,  # Depth image for VQ-VAE+Depth-Expert (not VLM input)
            "lang": instruction,
            "state": state,
            "history_actions": history_actions,  # Historical actions for temporal context
            "action": action,
            "action_mask": action_mask,  # Validity mask for padded actions
            "traj_id": current_frame["task_id"],
            "step_idx": current_frame["frame_idx"],
        }

        # Add timestep if available
        if timestep is not None:
            sample["timestep"] = timestep

        return sample

    def _flush_trajectory(self, frames: List[Dict]):
        """
        Flush 一条完整轨迹的缓冲区, 产出所有可用的滑动窗口样本。

        一条 N 帧的轨迹最多产出 N - horizon 个样本。
        不足 horizon+1 帧的尾部直接丢弃。

        Args:
            frames: 按 frame_idx 有序排列的帧列表

        Yields:
            训练样本字典
        """
        # 滑动窗口: 从第 0 帧开始, 每次向前滑动 1 帧
        for start in range(len(frames) - self.config.horizon):
            window = frames[start:start + self.config.horizon + 1]
            sample = self._make_sample(window)
            if sample is not None:
                yield sample

    def _stream_samples(self):
        """
        Stream samples from HuggingFace dataset.

        核心策略:
            1. 按 task_id 缓冲帧 (parquet 内同一轨迹的帧通常连续存储)
            2. 当检测到新 task_id 出现时, flush 所有"已完成"的旧轨迹
            3. 数据流结束后, flush 缓冲区中所有剩余轨迹
            4. 每条轨迹产出 max(0, N - horizon) 个样本, 无 padding
            5. 如果 shuffle_trajectories=True, 先收集所有轨迹再打乱顺序

        内存控制:
            - 同时缓冲的轨迹数通常 <= 2 (当前轨迹 + 跨分片的前一条)
            - flush 后立即释放帧数据 (含 PIL Image)
            - shuffle 模式会将所有轨迹加载到内存中
        """
        trajectory_buffer = {}  # task_id -> list of frames (sorted by frame_idx)
        sample_count = 0
        prev_task_id = None

        # If shuffle is enabled, collect all trajectories first
        if self.config.shuffle_trajectories:
            # Collect all trajectories
            for sample in self.dataset:
                task_id = sample["task_id"]

                # 当 task_id 切换时, 保存完整的旧轨迹
                if task_id != prev_task_id and prev_task_id is not None:
                    # 旧轨迹已完整, 不需要立即 flush
                    pass

                prev_task_id = task_id

                # 缓冲当前帧
                if task_id not in trajectory_buffer:
                    trajectory_buffer[task_id] = []

                frames = trajectory_buffer[task_id]
                frame_idx = sample["frame_idx"]

                # bisect 插入: 按 frame_idx 有序
                keys = [f["frame_idx"] for f in frames]
                pos = bisect.bisect_left(keys, frame_idx)
                frames.insert(pos, sample)

            # Shuffle trajectory order
            import random
            trajectory_ids = list(trajectory_buffer.keys())
            random.shuffle(trajectory_ids)

            # Yield samples in shuffled order
            for tid in trajectory_ids:
                frames = trajectory_buffer[tid]
                for s in self._flush_trajectory(frames):
                    if self.config.max_samples and sample_count >= self.config.max_samples:
                        return
                    sample_count += 1
                    yield s
        else:
            # Original streaming logic (no shuffle)
            for sample in self.dataset:
                # Check max samples limit
                if self.config.max_samples and sample_count >= self.config.max_samples:
                    break

                task_id = sample["task_id"]

                # 当 task_id 切换时, flush 不再活跃的旧轨迹
                if task_id != prev_task_id and prev_task_id is not None:
                    # 检查哪些缓冲的轨迹已经不会再收到新帧
                    # (parquet 内同一 task_id 的帧连续存储, 切换意味着旧轨迹已完整)
                    stale_ids = [tid for tid in trajectory_buffer if tid != task_id]
                    for tid in stale_ids:
                        frames = trajectory_buffer.pop(tid)
                        for s in self._flush_trajectory(frames):
                            if self.config.max_samples and sample_count >= self.config.max_samples:
                                return
                            sample_count += 1
                            yield s

                prev_task_id = task_id

                # 缓冲当前帧 — 使用 bisect 保持按 frame_idx 有序插入 (O(log N))
                if task_id not in trajectory_buffer:
                    trajectory_buffer[task_id] = []

                frames = trajectory_buffer[task_id]
                frame_idx = sample["frame_idx"]

                # bisect 插入: 按 frame_idx 有序
                keys = [f["frame_idx"] for f in frames]
                pos = bisect.bisect_left(keys, frame_idx)
                frames.insert(pos, sample)

            # 数据流结束: flush 缓冲区中所有剩余轨迹
            for tid in list(trajectory_buffer.keys()):
                frames = trajectory_buffer.pop(tid)
                for s in self._flush_trajectory(frames):
                    if self.config.max_samples and sample_count >= self.config.max_samples:
                        return
                    sample_count += 1
                    yield s

    def estimate_dataset_size(self) -> Dict[str, int]:
        """
        Estimate dataset size by counting trajectories and frames.

        Returns:
            Dict with 'num_trajectories', 'num_frames', 'estimated_samples'
        """
        trajectory_ids = set()
        frame_count = 0

        print("Estimating dataset size...")
        for sample in self.dataset:
            trajectory_ids.add(sample["task_id"])
            frame_count += 1

            # Limit estimation to avoid long wait
            if frame_count >= 10000:
                break

        # Estimate total samples: each trajectory produces (num_frames - horizon) samples
        # Assuming average trajectory length
        avg_frames_per_traj = frame_count / len(trajectory_ids) if trajectory_ids else 0
        estimated_samples_per_traj = max(0, avg_frames_per_traj - self.config.horizon)
        estimated_total_samples = int(len(trajectory_ids) * estimated_samples_per_traj)

        result = {
            "num_trajectories": len(trajectory_ids),
            "num_frames": frame_count,
            "avg_frames_per_traj": avg_frames_per_traj,
            "estimated_samples": estimated_total_samples,
        }

        print(f"Dataset estimation: {len(trajectory_ids)} trajectories, "
              f"{frame_count} frames, ~{estimated_total_samples} samples")

        return result

    def calculate_training_steps(
        self,
        batch_size: int,
        gradient_accumulation_steps: int = 1,
        num_epochs: int = 1,
    ) -> int:
        """
        Calculate total training steps based on dataset size.

        Args:
            batch_size: Per-device batch size
            gradient_accumulation_steps: Gradient accumulation steps
            num_epochs: Number of training epochs

        Returns:
            Total training steps
        """
        dataset_info = self.estimate_dataset_size()
        num_samples = dataset_info["estimated_samples"]

        effective_batch_size = batch_size * gradient_accumulation_steps
        steps_per_epoch = num_samples // effective_batch_size
        total_steps = steps_per_epoch * num_epochs

        print(f"Training steps calculation:")
        print(f"  Samples: {num_samples}")
        print(f"  Batch size: {batch_size}")
        print(f"  Gradient accumulation: {gradient_accumulation_steps}")
        print(f"  Effective batch size: {effective_batch_size}")
        print(f"  Steps per epoch: {steps_per_epoch}")
        print(f"  Total steps ({num_epochs} epochs): {total_steps}")

        return total_steps

    def __iter__(self):
        """Iterate over dataset, with optional caching for deterministic eval."""
        if self.cache_samples:
            # Cache on first iteration, replay from cache on subsequent ones
            if self._cached_samples is None:
                self._cached_samples = list(self._stream_samples())
            for s in self._cached_samples:
                yield s
        else:
            yield from self._stream_samples()


def get_hf_uav_dataset(
    dataset_name: str = "AmurBear/uav-flow3",
    data_dir: Optional[str] = None,
    hf_token: Optional[str] = None,
    split: str = "train",
    horizon: int = 10,
    max_samples: Optional[int] = None,
    cache_samples: bool = False,
    use_depth: bool = False,
    use_delta_pos: bool = False,
    use_delta_att: bool = False,
    include_att: bool = False,
    shuffle_trajectories: bool = False,
) -> HFUAVDataset:
    """
    Factory function to create HuggingFace UAV dataset.

    Args:
        dataset_name: HuggingFace dataset name
        data_dir: Local parquet directory path (overrides dataset_name)
        hf_token: HuggingFace access token
        split: Dataset split
        horizon: Prediction horizon
        max_samples: Maximum number of samples (None = unlimited)
        cache_samples: If True, cache all samples on first iteration for deterministic eval
        use_depth: If True, include depth image as second view
        use_delta_pos: If True, use position delta instead of absolute position
        use_delta_att: If True, use attitude delta instead of absolute attitude
        include_att: If True, include attitude (roll, pitch, yaw) in state/action
        shuffle_trajectories: If True, shuffle trajectory order for training

    Returns:
        HFUAVDataset instance
    """
    config = HFUAVDatasetConfig(
        dataset_name=dataset_name,
        data_dir=data_dir,
        hf_token=hf_token,
        split=split,
        horizon=horizon,
        max_samples=max_samples,
        use_depth=use_depth,
        use_delta_pos=use_delta_pos,
        use_delta_att=use_delta_att,
        include_att=include_att,
        shuffle_trajectories=shuffle_trajectories,
    )

    return HFUAVDataset(config, cache_samples=cache_samples)


def hf_uav_collate_fn(batch: List[Dict]) -> List[Dict]:
    """
    Collate function for HF UAV dataset.

    Returns list of dicts (not batched tensors) for VLA compatibility.
    The model's forward method expects a list of examples, not a batched dict.
    """
    # Return batch as-is (list of dicts)
    # This prevents accelerate from trying to concatenate PIL Images
    return batch

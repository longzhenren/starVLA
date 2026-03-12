# Copyright 2026 UAV-VLA Amur@BUAA-ColaLAB
# UAV Trajectory Dataset for Vision-Language-Action models

"""
UAV轨迹数据集 — 加载CSV轨迹数据并组装为VLA训练样本

UAVTrajectoryDataset: Main dataset class for UAV trajectory data.

数据流概览 / Data Flow Overview:
    磁盘文件:
        data/{traj_id}/data.csv      — 轨迹观测数据 (obs_pos_*, obs_linvel_*, obs_linacc_* 等)
        data/{traj_id}/images/       — 无人机摄像头图像
        data/{traj_id}/{traj_id}.json — 轨迹元数据和自然语言指令

    加载流程:
        CSV → LocalFrameTransformer (全局坐标 → 局部坐标)
            → StateManager.compose_state() → 当前状态 [1, state_dim]
            → StateManager.compose_action() → 未来动作 [horizon, action_dim]
            → PIL Image + instruction string
            → 返回 VLA 训练样本 dict

    输出样本格式:
        {
            "image":    [PIL.Image]           — 当前帧摄像头图像 (列表, 兼容多图)
            "lang":     str                   — 自然语言导航指令
            "state":    np.ndarray [1, D]     — 当前观测状态向量
            "action":   np.ndarray [H, D]     — 未来 H 步观测轨迹 (ground truth)
            "traj_id":  str                   — 轨迹标识符
            "step_idx": int                   — 轨迹内的时间步索引
        }

    其中 D 取决于 output_mode:
        P:   D=3  (x, y, z)
        PV:  D=6  (x, y, z, vx, vy, vz)
        PVA: D=9  (x, y, z, vx, vy, vz, ax, ay, az)

Features:
- Loads trajectory data from CSV files
  从 CSV 文件加载轨迹数据
- Loads images from image_path column
  从 image_path 列加载摄像头图像
- Loads instructions from JSON files
  从 JSON 文件加载自然语言指令
- Applies local frame transformation
  应用局部坐标系变换 (全局 GPS/世界坐标 → 以起点为原点的局部坐标)
- Composes P/V/A states using StateManager
  使用 StateManager 组合位置/速度/加速度状态向量
- Supports action chunking with configurable horizon
  支持可配置预测步长 (horizon) 的动作分块
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Callable, Literal
from dataclasses import dataclass
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, IterableDataset

from .state_manager import StateManager, StateManagerConfig, create_state_manager
from .local_frame import LocalFrameTransformer
from .instruction_loader import InstructionLoader


@dataclass
class UAVDatasetConfig:
    """
    UAV 轨迹数据集配置。

    Configuration for UAV Trajectory Dataset.
    """
    data_root: str                           # 轨迹数据根目录, 包含多个轨迹子文件夹
    input_mode: str = "PWVA"                 # 状态输入模式 (PW=位置+姿态, PWVA=位置+姿态+速度+加速度)
    output_mode: str = "PWVA"                # 动作输出模式 (同上)
    instr_type: Literal["raw", "unified"] = "unified"  # 指令类型: raw=原始指令, unified=统一格式指令
    horizon: int = 10                        # 动作预测步长 (未来 H 步)
    dt: float = 0.2                          # 时间步长 (秒), 5Hz 采样率
    include_yaw: bool = False                # 是否在状态/动作中包含偏航角
    normalize: bool = True                   # 是否归一化状态/动作
    normalize_mode: str = "minmax"           # 归一化模式: "minmax" 或 "zscore"
    image_size: Tuple[int, int] = (224, 224) # 目标图像尺寸 (宽, 高)
    max_traj_len: int = 200                  # 单条轨迹的最大时间步数
    skip_empty_images: bool = True           # 是否跳过无图像的样本
    cache_images: bool = False               # 是否将图像缓存在内存中
    train_ratio: float = 0.9                 # 训练/验证集划分比例
    seed: int = 42                           # 随机种子 (用于数据划分)


class UAVTrajectoryDataset(Dataset):
    """
    UAV 轨迹 PyTorch 数据集。

    PyTorch Dataset for UAV trajectory data.

    每个样本包含 / Each sample contains:
        - image: List[PIL.Image] — 当前帧摄像头图像 (列表格式, 兼容 VLA 多图输入)
        - lang: str — 自然语言导航指令 (如 "飞到前方的树")
        - state: np.ndarray [1, state_dim] — 当前观测状态向量
        - action: np.ndarray [horizon, action_dim] — 未来 H 步观测轨迹 (ground truth)
        - traj_id: str — 轨迹标识符
        - step_idx: int — 轨迹内的时间步索引
    """

    def __init__(
        self,
        config: UAVDatasetConfig,
        mode: str = "train",
        transform: Optional[Callable] = None,
    ):
        """
        初始化 UAV 轨迹数据集。

        Initialize UAV Trajectory Dataset.

        初始化流程 / Init Flow:
            1. 创建 StateManager — 管理 P/V/A 状态组合和归一化
            2. 创建 LocalFrameTransformer — 将全局坐标转换为局部坐标系
            3. 创建 InstructionLoader — 从 JSON 文件加载自然语言指令
            4. _load_trajectories() — 扫描数据目录, 加载所有 CSV, 划分训练/验证集
            5. _build_sample_index() — 构建 (traj_id, step_idx) 索引列表
            6. _compute_statistics() — 计算归一化统计量 (均值/标准差/最值)

        Args:
            config: 数据集配置 (路径, 模式, horizon 等)
            mode: 'train' 或 'val'
            transform: 可选的图像变换函数
        """
        self.config = config
        self.mode = mode
        self.transform = transform
        self.data_root = Path(config.data_root)

        # 初始化核心组件
        # StateManager: 管理状态向量的组合 (P/V/A) 和归一化
        self.state_manager = create_state_manager(
            input_mode=config.input_mode,
            output_mode=config.output_mode,
            include_yaw=config.include_yaw,
            dt=config.dt,
            normalize=config.normalize,
            normalize_mode=config.normalize_mode,
        )

        # LocalFrameTransformer: 全局坐标 → 以轨迹起点为原点的局部坐标
        # 注意: 不使用旋转变换 (align_heading=False), 只做平移变换
        self.local_frame = LocalFrameTransformer(
            align_heading=False,    # 不对齐初始朝向，只做平移变换
            origin_idx=0,           # 以第 0 步为坐标原点
            preserve_z=False,       # Z 轴也进行变换
        )

        # InstructionLoader: 从 JSON 文件加载自然语言指令
        self.instruction_loader = InstructionLoader(
            data_root=str(self.data_root),
            instr_type=config.instr_type,
        )

        # 加载所有轨迹数据并划分训练/验证集
        self._load_trajectories()
        # 构建样本索引: 将 (traj_id, step_idx) 展平为连续索引
        self._build_sample_index()

        # 计算归一化统计量 (遍历训练集所有数据)
        if config.normalize:
            self._compute_statistics()

        # 图像缓存 (可选, 减少磁盘 IO)
        self._image_cache: Dict[str, Image.Image] = {}

    def _load_trajectories(self):
        """加载所有轨迹数据并按 train/val 划分。"""
        self.trajectories: Dict[str, pd.DataFrame] = {}  # traj_id → DataFrame 映射
        self.traj_ids: List[str] = []                     # 轨迹 ID 列表

        # 扫描数据根目录下的所有轨迹子文件夹
        for traj_dir in sorted(self.data_root.iterdir()):
            if not traj_dir.is_dir():
                continue

            csv_path = traj_dir / "data.csv"
            if not csv_path.exists():
                continue

            # 加载 CSV 轨迹数据
            try:
                df = pd.read_csv(csv_path)

                # 验证必需列是否存在
                required_cols = ["step_idx", "sim_time"]
                if not all(c in df.columns for c in required_cols):
                    print(f"Warning: {traj_dir.name} missing required columns, skipping")
                    continue

                # 应用局部坐标系变换: 全局坐标 → 以起点为原点的局部坐标
                df_local = self.local_frame.transform_dataframe(df)

                # 存储变换后的轨迹数据
                traj_id = traj_dir.name
                self.trajectories[traj_id] = df_local
                self.traj_ids.append(traj_id)

            except Exception as e:
                print(f"Warning: Failed to load {traj_dir.name}: {e}")
                continue

        print(f"Loaded {len(self.trajectories)} trajectories")

        # 按随机种子划分训练集和验证集
        np.random.seed(self.config.seed)
        n_train = int(len(self.traj_ids) * self.config.train_ratio)
        indices = np.random.permutation(len(self.traj_ids))

        if self.mode == "train":
            self.traj_ids = [self.traj_ids[i] for i in indices[:n_train]]
        else:
            self.traj_ids = [self.traj_ids[i] for i in indices[n_train:]]

        print(f"{self.mode} set: {len(self.traj_ids)} trajectories")

    def _build_sample_index(self):
        """
        构建样本索引: 将 (traj_id, step_idx) 展平为连续索引列表。

        每个合法的 step_idx 必须满足: 从 step_idx+1 开始有至少 horizon 个未来步可用。
        """
        self.sample_index: List[Tuple[str, int]] = []

        for traj_id in self.traj_ids:
            df = self.trajectories[traj_id]
            n_steps = len(df)

            # 每个合法起始点: 需要有 horizon+1 步的未来数据
            # 动作范围: step_idx+1 到 step_idx+1+horizon
            for step_idx in range(n_steps - self.config.horizon - 1):
                # 检查该时间步是否有对应图像
                if self.config.skip_empty_images:
                    image_path = self._get_image_path(traj_id, step_idx)
                    if image_path is None or not os.path.exists(image_path):
                        continue

                self.sample_index.append((traj_id, step_idx))

        print(f"Total samples: {len(self.sample_index)}")

    def _compute_statistics(self):
        """Compute normalization statistics from training data."""
        all_states = []
        all_actions = []

        for traj_id in self.traj_ids:
            df = self.trajectories[traj_id]

            # Extract state/action data - both use obs_* columns
            obs_data = {col: df[col].values for col in df.columns if col.startswith("obs_")}
            if obs_data:
                state = self.state_manager.compose_state(obs_data)
                all_states.append(state)

                # Action uses the same obs_* columns (future trajectory)
                action = self.state_manager.compose_action(obs_data)
                all_actions.append(action)

        # Compute and set statistics
        stats = {}

        if all_states:
            states = np.concatenate(all_states, axis=0)
            stats["state"] = {
                "mean": np.mean(states, axis=0),
                "std": np.std(states, axis=0) + 1e-8,
                "min": np.min(states, axis=0),
                "max": np.max(states, axis=0),
            }

        if all_actions:
            actions = np.concatenate(all_actions, axis=0)
            stats["action"] = {
                "mean": np.mean(actions, axis=0),
                "std": np.std(actions, axis=0) + 1e-8,
                "min": np.min(actions, axis=0),
                "max": np.max(actions, axis=0),
            }

        self.state_manager.set_statistics(stats)
        self._stats = stats

    def _get_image_path(self, traj_id: str, step_idx: int) -> Optional[str]:
        """Get image path for a given trajectory step."""
        df = self.trajectories[traj_id]

        # Try image_path column first
        if "image_path" in df.columns:
            image_path = df.iloc[step_idx]["image_path"]
            if pd.notna(image_path) and image_path:
                return str(image_path)

        # Fall back to constructed path
        traj_dir = self.data_root / traj_id
        possible_paths = [
            traj_dir / "images" / f"{step_idx:06d}.png",
            traj_dir / "images" / f"{step_idx:06d}.jpg",
            traj_dir / "frames" / f"frame_{step_idx:06d}.png",
            traj_dir / f"image_{step_idx}.png",
        ]

        for path in possible_paths:
            if path.exists():
                return str(path)

        return None

    def _load_image(self, image_path: str) -> Optional[Image.Image]:
        """Load and process image."""
        # Check cache
        if self.config.cache_images and image_path in self._image_cache:
            return self._image_cache[image_path]

        try:
            image = Image.open(image_path).convert("RGB")

            # Resize if needed
            if self.config.image_size:
                image = image.resize(self.config.image_size, Image.BILINEAR)

            # Apply transform if provided
            if self.transform:
                image = self.transform(image)

            # Cache if enabled
            if self.config.cache_images:
                self._image_cache[image_path] = image

            return image

        except Exception as e:
            print(f"Warning: Failed to load image {image_path}: {e}")
            return None

    def __len__(self) -> int:
        return len(self.sample_index)

    def __getitem__(self, idx: int) -> Dict:
        """
        获取单个训练样本。

        Get a single sample.

        数据组装流程 / Data Assembly Flow:
            1. 从 sample_index 取出 (traj_id, step_idx)
            2. 加载图像: image_path → PIL.Image (加载失败则用黑色占位图)
            3. 加载指令: InstructionLoader.get_instruction(traj_id) → str
            4. 组装当前状态:
               obs_data = {obs_pos_x: val, obs_linvel_x: val, ...}
               state = compose_state(obs_data) → [D] → reshape → [1, state_dim]
               D 取决于 input_mode: PW→6, PWVA→12
            5. 组装未来动作 (ground truth):
               future_obs = df.iloc[step_idx+1 : step_idx+1+horizon]
               action = compose_action(future_obs) → [horizon, action_dim]
               action_dim 取决于 output_mode

        Returns:
            字典 / Dictionary:
                image:    List[PIL.Image]         — 摄像头图像 [PIL] (列表, 兼容多图输入)
                lang:     str                     — 自然语言导航指令
                state:    np.ndarray [1, D]       — 当前观测状态 (D=state_dim)
                action:   np.ndarray [H, D]       — 未来 H 步轨迹 (H=horizon, D=action_dim)
                traj_id:  str                     — 轨迹标识符
                step_idx: int                     — 当前时间步索引
        """
        traj_id, step_idx = self.sample_index[idx]
        df = self.trajectories[traj_id]

        # 加载当前帧图像 (失败时使用黑色占位图)
        image_path = self._get_image_path(traj_id, step_idx)
        if image_path and os.path.exists(image_path):
            image = self._load_image(image_path)
            if image is None:
                print(f"[WARNING] Failed to load image: {image_path}, using black placeholder")
                image = Image.new("RGB", self.config.image_size, color=(0, 0, 0))
        else:
            if image_path:
                print(f"[WARNING] Image file not found: {image_path}, using black placeholder")
            else:
                print(f"[WARNING] No image path for traj={traj_id} step={step_idx}, using black placeholder")
            image = Image.new("RGB", self.config.image_size, color=(0, 0, 0))

        # 加载自然语言指令 (如 "飞到前方的树")
        instruction = self.instruction_loader.get_instruction(traj_id)

        # 组装当前观测状态 — 仅使用 obs_* 列 (不使用 cmd_* 列)
        current_row = df.iloc[step_idx]
        obs_data = {col: np.array(current_row[col]) for col in df.columns if col.startswith("obs_")}
        state = self.state_manager.compose_state(obs_data)  # 组合 P/V/A → [D]
        state = state.reshape(1, -1)  # 重塑为 [1, state_dim], 兼容 VLA 模型输入

        # 组装未来动作序列 — 使用未来 obs_* 数据 (不使用 cmd_* 数据)
        # 动作 = 未来观测轨迹 (从下一个时间步开始的 H 步)
        future_start = step_idx + 1                        # 动作起始: 下一个时间步
        future_end = step_idx + 1 + self.config.horizon    # 动作结束: 起始 + horizon
        action_rows = df.iloc[future_start:future_end]
        obs_data_future = {col: action_rows[col].values for col in df.columns if col.startswith("obs_")}
        action = self.state_manager.compose_action(obs_data_future)  # → [horizon, action_dim]

        return {
            "image": [image],  # 列表格式, 兼容 VLA 多图输入
            "lang": instruction,
            "state": state,    # [1, state_dim]
            "action": action,  # [horizon, action_dim]
            "traj_id": traj_id,
            "step_idx": step_idx,
        }

    def get_statistics(self) -> Dict:
        """Get normalization statistics."""
        return self._stats if hasattr(self, "_stats") else {}

    def get_state_dim(self) -> int:
        """Get state dimension."""
        return self.state_manager.state_dim

    def get_action_dim(self) -> int:
        """Get action dimension."""
        return self.state_manager.action_dim


def uav_collate_fn(batch: List[Dict]) -> List[Dict]:
    """
    Collate function for UAV dataset.

    Returns list of dicts (not batched tensors) for VLA compatibility.
    """
    return batch


def get_uav_dataset(
    data_cfg: Dict,
    mode: str = "train",
    transform: Optional[Callable] = None,
):
    """
    Factory function to create UAV dataset.

    Automatically detects data format:
    - If data_root_dir contains .parquet files -> HuggingFace dataset
    - Otherwise -> CSV-based UAVTrajectoryDataset

    Args:
        data_cfg: Configuration dictionary (from Hydra/OmegaConf)
        mode: 'train' or 'val'
        transform: Optional image transform

    Returns:
        Dataset instance (UAVTrajectoryDataset or HFUAVDataset)
    """
    import glob
    from pathlib import Path

    # Support both data_dir and data_root_dir for backwards compatibility
    data_root = data_cfg.get("data_dir") or data_cfg.get("data_root_dir", "data")

    # Check if data_root contains parquet files
    parquet_files = glob.glob(str(Path(data_root) / "**/*.parquet"), recursive=True)

    if parquet_files:
        # Use HuggingFace V2 dataset loader for parquet data (with history actions support)
        from starVLA.dataloader.hf_uav_dataset_v2 import HFUAVDatasetV2, HFUAVDatasetConfig

        # Map config fields to HFUAVDatasetConfig (V2)
        hf_config = HFUAVDatasetConfig(
            data_dir=data_root,
            split="train",  # HF dataset doesn't have built-in train/val split
            streaming=data_cfg.get("streaming", False),  # Use config value, default to False
            horizon=data_cfg.get("horizon", 16),  # V2 default horizon is 16
            history_window=data_cfg.get("history_window", 4),  # V2 history window
            image_size=tuple(data_cfg.get("image_size", [224, 224])),
            use_depth=data_cfg.get("use_depth", False),
            max_samples=data_cfg.get("max_train_samples" if mode == "train" else "max_val_samples", None),
            output_mode=data_cfg.get("output_mode", "PWVA"),  # V2 default is PWVA
            use_delta_pos=data_cfg.get("use_delta_pos", True),  # V2 uses delta by default
            use_delta_att=data_cfg.get("use_delta_att", True),  # V2 uses delta by default
            stride=data_cfg.get("stride", 1),
            enable_tail_padding=data_cfg.get("enable_tail_padding", True),
            normalize_actions=data_cfg.get("normalize_actions", True),
            shuffle_trajectories=data_cfg.get("shuffle_trajectories", False),
        )

        print(f"Loading HuggingFace V2 parquet dataset from: {data_root}")
        print(f"Found {len(parquet_files)} parquet files")
        print(f"Mode: {mode}, Streaming: {hf_config.streaming}, Max samples: {hf_config.max_samples}")
        print(f"V2 Config: horizon={hf_config.horizon}, history_window={hf_config.history_window}")

        return HFUAVDatasetV2(hf_config, cache_samples=False)

    else:
        # Use CSV-based dataset loader
        config = UAVDatasetConfig(
            data_root=data_root,
            input_mode=data_cfg.get("input_mode", "PWVA"),
            output_mode=data_cfg.get("output_mode", "PWVA"),
            instr_type=data_cfg.get("instr_type", "unified"),
            horizon=data_cfg.get("horizon", 10),
            dt=data_cfg.get("dt", 0.2),
            include_yaw=data_cfg.get("include_yaw", False),
            normalize=data_cfg.get("normalize", True),
            normalize_mode=data_cfg.get("normalize_mode", "minmax"),
            image_size=tuple(data_cfg.get("image_size", [224, 224])),
            max_traj_len=data_cfg.get("max_traj_len", 200),
            skip_empty_images=data_cfg.get("skip_empty_images", True),
            cache_images=data_cfg.get("cache_images", False),
            train_ratio=data_cfg.get("train_ratio", 0.9),
            seed=data_cfg.get("seed", 42),
        )

        return UAVTrajectoryDataset(config, mode=mode, transform=transform)


def build_uav_dataloader(
    data_cfg: Dict,
    mode: str = "train",
    batch_size: int = 16,
    num_workers: int = 4,
    shuffle: bool = True,
) -> DataLoader:
    """
    Build DataLoader for UAV dataset.

    Args:
        data_cfg: Configuration dictionary
        mode: 'train' or 'val'
        batch_size: Batch size
        num_workers: Number of data loading workers
        shuffle: Whether to shuffle data

    Returns:
        DataLoader instance
    """
    dataset = get_uav_dataset(data_cfg, mode=mode)

    # IterableDataset doesn't support shuffle parameter in DataLoader
    # Shuffle must be disabled for streaming datasets
    use_shuffle = shuffle if mode == "train" else False
    if isinstance(dataset, IterableDataset):
        use_shuffle = False

    # Use appropriate collate function based on dataset type
    try:
        from starVLA.dataloader.hf_uav_dataset_v2 import HFUAVDatasetV2, hf_uav_collate_fn_v2
        if isinstance(dataset, HFUAVDatasetV2):
            collate_fn = hf_uav_collate_fn_v2
        else:
            collate_fn = uav_collate_fn
    except ImportError:
        # Fallback to V1 if V2 not available
        from starVLA.dataloader.hf_uav_dataset import HFUAVDataset, hf_uav_collate_fn
        if isinstance(dataset, HFUAVDataset):
            collate_fn = hf_uav_collate_fn
        else:
            collate_fn = uav_collate_fn

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=use_shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )

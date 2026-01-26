# Copyright 2026 UAV-VLA Embodied AI Laboratory
# UAV Trajectory Dataset for Vision-Language-Action models

"""
UAVTrajectoryDataset: Main dataset class for UAV trajectory data.

Features:
- Loads trajectory data from CSV files
- Loads images from image_path column
- Loads instructions from JSON files
- Applies local frame transformation
- Composes P/V/A states using StateManager
- Supports action chunking with configurable horizon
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
from torch.utils.data import Dataset, DataLoader

from .state_manager import StateManager, StateManagerConfig, create_state_manager
from .local_frame import LocalFrameTransformer
from .instruction_loader import InstructionLoader


@dataclass
class UAVDatasetConfig:
    """Configuration for UAV Trajectory Dataset."""
    data_root: str                           # Root directory containing trajectory folders
    input_mode: str = "PVA"                  # State input mode (P, V, A, PV, VA, PVA)
    output_mode: str = "PVA"                 # Action output mode (P, V, A, PV, VA, PVA)
    instr_type: Literal["raw", "unified"] = "unified"  # Instruction type
    horizon: int = 10                        # Action prediction horizon
    dt: float = 0.2                          # Time step (5Hz)
    include_yaw: bool = False                # Include yaw in state/action
    normalize: bool = True                   # Normalize states/actions
    normalize_mode: str = "minmax"           # Normalization mode
    image_size: Tuple[int, int] = (224, 224) # Target image size
    max_traj_len: int = 200                  # Maximum trajectory length
    skip_empty_images: bool = True           # Skip samples without images
    cache_images: bool = False               # Cache images in memory
    train_ratio: float = 0.9                 # Train/val split ratio
    seed: int = 42                           # Random seed


class UAVTrajectoryDataset(Dataset):
    """
    PyTorch Dataset for UAV trajectory data.

    Each sample contains:
    - image: PIL Image from camera
    - lang: Instruction string
    - state: Current state vector [state_dim]
    - action: Future action sequence [horizon, action_dim]
    - traj_id: Trajectory identifier
    - step_idx: Step index within trajectory
    """

    def __init__(
        self,
        config: UAVDatasetConfig,
        mode: str = "train",
        transform: Optional[Callable] = None,
    ):
        """
        Initialize UAV Trajectory Dataset.

        Args:
            config: Dataset configuration
            mode: 'train' or 'val'
            transform: Optional image transform function
        """
        self.config = config
        self.mode = mode
        self.transform = transform
        self.data_root = Path(config.data_root)

        # Initialize components
        self.state_manager = create_state_manager(
            input_mode=config.input_mode,
            output_mode=config.output_mode,
            include_yaw=config.include_yaw,
            dt=config.dt,
            normalize=config.normalize,
            normalize_mode=config.normalize_mode,
        )

        self.local_frame = LocalFrameTransformer(
            align_heading=True,
            origin_idx=0,
            preserve_z=False,  # Transform Z too for local frame
        )

        self.instruction_loader = InstructionLoader(
            data_root=str(self.data_root),
            instr_type=config.instr_type,
        )

        # Load trajectories and build index
        self._load_trajectories()
        self._build_sample_index()

        # Compute normalization statistics
        if config.normalize:
            self._compute_statistics()

        # Image cache
        self._image_cache: Dict[str, Image.Image] = {}

    def _load_trajectories(self):
        """Load all trajectory data from disk."""
        self.trajectories: Dict[str, pd.DataFrame] = {}
        self.traj_ids: List[str] = []

        # Find all trajectory directories
        for traj_dir in sorted(self.data_root.iterdir()):
            if not traj_dir.is_dir():
                continue

            csv_path = traj_dir / "data.csv"
            if not csv_path.exists():
                continue

            # Load CSV
            try:
                df = pd.read_csv(csv_path)

                # Validate required columns
                required_cols = ["step_idx", "sim_time"]
                if not all(c in df.columns for c in required_cols):
                    print(f"Warning: {traj_dir.name} missing required columns, skipping")
                    continue

                # Apply local frame transformation
                df_local = self.local_frame.transform_dataframe(df)

                # Store trajectory
                traj_id = traj_dir.name
                self.trajectories[traj_id] = df_local
                self.traj_ids.append(traj_id)

            except Exception as e:
                print(f"Warning: Failed to load {traj_dir.name}: {e}")
                continue

        print(f"Loaded {len(self.trajectories)} trajectories")

        # Train/val split
        np.random.seed(self.config.seed)
        n_train = int(len(self.traj_ids) * self.config.train_ratio)
        indices = np.random.permutation(len(self.traj_ids))

        if self.mode == "train":
            self.traj_ids = [self.traj_ids[i] for i in indices[:n_train]]
        else:
            self.traj_ids = [self.traj_ids[i] for i in indices[n_train:]]

        print(f"{self.mode} set: {len(self.traj_ids)} trajectories")

    def _build_sample_index(self):
        """Build index mapping sample idx to (traj_id, step_idx)."""
        self.sample_index: List[Tuple[str, int]] = []

        for traj_id in self.traj_ids:
            df = self.trajectories[traj_id]
            n_steps = len(df)

            # Each valid starting point (must have horizon+1 steps ahead for future obs)
            # Action starts from step_idx+1 to step_idx+1+horizon
            for step_idx in range(n_steps - self.config.horizon - 1):
                # Check if we can get image for this step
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
        Get a single sample.

        Returns:
            Dictionary containing:
            - image: List[PIL.Image] (for VLA compatibility)
            - lang: str instruction
            - state: np.ndarray [1, state_dim] current state
            - action: np.ndarray [horizon, action_dim] future actions
            - traj_id: str trajectory identifier
            - step_idx: int step index
        """
        traj_id, step_idx = self.sample_index[idx]
        df = self.trajectories[traj_id]

        # Load image
        image_path = self._get_image_path(traj_id, step_idx)
        if image_path and os.path.exists(image_path):
            image = self._load_image(image_path)
            if image is None:
                # Failed to load, use black placeholder
                print(f"[WARNING] Failed to load image: {image_path}, using black placeholder")
                image = Image.new("RGB", self.config.image_size, color=(0, 0, 0))
        else:
            # Create black placeholder image and log warning
            if image_path:
                print(f"[WARNING] Image file not found: {image_path}, using black placeholder")
            else:
                print(f"[WARNING] No image path for traj={traj_id} step={step_idx}, using black placeholder")
            image = Image.new("RGB", self.config.image_size, color=(0, 0, 0))

        # Get instruction
        instruction = self.instruction_loader.get_instruction(traj_id)

        # Get current state (single step)
        current_row = df.iloc[step_idx]
        obs_data = {col: np.array(current_row[col]) for col in df.columns if col.startswith("obs_")}
        state = self.state_manager.compose_state(obs_data)
        state = state.reshape(1, -1)  # [1, state_dim]

        # Get future actions (horizon steps) - use future obs_* data, NOT cmd_*
        # Action = future observation trajectory (next H timesteps)
        future_start = step_idx + 1  # Start from next timestep
        future_end = step_idx + 1 + self.config.horizon
        action_rows = df.iloc[future_start:future_end]
        obs_data_future = {col: action_rows[col].values for col in df.columns if col.startswith("obs_")}
        action = self.state_manager.compose_action(obs_data_future)  # [horizon, action_dim]

        return {
            "image": [image],  # List for VLA compatibility
            "lang": instruction,
            "state": state,
            "action": action,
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
) -> UAVTrajectoryDataset:
    """
    Factory function to create UAV dataset.

    Args:
        data_cfg: Configuration dictionary (from Hydra/OmegaConf)
        mode: 'train' or 'val'
        transform: Optional image transform

    Returns:
        UAVTrajectoryDataset instance
    """
    # Extract config values with defaults
    config = UAVDatasetConfig(
        data_root=data_cfg.get("data_root_dir", "data"),
        input_mode=data_cfg.get("input_mode", "PVA"),
        output_mode=data_cfg.get("output_mode", "PVA"),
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

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if mode == "train" else False,
        num_workers=num_workers,
        collate_fn=uav_collate_fn,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )

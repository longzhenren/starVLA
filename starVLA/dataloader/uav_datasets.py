# Copyright 2026 UAV-VLA Embodied AI Laboratory
# UAV Dataset Loader Entry Point

"""
UAV Dataset loader for starVLA training framework.

This module provides the entry point for loading UAV trajectory datasets
in the starVLA training pipeline.
"""

from typing import Dict, Optional, Callable
from torch.utils.data import DataLoader

from starVLA.dataloader.uav import (
    UAVTrajectoryDataset,
    UAVDatasetConfig,
    get_uav_dataset,
    build_uav_dataloader,
    uav_collate_fn,
)


def get_vla_dataset(cfg, mode: str = "train", transform: Optional[Callable] = None):
    """
    Get UAV VLA dataset (compatible with starVLA training framework).

    Args:
        cfg: Configuration object with datasets.vla_data section
        mode: 'train' or 'val'
        transform: Optional image transform

    Returns:
        UAVTrajectoryDataset instance
    """
    data_cfg = dict(cfg.datasets.vla_data)
    return get_uav_dataset(data_cfg, mode=mode, transform=transform)


def build_dataloader(cfg, dataset_py: str = "uav_datasets", **kwargs) -> DataLoader:
    """
    Build dataloader for UAV dataset (compatible with starVLA training framework).

    Args:
        cfg: Configuration object
        dataset_py: Dataset module name (should be "uav_datasets")
        **kwargs: Additional arguments

    Returns:
        DataLoader instance
    """
    data_cfg = dict(cfg.datasets.vla_data)

    return build_uav_dataloader(
        data_cfg,
        mode="train",
        batch_size=cfg.datasets.vla_data.get("per_device_batch_size", 16),
        num_workers=cfg.datasets.vla_data.get("num_workers", 4),
        shuffle=True,
    )


# Export for compatibility
__all__ = [
    "get_vla_dataset",
    "build_dataloader",
    "UAVTrajectoryDataset",
    "UAVDatasetConfig",
    "get_uav_dataset",
    "build_uav_dataloader",
]

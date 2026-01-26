# Copyright 2026 UAV-VLA Embodied AI Laboratory
# Trajectory Metrics: DTW, NDTW, ATE, FDE

"""
Trajectory evaluation metrics for UAV path prediction.

Metrics:
- DTW: Dynamic Time Warping distance
- NDTW: Normalized DTW (0-1 range, higher is better)
- ATE: Absolute Trajectory Error
- FDE: Final Displacement Error
"""

import numpy as np
import torch
from typing import Optional, Tuple, Union
from scipy.spatial.distance import cdist


def dtw_distance(
    seq1: np.ndarray,
    seq2: np.ndarray,
    dist_func: str = "euclidean"
) -> Tuple[float, np.ndarray]:
    """
    Compute Dynamic Time Warping distance between two sequences.

    Args:
        seq1: First sequence [T1, D]
        seq2: Second sequence [T2, D]
        dist_func: Distance function ('euclidean', 'cityblock', etc.)

    Returns:
        Tuple of (DTW distance, cost matrix)
    """
    n, m = len(seq1), len(seq2)

    # Compute pairwise distances
    cost = cdist(seq1, seq2, metric=dist_func)

    # Initialize DTW matrix
    dtw = np.full((n + 1, m + 1), np.inf)
    dtw[0, 0] = 0

    # Fill DTW matrix
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dtw[i, j] = cost[i-1, j-1] + min(
                dtw[i-1, j],    # insertion
                dtw[i, j-1],    # deletion
                dtw[i-1, j-1]   # match
            )

    return dtw[n, m], dtw


def ndtw(
    pred: np.ndarray,
    target: np.ndarray,
    threshold: float = 3.0,
) -> float:
    """
    Compute Normalized DTW (NDTW) score.

    NDTW = exp(-DTW / (threshold * path_length))

    Higher is better (1.0 = perfect match).

    Args:
        pred: Predicted trajectory [T, D]
        target: Ground truth trajectory [T, D]
        threshold: Normalization threshold

    Returns:
        NDTW score in [0, 1]
    """
    dtw_dist, _ = dtw_distance(pred, target)
    path_length = len(pred) + len(target)

    ndtw_score = np.exp(-dtw_dist / (threshold * path_length))

    return float(ndtw_score)


def ate(
    pred: np.ndarray,
    target: np.ndarray,
    position_only: bool = True,
    position_indices: Tuple[int, int] = (0, 3),
) -> float:
    """
    Compute Absolute Trajectory Error (ATE).

    ATE = mean(||p_pred - p_gt||_2)

    Args:
        pred: Predicted trajectory [T, D]
        target: Ground truth trajectory [T, D]
        position_only: If True, only use position components
        position_indices: (start, end) for position

    Returns:
        ATE value
    """
    if position_only:
        start, end = position_indices
        pred = pred[:, start:end]
        target = target[:, start:end]

    # Compute per-step error
    errors = np.sqrt(np.sum((pred - target) ** 2, axis=-1))

    return float(np.mean(errors))


def fde(
    pred: np.ndarray,
    target: np.ndarray,
    position_indices: Tuple[int, int] = (0, 3),
) -> float:
    """
    Compute Final Displacement Error (FDE).

    FDE = ||p_pred[-1] - p_gt[-1]||_2

    Args:
        pred: Predicted trajectory [T, D]
        target: Ground truth trajectory [T, D]
        position_indices: (start, end) for position

    Returns:
        FDE value
    """
    start, end = position_indices

    pred_end = pred[-1, start:end]
    target_end = target[-1, start:end]

    return float(np.sqrt(np.sum((pred_end - target_end) ** 2)))


class TrajectoryMetrics:
    """
    Batch trajectory metrics computation.

    Computes DTW, NDTW, ATE, FDE for batches of trajectories.
    """

    def __init__(
        self,
        output_mode: str = "PVA",
        ndtw_threshold: float = 3.0,
    ):
        """
        Initialize TrajectoryMetrics.

        Args:
            output_mode: Output mode to determine position indices
            ndtw_threshold: Threshold for NDTW normalization
        """
        self.output_mode = output_mode
        self.ndtw_threshold = ndtw_threshold

        # Determine position indices
        if output_mode in ["P", "PV", "PVA"]:
            self.position_indices = (0, 3)
        else:
            self.position_indices = None

    def compute(
        self,
        pred: Union[np.ndarray, torch.Tensor],
        target: Union[np.ndarray, torch.Tensor],
    ) -> dict:
        """
        Compute all trajectory metrics.

        Args:
            pred: Predictions [B, H, D] or [H, D]
            target: Ground truth [B, H, D] or [H, D]

        Returns:
            Dictionary with metric values
        """
        # Convert to numpy if needed
        if isinstance(pred, torch.Tensor):
            pred = pred.detach().cpu().numpy()
        if isinstance(target, torch.Tensor):
            target = target.detach().cpu().numpy()

        # Handle single trajectory
        if pred.ndim == 2:
            pred = pred[np.newaxis, ...]
            target = target[np.newaxis, ...]

        B = pred.shape[0]
        metrics = {
            "dtw": [],
            "ndtw": [],
            "ate": [],
            "fde": [],
        }

        for i in range(B):
            p, t = pred[i], target[i]

            # Position only for DTW
            if self.position_indices:
                start, end = self.position_indices
                p_pos = p[:, start:end]
                t_pos = t[:, start:end]
            else:
                p_pos, t_pos = p, t

            # DTW
            dtw_dist, _ = dtw_distance(p_pos, t_pos)
            metrics["dtw"].append(dtw_dist)

            # NDTW
            ndtw_score = ndtw(p_pos, t_pos, self.ndtw_threshold)
            metrics["ndtw"].append(ndtw_score)

            # ATE
            ate_val = ate(p, t, position_only=True, position_indices=self.position_indices or (0, 3))
            metrics["ate"].append(ate_val)

            # FDE
            fde_val = fde(p, t, position_indices=self.position_indices or (0, 3))
            metrics["fde"].append(fde_val)

        # Aggregate
        return {
            "dtw_mean": float(np.mean(metrics["dtw"])),
            "dtw_std": float(np.std(metrics["dtw"])),
            "ndtw_mean": float(np.mean(metrics["ndtw"])),
            "ndtw_std": float(np.std(metrics["ndtw"])),
            "ate_mean": float(np.mean(metrics["ate"])),
            "ate_std": float(np.std(metrics["ate"])),
            "fde_mean": float(np.mean(metrics["fde"])),
            "fde_std": float(np.std(metrics["fde"])),
        }


# Convenience function
def compute_trajectory_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    output_mode: str = "PVA",
) -> dict:
    """
    Compute trajectory metrics for a batch.

    Args:
        pred: Predictions [B, H, D]
        target: Ground truth [B, H, D]
        output_mode: Output mode

    Returns:
        Dictionary with metric values
    """
    metrics = TrajectoryMetrics(output_mode=output_mode)
    return metrics.compute(pred, target)

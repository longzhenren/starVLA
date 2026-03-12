# Copyright 2026 UAV-VLA Amur@BUAA-ColaLAB
# Evaluation Metrics

"""
Evaluation Metrics
==================

Provides metrics for evaluating UAV trajectory prediction:
- nDTW (Normalized Dynamic Time Warping)
- Success Rate (SR)
- ATE (Absolute Trajectory Error)
- FDE (Final Displacement Error)
"""

import numpy as np
from typing import List, Dict, Tuple
from scipy.spatial.distance import euclidean
from fastdtw import fastdtw


class EvaluationMetrics:
    """Evaluation metrics for UAV trajectory prediction."""

    def __init__(self, success_threshold: float = 0.5):
        """
        Initialize evaluation metrics.

        Args:
            success_threshold: Distance threshold for success (meters)
        """
        self.success_threshold = success_threshold

    def compute_ndtw(
        self,
        pred_traj: np.ndarray,
        gt_traj: np.ndarray,
        normalize: bool = True,
    ) -> float:
        """
        Compute Normalized Dynamic Time Warping similarity.

        Args:
            pred_traj: Predicted trajectory [T, 3] (x, y, z)
            gt_traj: Ground truth trajectory [T, 3] (x, y, z)
            normalize: If True, normalize to [0, 1] range

        Returns:
            nDTW similarity in range (0, 1], where 1 = perfect match (higher is better)
        """
        # Compute DTW distance
        dtw_distance, _ = fastdtw(pred_traj, gt_traj, dist=euclidean)

        if normalize:
            # Normalize by sum of sequence lengths
            norm_factor = len(pred_traj) + len(gt_traj)

            # Convert to similarity: nDTW = 1 / (1 + normalized_distance)
            # This gives values in range (0, 1], where 1 = perfect match
            ndtw = 1.0 / (1.0 + dtw_distance / norm_factor)
            return ndtw
        else:
            # Return raw DTW distance (not recommended)
            return dtw_distance

    def compute_ate(
        self,
        pred_traj: np.ndarray,
        gt_traj: np.ndarray,
    ) -> float:
        """
        Compute Absolute Trajectory Error (mean position error).

        Args:
            pred_traj: Predicted trajectory [T, 3]
            gt_traj: Ground truth trajectory [T, 3]

        Returns:
            ATE (meters)
        """
        errors = np.linalg.norm(pred_traj - gt_traj, axis=1)
        return np.mean(errors)

    def compute_fde(
        self,
        pred_traj: np.ndarray,
        gt_traj: np.ndarray,
    ) -> float:
        """
        Compute Final Displacement Error.

        Args:
            pred_traj: Predicted trajectory [T, 3]
            gt_traj: Ground truth trajectory [T, 3]

        Returns:
            FDE (meters)
        """
        return np.linalg.norm(pred_traj[-1] - gt_traj[-1])

    def compute_success_rate(
        self,
        pred_trajs: List[np.ndarray],
        gt_trajs: List[np.ndarray],
    ) -> Tuple[float, List[bool]]:
        """
        Compute success rate based on final displacement error.

        Args:
            pred_trajs: List of predicted trajectories
            gt_trajs: List of ground truth trajectories

        Returns:
            (success_rate, success_flags)
        """
        success_flags = []
        for pred_traj, gt_traj in zip(pred_trajs, gt_trajs):
            fde = self.compute_fde(pred_traj, gt_traj)
            success_flags.append(fde < self.success_threshold)

        success_rate = np.mean(success_flags)
        return success_rate, success_flags

    def compute_all_metrics(
        self,
        pred_trajs: List[np.ndarray],
        gt_trajs: List[np.ndarray],
    ) -> Dict[str, float]:
        """
        Compute all evaluation metrics.

        Args:
            pred_trajs: List of predicted trajectories [N, T, 3]
            gt_trajs: List of ground truth trajectories [N, T, 3]

        Returns:
            Dictionary of metrics
        """
        ndtw_scores = []
        ate_scores = []
        fde_scores = []

        for pred_traj, gt_traj in zip(pred_trajs, gt_trajs):
            ndtw_scores.append(self.compute_ndtw(pred_traj, gt_traj))
            ate_scores.append(self.compute_ate(pred_traj, gt_traj))
            fde_scores.append(self.compute_fde(pred_traj, gt_traj))

        success_rate, _ = self.compute_success_rate(pred_trajs, gt_trajs)

        return {
            "ndtw_mean": np.mean(ndtw_scores),
            "ndtw_std": np.std(ndtw_scores),
            "ate_mean": np.mean(ate_scores),
            "ate_std": np.std(ate_scores),
            "fde_mean": np.mean(fde_scores),
            "fde_std": np.std(fde_scores),
            "success_rate": success_rate,
            "num_samples": len(pred_trajs),
        }

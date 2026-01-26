# Copyright 2026 UAV-VLA Embodied AI Laboratory
# Directional Intent Loss

"""
Directional Intent Loss for trajectory prediction.

Ensures the predicted trajectory moves in the correct direction.

L_dir = mean(1 - cos(d_pred, d_gt))

Where:
- d_pred = p_{t+1} - p_t (predicted direction)
- d_gt = p_gt[t+1] - p_gt[t] (ground truth direction)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class DirectionalIntentLoss(nn.Module):
    """
    Directional intent loss using cosine similarity.

    Penalizes predictions that move in the wrong direction.
    """

    def __init__(
        self,
        position_indices: Tuple[int, int] = (0, 3),
        eps: float = 1e-8,
        reduction: str = "mean",
    ):
        """
        Initialize directional intent loss.

        Args:
            position_indices: (start, end) indices for position in state vector
            eps: Small constant to handle zero vectors
            reduction: 'mean', 'sum', or 'none'
        """
        super().__init__()
        self.position_indices = position_indices
        self.eps = eps
        self.reduction = reduction

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute directional intent loss.

        Args:
            pred: Predictions [B, H, D]
            target: Ground truth [B, H, D]
            mask: Optional mask [B, H]

        Returns:
            Directional intent loss
        """
        start, end = self.position_indices

        # Extract positions
        pred_pos = pred[..., start:end]  # [B, H, 3]
        target_pos = target[..., start:end]  # [B, H, 3]

        # Compute displacement vectors
        d_pred = pred_pos[:, 1:, :] - pred_pos[:, :-1, :]  # [B, H-1, 3]
        d_gt = target_pos[:, 1:, :] - target_pos[:, :-1, :]  # [B, H-1, 3]

        # Compute norms
        norm_pred = torch.norm(d_pred, dim=-1, keepdim=True) + self.eps  # [B, H-1, 1]
        norm_gt = torch.norm(d_gt, dim=-1, keepdim=True) + self.eps  # [B, H-1, 1]

        # Normalize vectors
        d_pred_norm = d_pred / norm_pred
        d_gt_norm = d_gt / norm_gt

        # Compute cosine similarity
        cos_sim = (d_pred_norm * d_gt_norm).sum(dim=-1)  # [B, H-1]

        # Loss = 1 - cos_sim (0 when aligned, 2 when opposite)
        loss = 1.0 - cos_sim  # [B, H-1]

        # Mask out near-zero displacements (stationary points)
        stationary_mask = (norm_gt.squeeze(-1) > self.eps * 10)  # [B, H-1]
        loss = loss * stationary_mask.float()

        # Apply user mask
        if mask is not None:
            diff_mask = mask[:, 1:] * mask[:, :-1]  # [B, H-1]
            loss = loss * diff_mask

            valid_count = (diff_mask * stationary_mask.float()).sum()
        else:
            valid_count = stationary_mask.float().sum()

        # Reduce
        if self.reduction == "mean":
            return loss.sum() / (valid_count + self.eps)
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss


class HeadingAlignmentLoss(nn.Module):
    """
    Heading alignment loss for yaw angle.

    L_heading = mean(1 - cos(yaw_pred - yaw_gt))

    Handles angle wrapping correctly.
    """

    def __init__(
        self,
        yaw_index: int = -1,
        reduction: str = "mean",
    ):
        """
        Initialize heading alignment loss.

        Args:
            yaw_index: Index of yaw in state vector (-1 for last)
            reduction: 'mean', 'sum', or 'none'
        """
        super().__init__()
        self.yaw_index = yaw_index
        self.reduction = reduction

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute heading alignment loss.

        Args:
            pred: Predictions [B, H, D]
            target: Ground truth [B, H, D]
            mask: Optional mask [B, H]

        Returns:
            Heading alignment loss
        """
        # Extract yaw
        pred_yaw = pred[..., self.yaw_index]  # [B, H]
        target_yaw = target[..., self.yaw_index]  # [B, H]

        # Compute angle difference using cosine
        # This correctly handles wrapping
        diff = pred_yaw - target_yaw
        loss = 1.0 - torch.cos(diff)  # [B, H]

        # Apply mask
        if mask is not None:
            loss = loss * mask

        # Reduce
        if self.reduction == "mean":
            if mask is not None:
                return loss.sum() / (mask.sum() + 1e-8)
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss

# Copyright 2026 UAV-VLA Embodied AI Laboratory
# Smoothness and Jerk Losses

"""
Temporal Smoothness Losses for trajectory prediction.

Penalizes non-smooth trajectories to encourage physically plausible motions.

- SmoothnessLoss (1st order): Penalizes large changes between consecutive steps
- JerkLoss (2nd order): Penalizes changes in acceleration (jerk)
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple


class SmoothnessLoss(nn.Module):
    """
    First-order smoothness loss.

    L_smooth = mean(|| u_{t+1} - u_t ||)

    Where u can be:
    - Velocity (for smooth velocity profiles)
    - Position differences (for smooth motion)
    - Full state
    """

    def __init__(
        self,
        target_indices: Optional[Tuple[int, int]] = None,
        use_l2: bool = True,
        reduction: str = "mean",
    ):
        """
        Initialize smoothness loss.

        Args:
            target_indices: (start, end) indices for component to smooth.
                           If None, use full state.
            use_l2: If True, use L2 norm; else use L1
            reduction: 'mean', 'sum', or 'none'
        """
        super().__init__()
        self.target_indices = target_indices
        self.use_l2 = use_l2
        self.reduction = reduction

    def forward(
        self,
        pred: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute smoothness loss on predictions.

        Args:
            pred: Predictions [B, H, D]
            mask: Optional mask [B, H]

        Returns:
            Smoothness loss
        """
        # Extract target component
        if self.target_indices is not None:
            start, end = self.target_indices
            pred = pred[..., start:end]

        # Compute temporal differences
        diff = pred[:, 1:, :] - pred[:, :-1, :]  # [B, H-1, D]

        # Compute norm
        if self.use_l2:
            norm = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-8)  # [B, H-1]
        else:
            norm = torch.abs(diff).sum(dim=-1)  # [B, H-1]

        # Apply mask if provided
        if mask is not None:
            # Mask for differences (valid if both steps are valid)
            diff_mask = mask[:, 1:] * mask[:, :-1]  # [B, H-1]
            norm = norm * diff_mask

            if self.reduction == "mean":
                return norm.sum() / (diff_mask.sum() + 1e-8)
            elif self.reduction == "sum":
                return norm.sum()
            else:
                return norm
        else:
            if self.reduction == "mean":
                return norm.mean()
            elif self.reduction == "sum":
                return norm.sum()
            else:
                return norm


class JerkLoss(nn.Module):
    """
    Second-order smoothness loss (Jerk minimization).

    L_jerk = mean(|| (u_{t+1} - u_t) - (u_t - u_{t-1}) ||)

    Penalizes changes in velocity (acceleration changes).
    For PVA mode, apply to acceleration to minimize jerk.
    """

    def __init__(
        self,
        target_indices: Optional[Tuple[int, int]] = None,
        use_l2: bool = True,
        reduction: str = "mean",
    ):
        """
        Initialize jerk loss.

        Args:
            target_indices: (start, end) indices for component.
                           For PVA, use (6, 9) for acceleration.
            use_l2: If True, use L2 norm; else use L1
            reduction: 'mean', 'sum', or 'none'
        """
        super().__init__()
        self.target_indices = target_indices
        self.use_l2 = use_l2
        self.reduction = reduction

    def forward(
        self,
        pred: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute jerk loss.

        Args:
            pred: Predictions [B, H, D]
            mask: Optional mask [B, H]

        Returns:
            Jerk loss
        """
        # Extract target component
        if self.target_indices is not None:
            start, end = self.target_indices
            pred = pred[..., start:end]

        # Compute first-order differences
        diff1 = pred[:, 1:, :] - pred[:, :-1, :]  # [B, H-1, D]

        # Compute second-order differences (jerk)
        diff2 = diff1[:, 1:, :] - diff1[:, :-1, :]  # [B, H-2, D]

        # Compute norm
        if self.use_l2:
            norm = torch.sqrt((diff2 ** 2).sum(dim=-1) + 1e-8)  # [B, H-2]
        else:
            norm = torch.abs(diff2).sum(dim=-1)  # [B, H-2]

        # Apply mask if provided
        if mask is not None:
            # Mask for 2nd differences (valid if all 3 steps are valid)
            diff2_mask = mask[:, 2:] * mask[:, 1:-1] * mask[:, :-2]  # [B, H-2]
            norm = norm * diff2_mask

            if self.reduction == "mean":
                return norm.sum() / (diff2_mask.sum() + 1e-8)
            elif self.reduction == "sum":
                return norm.sum()
            else:
                return norm
        else:
            if self.reduction == "mean":
                return norm.mean()
            elif self.reduction == "sum":
                return norm.sum()
            else:
                return norm


class VelocitySmoothnessLoss(SmoothnessLoss):
    """Convenience class for velocity smoothness in PV/PVA modes."""

    def __init__(self, mode: str = "PVA", **kwargs):
        # Velocity indices based on mode
        if mode == "PVA":
            target_indices = (3, 6)
        elif mode == "PV":
            target_indices = (3, 6)
        elif mode == "V" or mode == "VA":
            target_indices = (0, 3)
        else:
            target_indices = None

        super().__init__(target_indices=target_indices, **kwargs)


class AccelerationSmoothnessLoss(SmoothnessLoss):
    """Convenience class for acceleration smoothness in PVA mode."""

    def __init__(self, mode: str = "PVA", **kwargs):
        # Acceleration indices based on mode
        if mode == "PVA":
            target_indices = (6, 9)
        elif mode == "VA":
            target_indices = (3, 6)
        elif mode == "A":
            target_indices = (0, 3)
        else:
            target_indices = None

        super().__init__(target_indices=target_indices, **kwargs)

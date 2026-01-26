# Copyright 2026 UAV-VLA Embodied AI Laboratory
# Base Regression Losses: L1, MSE, Huber (SmoothL1)

"""
Base regression losses for continuous control.

All losses support:
- Per-component weighting (position, velocity, acceleration, yaw)
- Temporal weighting (later steps can be weighted more)
- Masking for variable-length sequences
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple


class BaseRegressionLoss(nn.Module):
    """Base class for regression losses with component weighting."""

    def __init__(
        self,
        component_weights: Optional[Dict[str, float]] = None,
        temporal_weights: Optional[torch.Tensor] = None,
        reduction: str = "mean",
    ):
        """
        Initialize base regression loss.

        Args:
            component_weights: Dict mapping component names to weights
                              e.g., {"position": 1.0, "velocity": 0.5, "acceleration": 0.3}
            temporal_weights: Tensor of shape [H] for weighting each horizon step
            reduction: 'mean', 'sum', or 'none'
        """
        super().__init__()
        self.component_weights = component_weights or {}
        self.temporal_weights = temporal_weights
        self.reduction = reduction

    def _apply_weights(
        self,
        loss: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Apply temporal weights and mask to loss tensor."""
        # loss shape: [B, H, D] or [B, H]

        # Apply temporal weights
        if self.temporal_weights is not None:
            weights = self.temporal_weights.to(loss.device)
            if loss.dim() == 3:
                weights = weights.unsqueeze(0).unsqueeze(-1)  # [1, H, 1]
            else:
                weights = weights.unsqueeze(0)  # [1, H]
            loss = loss * weights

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

    def _compute_component_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        component_indices: Dict[str, Tuple[int, int]],
        loss_fn: callable,
    ) -> torch.Tensor:
        """Compute weighted loss per component."""
        total_loss = 0.0
        total_weight = 0.0

        for name, (start, end) in component_indices.items():
            weight = self.component_weights.get(name, 1.0)
            if weight <= 0:
                continue

            pred_comp = pred[..., start:end]
            target_comp = target[..., start:end]
            comp_loss = loss_fn(pred_comp, target_comp)

            total_loss = total_loss + weight * comp_loss
            total_weight += weight

        if total_weight > 0:
            return total_loss / total_weight
        return total_loss


class L1Loss(BaseRegressionLoss):
    """L1 (Mean Absolute Error) Loss."""

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        component_indices: Optional[Dict[str, Tuple[int, int]]] = None,
    ) -> torch.Tensor:
        """
        Compute L1 loss.

        Args:
            pred: Predictions [B, H, D]
            target: Ground truth [B, H, D]
            mask: Optional mask [B, H] or [B, H, D]
            component_indices: Optional dict mapping component names to (start, end) indices

        Returns:
            Scalar loss tensor
        """
        if component_indices and self.component_weights:
            loss = self._compute_component_loss(
                pred, target, component_indices,
                lambda p, t: torch.abs(p - t).mean()
            )
        else:
            loss = torch.abs(pred - target)
            loss = self._apply_weights(loss, mask)

        return loss


class MSELoss(BaseRegressionLoss):
    """Mean Squared Error Loss."""

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        component_indices: Optional[Dict[str, Tuple[int, int]]] = None,
    ) -> torch.Tensor:
        """Compute MSE loss."""
        if component_indices and self.component_weights:
            loss = self._compute_component_loss(
                pred, target, component_indices,
                lambda p, t: ((p - t) ** 2).mean()
            )
        else:
            loss = (pred - target) ** 2
            loss = self._apply_weights(loss, mask)

        return loss


class HuberLoss(BaseRegressionLoss):
    """Huber (Smooth L1) Loss - robust to outliers."""

    def __init__(
        self,
        delta: float = 1.0,
        component_weights: Optional[Dict[str, float]] = None,
        temporal_weights: Optional[torch.Tensor] = None,
        reduction: str = "mean",
    ):
        """
        Initialize Huber loss.

        Args:
            delta: Threshold for switching between L1 and L2
            component_weights: Per-component weights
            temporal_weights: Per-timestep weights
            reduction: Reduction mode
        """
        super().__init__(component_weights, temporal_weights, reduction)
        self.delta = delta

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        component_indices: Optional[Dict[str, Tuple[int, int]]] = None,
    ) -> torch.Tensor:
        """Compute Huber loss."""
        if component_indices and self.component_weights:
            loss = self._compute_component_loss(
                pred, target, component_indices,
                lambda p, t: F.smooth_l1_loss(p, t, beta=self.delta, reduction="mean")
            )
        else:
            loss = F.smooth_l1_loss(pred, target, beta=self.delta, reduction="none")
            loss = self._apply_weights(loss, mask)

        return loss

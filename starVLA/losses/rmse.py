# Copyright 2026 UAV-VLA Embodied AI Laboratory
# RMSE Loss

"""
RMSE (Root Mean Squared Error) Loss.

Useful as both a loss and a metric for trajectory prediction.
"""

import torch
import torch.nn as nn
from typing import Optional


class RMSELoss(nn.Module):
    """Root Mean Squared Error Loss."""

    def __init__(self, eps: float = 1e-8, reduction: str = "mean"):
        """
        Initialize RMSE loss.

        Args:
            eps: Small constant for numerical stability
            reduction: 'mean', 'sum', or 'none'
        """
        super().__init__()
        self.eps = eps
        self.reduction = reduction

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute RMSE loss.

        Args:
            pred: Predictions [B, H, D]
            target: Ground truth [B, H, D]
            mask: Optional mask [B, H]

        Returns:
            RMSE loss (scalar or per-sample depending on reduction)
        """
        # Squared error
        se = (pred - target) ** 2

        # Apply mask if provided
        if mask is not None:
            if mask.dim() == 2:
                mask = mask.unsqueeze(-1)  # [B, H, 1]
            se = se * mask

        # Mean over dimensions
        if self.reduction == "none":
            # Per-sample RMSE
            mse = se.mean(dim=(1, 2))  # [B]
            return torch.sqrt(mse + self.eps)
        elif self.reduction == "mean":
            if mask is not None:
                mse = se.sum() / (mask.sum() * pred.shape[-1] + self.eps)
            else:
                mse = se.mean()
            return torch.sqrt(mse + self.eps)
        else:  # sum
            mse = se.mean(dim=-1).sum()
            return torch.sqrt(mse + self.eps)


class PerComponentRMSE(nn.Module):
    """RMSE computed separately for each component (P, V, A)."""

    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        component_indices: dict,
    ) -> dict:
        """
        Compute per-component RMSE.

        Args:
            pred: Predictions [B, H, D]
            target: Ground truth [B, H, D]
            component_indices: Dict mapping component names to (start, end) indices

        Returns:
            Dict mapping component names to RMSE values
        """
        results = {}

        for name, (start, end) in component_indices.items():
            pred_comp = pred[..., start:end]
            target_comp = target[..., start:end]

            se = (pred_comp - target_comp) ** 2
            mse = se.mean()
            rmse = torch.sqrt(mse + self.eps)

            results[f"rmse_{name}"] = rmse

        return results

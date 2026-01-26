# Copyright 2026 UAV-VLA Embodied AI Laboratory
# Endpoint Loss

"""
Endpoint Loss: Penalizes error at the final predicted position.

Critical for trajectory prediction where reaching the correct endpoint is important.
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple


class EndpointLoss(nn.Module):
    """
    Endpoint Loss - penalizes error at the final horizon step.

    L_endpoint = || p_pred[H-1] - p_gt[H-1] ||_2

    Can be applied to:
    - Position only (most common)
    - Full state (position + velocity + acceleration)
    """

    def __init__(
        self,
        position_only: bool = True,
        position_indices: Tuple[int, int] = (0, 3),
        use_l2: bool = True,
        reduction: str = "mean",
    ):
        """
        Initialize Endpoint loss.

        Args:
            position_only: If True, only compute on position components
            position_indices: (start, end) indices for position in state vector
            use_l2: If True, use L2 norm; else use L1
            reduction: 'mean', 'sum', or 'none'
        """
        super().__init__()
        self.position_only = position_only
        self.position_indices = position_indices
        self.use_l2 = use_l2
        self.reduction = reduction

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute endpoint loss.

        Args:
            pred: Predictions [B, H, D]
            target: Ground truth [B, H, D]
            mask: Optional mask [B, H] - used to find valid endpoints

        Returns:
            Endpoint loss
        """
        B, H, D = pred.shape

        # Get endpoint (last valid step)
        if mask is not None:
            # Find last valid index for each sample
            # mask shape: [B, H]
            valid_lens = mask.sum(dim=1).long()  # [B]
            endpoint_indices = (valid_lens - 1).clamp(min=0)  # [B]

            # Gather endpoints
            batch_indices = torch.arange(B, device=pred.device)
            pred_endpoint = pred[batch_indices, endpoint_indices]  # [B, D]
            target_endpoint = target[batch_indices, endpoint_indices]  # [B, D]
        else:
            # Use last step
            pred_endpoint = pred[:, -1, :]  # [B, D]
            target_endpoint = target[:, -1, :]  # [B, D]

        # Extract position if needed
        if self.position_only:
            start, end = self.position_indices
            pred_endpoint = pred_endpoint[:, start:end]
            target_endpoint = target_endpoint[:, start:end]

        # Compute distance
        diff = pred_endpoint - target_endpoint

        if self.use_l2:
            # Euclidean distance
            dist = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-8)  # [B]
        else:
            # L1 distance
            dist = torch.abs(diff).sum(dim=-1)  # [B]

        # Reduce
        if self.reduction == "mean":
            return dist.mean()
        elif self.reduction == "sum":
            return dist.sum()
        else:
            return dist


class FinalDisplacementError(nn.Module):
    """
    Final Displacement Error (FDE) - common trajectory prediction metric.

    Computes Euclidean distance between predicted and ground truth endpoints.
    """

    def __init__(self, position_indices: Tuple[int, int] = (0, 3)):
        super().__init__()
        self.position_indices = position_indices

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute FDE.

        Args:
            pred: Predictions [B, H, D]
            target: Ground truth [B, H, D]

        Returns:
            Mean FDE
        """
        start, end = self.position_indices

        pred_end = pred[:, -1, start:end]  # [B, 3]
        target_end = target[:, -1, start:end]  # [B, 3]

        fde = torch.sqrt(((pred_end - target_end) ** 2).sum(dim=-1) + 1e-8)

        return fde.mean()

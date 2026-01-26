# Copyright 2026 UAV-VLA Embodied AI Laboratory
# Physics Consistency Loss

"""
Physics Consistency Loss for trajectory prediction.

Enforces physical constraints between position, velocity, and acceleration.

For PVA mode:
- r_p = p_{t+1} - (p_t + v_t*dt + 0.5*a_t*dt^2)
- r_v = v_{t+1} - (v_t + a_t*dt)
- L_physics = mean(SmoothL1(r_p) + SmoothL1(r_v))

For PV mode:
- r_p = p_{t+1} - (p_t + v_t*dt)
- L_physics = mean(SmoothL1(r_p))
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Literal


class PhysicsConsistencyLoss(nn.Module):
    """
    Physics consistency loss ensuring kinematic constraints.

    Penalizes predictions that violate basic physics:
    - Position should be consistent with velocity integration
    - Velocity should be consistent with acceleration integration
    """

    def __init__(
        self,
        mode: Literal["PV", "PVA"] = "PVA",
        dt: float = 0.2,
        position_weight: float = 1.0,
        velocity_weight: float = 1.0,
        use_huber: bool = True,
        huber_delta: float = 1.0,
        reduction: str = "mean",
    ):
        """
        Initialize physics consistency loss.

        Args:
            mode: 'PV' or 'PVA' - determines which constraints to apply
            dt: Time step between predictions (default 0.2s = 5Hz)
            position_weight: Weight for position consistency term
            velocity_weight: Weight for velocity consistency term (only for PVA)
            use_huber: If True, use Huber loss; else use L2
            huber_delta: Delta for Huber loss
            reduction: 'mean', 'sum', or 'none'
        """
        super().__init__()
        self.mode = mode
        self.dt = dt
        self.position_weight = position_weight
        self.velocity_weight = velocity_weight
        self.use_huber = use_huber
        self.huber_delta = huber_delta
        self.reduction = reduction

        # Component indices based on mode
        if mode == "PVA":
            self.p_idx = (0, 3)
            self.v_idx = (3, 6)
            self.a_idx = (6, 9)
        elif mode == "PV":
            self.p_idx = (0, 3)
            self.v_idx = (3, 6)
            self.a_idx = None
        else:
            raise ValueError(f"Unsupported mode: {mode}. Use 'PV' or 'PVA'.")

    def _extract_components(self, x: torch.Tensor):
        """Extract P, V, A components from state tensor."""
        p = x[..., self.p_idx[0]:self.p_idx[1]]
        v = x[..., self.v_idx[0]:self.v_idx[1]]
        a = x[..., self.a_idx[0]:self.a_idx[1]] if self.a_idx else None
        return p, v, a

    def _compute_residual_loss(self, residual: torch.Tensor) -> torch.Tensor:
        """Compute loss on residual."""
        if self.use_huber:
            return F.smooth_l1_loss(
                residual,
                torch.zeros_like(residual),
                beta=self.huber_delta,
                reduction="none"
            )
        else:
            return residual ** 2

    def forward(
        self,
        pred: torch.Tensor,
        target: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute physics consistency loss.

        Args:
            pred: Predictions [B, H, D]
            target: Ground truth [B, H, D] (optional, can use pred for self-consistency)
            mask: Optional mask [B, H]

        Returns:
            Physics consistency loss
        """
        # Use predictions for self-consistency if target not provided
        x = pred

        B, H, D = x.shape

        # Extract components
        p, v, a = self._extract_components(x)

        total_loss = 0.0
        n_terms = 0

        # Position consistency: p_{t+1} = p_t + v_t * dt (+ 0.5 * a_t * dt^2 for PVA)
        p_curr = p[:, :-1, :]  # [B, H-1, 3]
        p_next = p[:, 1:, :]   # [B, H-1, 3]
        v_curr = v[:, :-1, :]  # [B, H-1, 3]

        if self.mode == "PVA" and a is not None:
            a_curr = a[:, :-1, :]  # [B, H-1, 3]
            p_pred = p_curr + v_curr * self.dt + 0.5 * a_curr * self.dt ** 2
        else:
            p_pred = p_curr + v_curr * self.dt

        r_p = p_next - p_pred  # Position residual
        loss_p = self._compute_residual_loss(r_p)

        if mask is not None:
            diff_mask = (mask[:, 1:] * mask[:, :-1]).unsqueeze(-1)  # [B, H-1, 1]
            loss_p = loss_p * diff_mask

        total_loss = total_loss + self.position_weight * loss_p.sum(dim=-1)  # [B, H-1]
        n_terms += 1

        # Velocity consistency (only for PVA): v_{t+1} = v_t + a_t * dt
        if self.mode == "PVA" and a is not None:
            v_next = v[:, 1:, :]
            a_curr = a[:, :-1, :]
            v_pred = v[:, :-1, :] + a_curr * self.dt

            r_v = v_next - v_pred  # Velocity residual
            loss_v = self._compute_residual_loss(r_v)

            if mask is not None:
                loss_v = loss_v * diff_mask

            total_loss = total_loss + self.velocity_weight * loss_v.sum(dim=-1)
            n_terms += 1

        # Reduce
        if self.reduction == "mean":
            if mask is not None:
                diff_mask_sum = (mask[:, 1:] * mask[:, :-1]).sum()
                return total_loss.sum() / (diff_mask_sum * n_terms + 1e-8)
            return total_loss.mean() / n_terms
        elif self.reduction == "sum":
            return total_loss.sum() / n_terms
        else:
            return total_loss / n_terms

    def compute_metrics(self, pred: torch.Tensor) -> dict:
        """
        Compute physics consistency metrics (not for training).

        Args:
            pred: Predictions [B, H, D]

        Returns:
            Dict with position/velocity residual statistics
        """
        p, v, a = self._extract_components(pred)

        metrics = {}

        # Position residual
        p_curr, p_next = p[:, :-1, :], p[:, 1:, :]
        v_curr = v[:, :-1, :]

        if self.mode == "PVA" and a is not None:
            a_curr = a[:, :-1, :]
            p_pred = p_curr + v_curr * self.dt + 0.5 * a_curr * self.dt ** 2
        else:
            p_pred = p_curr + v_curr * self.dt

        r_p = (p_next - p_pred).abs()
        metrics["position_residual_mean"] = r_p.mean().item()
        metrics["position_residual_max"] = r_p.max().item()

        # Velocity residual (PVA only)
        if self.mode == "PVA" and a is not None:
            v_next = v[:, 1:, :]
            v_pred = v[:, :-1, :] + a[:, :-1, :] * self.dt
            r_v = (v_next - v_pred).abs()
            metrics["velocity_residual_mean"] = r_v.mean().item()
            metrics["velocity_residual_max"] = r_v.max().item()

        return metrics

# Copyright 2026 UAV-VLA Embodied AI Laboratory
# LossManager: Modular loss orchestration for continuous control

"""
LossManager: Orchestrates multiple loss functions with configurable weights.

Supports dynamic enabling/disabling of losses via Hydra configuration.
All losses operate on [B, H, D] tensors (batch, horizon, dimension).
"""

import torch
import torch.nn as nn
from typing import Dict, Optional, List, Literal
from dataclasses import dataclass, field

from .base_regression import HuberLoss, L1Loss, MSELoss
from .rmse import RMSELoss
from .endpoint import EndpointLoss
from .smoothness import SmoothnessLoss, JerkLoss
from .physics_consistency import PhysicsConsistencyLoss
from .directional_intent import DirectionalIntentLoss


@dataclass
class LossConfig:
    """Configuration for LossManager."""
    # Output mode determines component indices
    output_mode: Literal["P", "V", "A", "PV", "VA", "PVA"] = "PVA"
    dt: float = 0.2  # Time step (5Hz)

    # Loss enables
    enable_base: bool = True
    enable_rmse: bool = False
    enable_endpoint: bool = True
    enable_smoothness: bool = True
    enable_jerk: bool = False
    enable_physics: bool = True
    enable_directional: bool = True

    # Loss weights (lambda values)
    lambda_base: float = 1.0
    lambda_rmse: float = 0.1
    lambda_endpoint: float = 0.5
    lambda_smoothness: float = 0.1
    lambda_jerk: float = 0.05
    lambda_physics: float = 0.3
    lambda_directional: float = 0.2

    # Base loss type
    base_loss_type: Literal["huber", "l1", "mse"] = "huber"
    huber_delta: float = 1.0

    # Component weights for base loss
    w_pos: float = 1.0
    w_vel: float = 0.5
    w_acc: float = 0.3
    w_yaw: float = 0.5

    # Physics consistency
    physics_position_weight: float = 1.0
    physics_velocity_weight: float = 1.0


class LossManager(nn.Module):
    """
    Modular loss manager for UAV trajectory prediction.

    Combines multiple loss functions with configurable weights.
    All losses are computed on predictions [B, H, D] and targets [B, H, D].
    """

    def __init__(self, config: LossConfig):
        """
        Initialize LossManager.

        Args:
            config: LossConfig with enable flags and weights
        """
        super().__init__()
        self.config = config

        # Determine component indices based on output mode
        self.component_indices = self._get_component_indices(config.output_mode)

        # Build component weights dict
        self.component_weights = self._build_component_weights()

        # Initialize loss functions
        self._init_losses()

    def _get_component_indices(self, mode: str) -> Dict[str, tuple]:
        """Get component indices based on output mode."""
        indices = {}
        offset = 0

        if "P" in mode:
            indices["position"] = (offset, offset + 3)
            offset += 3
        if "V" in mode:
            indices["velocity"] = (offset, offset + 3)
            offset += 3
        if "A" in mode:
            indices["acceleration"] = (offset, offset + 3)
            offset += 3

        return indices

    def _build_component_weights(self) -> Dict[str, float]:
        """Build component weights dict from config."""
        weights = {}
        if "position" in self.component_indices:
            weights["position"] = self.config.w_pos
        if "velocity" in self.component_indices:
            weights["velocity"] = self.config.w_vel
        if "acceleration" in self.component_indices:
            weights["acceleration"] = self.config.w_acc
        return weights

    def _init_losses(self):
        """Initialize all loss functions."""
        cfg = self.config

        # Base regression loss
        if cfg.enable_base:
            if cfg.base_loss_type == "huber":
                self.base_loss = HuberLoss(
                    delta=cfg.huber_delta,
                    component_weights=self.component_weights,
                )
            elif cfg.base_loss_type == "l1":
                self.base_loss = L1Loss(component_weights=self.component_weights)
            else:
                self.base_loss = MSELoss(component_weights=self.component_weights)
        else:
            self.base_loss = None

        # RMSE loss
        self.rmse_loss = RMSELoss() if cfg.enable_rmse else None

        # Endpoint loss
        if cfg.enable_endpoint and "position" in self.component_indices:
            self.endpoint_loss = EndpointLoss(
                position_only=True,
                position_indices=self.component_indices["position"],
            )
        else:
            self.endpoint_loss = None

        # Smoothness loss (on velocity if available, else position)
        if cfg.enable_smoothness:
            if "velocity" in self.component_indices:
                target_idx = self.component_indices["velocity"]
            elif "position" in self.component_indices:
                target_idx = self.component_indices["position"]
            else:
                target_idx = None
            self.smoothness_loss = SmoothnessLoss(target_indices=target_idx)
        else:
            self.smoothness_loss = None

        # Jerk loss (on acceleration if available)
        if cfg.enable_jerk and "acceleration" in self.component_indices:
            self.jerk_loss = JerkLoss(
                target_indices=self.component_indices["acceleration"]
            )
        else:
            self.jerk_loss = None

        # Physics consistency loss
        if cfg.enable_physics and cfg.output_mode in ["PV", "PVA"]:
            self.physics_loss = PhysicsConsistencyLoss(
                mode=cfg.output_mode,
                dt=cfg.dt,
                position_weight=cfg.physics_position_weight,
                velocity_weight=cfg.physics_velocity_weight,
            )
        else:
            self.physics_loss = None

        # Directional intent loss
        if cfg.enable_directional and "position" in self.component_indices:
            self.directional_loss = DirectionalIntentLoss(
                position_indices=self.component_indices["position"]
            )
        else:
            self.directional_loss = None

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute all enabled losses.

        Args:
            pred: Predictions [B, H, D]
            target: Ground truth [B, H, D]
            mask: Optional mask [B, H]

        Returns:
            Dictionary containing:
            - 'total_loss': Weighted sum of all losses
            - Individual loss values for logging
        """
        cfg = self.config
        losses = {}
        total_loss = 0.0

        # Base regression loss
        if self.base_loss is not None:
            loss = self.base_loss(pred, target, mask, self.component_indices)
            losses["loss_base"] = loss
            total_loss = total_loss + cfg.lambda_base * loss

        # RMSE loss
        if self.rmse_loss is not None:
            loss = self.rmse_loss(pred, target, mask)
            losses["loss_rmse"] = loss
            total_loss = total_loss + cfg.lambda_rmse * loss

        # Endpoint loss
        if self.endpoint_loss is not None:
            loss = self.endpoint_loss(pred, target, mask)
            losses["loss_endpoint"] = loss
            total_loss = total_loss + cfg.lambda_endpoint * loss

        # Smoothness loss
        if self.smoothness_loss is not None:
            loss = self.smoothness_loss(pred, mask)
            losses["loss_smoothness"] = loss
            total_loss = total_loss + cfg.lambda_smoothness * loss

        # Jerk loss
        if self.jerk_loss is not None:
            loss = self.jerk_loss(pred, mask)
            losses["loss_jerk"] = loss
            total_loss = total_loss + cfg.lambda_jerk * loss

        # Physics consistency loss
        if self.physics_loss is not None:
            loss = self.physics_loss(pred, target, mask)
            losses["loss_physics"] = loss
            total_loss = total_loss + cfg.lambda_physics * loss

        # Directional intent loss
        if self.directional_loss is not None:
            loss = self.directional_loss(pred, target, mask)
            losses["loss_directional"] = loss
            total_loss = total_loss + cfg.lambda_directional * loss

        losses["total_loss"] = total_loss

        return losses

    def get_enabled_losses(self) -> List[str]:
        """Get list of enabled loss names."""
        enabled = []
        if self.base_loss is not None:
            enabled.append("base")
        if self.rmse_loss is not None:
            enabled.append("rmse")
        if self.endpoint_loss is not None:
            enabled.append("endpoint")
        if self.smoothness_loss is not None:
            enabled.append("smoothness")
        if self.jerk_loss is not None:
            enabled.append("jerk")
        if self.physics_loss is not None:
            enabled.append("physics")
        if self.directional_loss is not None:
            enabled.append("directional")
        return enabled

    def __repr__(self) -> str:
        enabled = self.get_enabled_losses()
        return f"LossManager(mode={self.config.output_mode}, enabled={enabled})"


def create_loss_manager(
    output_mode: str = "PVA",
    dt: float = 0.2,
    loss_config: Optional[Dict] = None,
) -> LossManager:
    """
    Factory function to create LossManager from config dict.

    Args:
        output_mode: Output mode (P, PV, PVA, etc.)
        dt: Time step
        loss_config: Optional dict with loss configuration

    Returns:
        Configured LossManager
    """
    cfg = LossConfig(output_mode=output_mode, dt=dt)

    if loss_config:
        for key, value in loss_config.items():
            if hasattr(cfg, key):
                setattr(cfg, key, value)

    return LossManager(cfg)


# Default loss configurations for different scenarios
DEFAULT_LOSS_CONFIGS = {
    "minimal": {
        "enable_base": True,
        "enable_rmse": False,
        "enable_endpoint": True,
        "enable_smoothness": False,
        "enable_jerk": False,
        "enable_physics": False,
        "enable_directional": False,
        "lambda_base": 1.0,
        "lambda_endpoint": 0.5,
    },
    "balanced": {
        "enable_base": True,
        "enable_rmse": False,
        "enable_endpoint": True,
        "enable_smoothness": True,
        "enable_jerk": False,
        "enable_physics": True,
        "enable_directional": True,
        "lambda_base": 1.0,
        "lambda_endpoint": 0.5,
        "lambda_smoothness": 0.1,
        "lambda_physics": 0.3,
        "lambda_directional": 0.2,
    },
    "physics_heavy": {
        "enable_base": True,
        "enable_rmse": False,
        "enable_endpoint": True,
        "enable_smoothness": True,
        "enable_jerk": True,
        "enable_physics": True,
        "enable_directional": True,
        "lambda_base": 1.0,
        "lambda_endpoint": 0.3,
        "lambda_smoothness": 0.2,
        "lambda_jerk": 0.1,
        "lambda_physics": 0.5,
        "lambda_directional": 0.2,
    },
}

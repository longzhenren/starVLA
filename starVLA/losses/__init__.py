# Copyright 2026 UAV-VLA Amur@BUAA-ColaLAB
# Modular Loss Manager for Continuous Control

from .loss_manager import LossManager, LossConfig, create_loss_manager
from .base_regression import HuberLoss, L1Loss, MSELoss
from .rmse import RMSELoss
from .endpoint import EndpointLoss
from .smoothness import SmoothnessLoss, JerkLoss
from .physics_consistency import PhysicsConsistencyLoss
from .directional_intent import DirectionalIntentLoss

__all__ = [
    "LossManager",
    "LossConfig",
    "create_loss_manager",
    "HuberLoss",
    "L1Loss",
    "MSELoss",
    "RMSELoss",
    "EndpointLoss",
    "SmoothnessLoss",
    "JerkLoss",
    "PhysicsConsistencyLoss",
    "DirectionalIntentLoss",
]

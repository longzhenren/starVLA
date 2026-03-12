# Copyright 2026 UAV-VLA Amur@BUAA-ColaLAB
# Smoothness and Jerk Losses

"""
Temporal Smoothness Losses for trajectory prediction.

时间平滑性损失 -- 惩罚轨迹中的非平滑运动，鼓励物理上合理的运动轨迹。

包含两种损失:
  - SmoothnessLoss (一阶差分): 惩罚相邻时间步之间的突变
    diff = pred[:, 1:, :] - pred[:, :-1, :] → [B, H-1, D]
  - JerkLoss (二阶差分): 惩罚加速度的突变 (急动度)
    diff2 = diff1[:, 1:, :] - diff1[:, :-1, :] → [B, H-2, D]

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

    一阶平滑性损失 -- 惩罚相邻时间步之间的状态突变。

    L_smooth = mean(|| u_{t+1} - u_t ||)

    其中 u 可以是:
    - 速度 (velocity): 确保速度曲线平滑
    - 位置差分 (position differences): 确保运动平滑
    - 完整状态 (full state)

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

        初始化平滑性损失。

        Args:
            target_indices: 目标分量的索引范围 (start, end)。
                           例如速度: (3, 6)，位置: (0, 3)。
                           若为 None 则对完整状态向量计算。
            use_l2: 若为 True 使用 L2 范数; 否则使用 L1 范数
            reduction: 规约方式 — 'mean', 'sum', 'none'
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

        计算预测轨迹的平滑性损失 (仅依赖预测值，不需要真值)。

        Args:
            pred: 预测值 [B, H, D] — B=批大小, H=预测时域, D=状态维度
            mask: 可选掩码 [B, H]

        Returns:
            平滑性损失 (标量)
        """
        # 提取目标分量 (如速度或位置)
        # pred [B, H, D] → pred[..., start:end] → [B, H, D_sub]
        # Extract target component
        if self.target_indices is not None:
            start, end = self.target_indices
            pred = pred[..., start:end]

        # 计算相邻时间步的差分 (一阶差分)
        # pred[:, 1:, :] - pred[:, :-1, :]: 第 t+1 步减第 t 步
        # [B, H, D_sub] → [B, H-1, D_sub]，时域减少一步
        # Compute temporal differences
        diff = pred[:, 1:, :] - pred[:, :-1, :]  # [B, H-1, D]

        # 计算差分向量的范数
        # Compute norm
        if self.use_l2:
            # L2 范数: sqrt(Σ(diff²)) 沿最后一维 → [B, H-1]
            norm = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-8)  # [B, H-1]
        else:
            # L1 范数: Σ|diff| 沿最后一维 → [B, H-1]
            norm = torch.abs(diff).sum(dim=-1)  # [B, H-1]

        # 施加掩码: 差分步有效当且仅当相邻两步均有效
        # Apply mask if provided
        if mask is not None:
            # 差分掩码: 两个相邻步都有效时该差分才有效
            # mask[:, 1:] 和 mask[:, :-1] 逐元素相乘 → [B, H-1]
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

    二阶平滑性损失 (急动度最小化) -- 惩罚加速度的变化率。

    L_jerk = mean(|| (u_{t+1} - u_t) - (u_t - u_{t-1}) ||)

    计算过程:
      1. 一阶差分: diff1 = pred[:, 1:, :] - pred[:, :-1, :]  → [B, H-1, D]
      2. 二阶差分: diff2 = diff1[:, 1:, :] - diff1[:, :-1, :] → [B, H-2, D]
         时域再减少一步

    对于 PVA 模式，通常对加速度分量 (6:9) 应用此损失以最小化急动度。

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

        初始化急动度损失。

        Args:
            target_indices: 目标分量索引范围 (start, end)。
                           对于 PVA 模式，使用 (6, 9) 表示加速度分量。
            use_l2: 若为 True 使用 L2 范数; 否则使用 L1 范数
            reduction: 规约方式 — 'mean', 'sum', 'none'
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

        计算急动度损失 (二阶差分的范数)。

        Args:
            pred: 预测值 [B, H, D]
            mask: 可选掩码 [B, H]

        Returns:
            急动度损失 (标量)
        """
        # 提取目标分量
        # pred [B, H, D] → [B, H, D_sub]
        # Extract target component
        if self.target_indices is not None:
            start, end = self.target_indices
            pred = pred[..., start:end]

        # 一阶差分: 相邻步之差 → [B, H-1, D]
        # Compute first-order differences
        diff1 = pred[:, 1:, :] - pred[:, :-1, :]  # [B, H-1, D]

        # 二阶差分 (急动度): 一阶差分的差分 → [B, H-2, D]
        # 即 (u_{t+1} - u_t) - (u_t - u_{t-1}) = u_{t+1} - 2*u_t + u_{t-1}
        # Compute second-order differences (jerk)
        diff2 = diff1[:, 1:, :] - diff1[:, :-1, :]  # [B, H-2, D]

        # 计算二阶差分向量的范数
        # Compute norm
        if self.use_l2:
            # L2 范数: sqrt(Σ(diff2²)) → [B, H-2]
            norm = torch.sqrt((diff2 ** 2).sum(dim=-1) + 1e-8)  # [B, H-2]
        else:
            # L1 范数: Σ|diff2| → [B, H-2]
            norm = torch.abs(diff2).sum(dim=-1)  # [B, H-2]

        # 施加掩码: 二阶差分需要连续三步均有效
        # Apply mask if provided
        if mask is not None:
            # 二阶差分掩码: 需要第 t, t+1, t+2 三步均有效
            # mask[:, 2:] * mask[:, 1:-1] * mask[:, :-2] → [B, H-2]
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
    """
    Convenience class for velocity smoothness.

    速度平滑性损失 -- 根据输出模式自动定位速度分量索引的便捷类。
    PWVA: 速度在 [6, 9); PW: 无速度分量。
    """

    def __init__(self, mode: str = "PWVA", **kwargs):
        if mode == "PWVA":
            target_indices = (6, 9)
        else:
            target_indices = None

        super().__init__(target_indices=target_indices, **kwargs)


class AccelerationSmoothnessLoss(SmoothnessLoss):
    """
    Convenience class for acceleration smoothness.

    加速度平滑性损失 -- 根据输出模式自动定位加速度分量索引的便捷类。
    PWVA: 加速度在 [9, 12); PW: 无加速度分量。
    """

    def __init__(self, mode: str = "PWVA", **kwargs):
        if mode == "PWVA":
            target_indices = (9, 12)
        else:
            target_indices = None

        super().__init__(target_indices=target_indices, **kwargs)

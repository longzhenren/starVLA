# Copyright 2026 UAV-VLA Amur@BUAA-ColaLAB
# Directional Intent Loss

"""
Directional Intent Loss for trajectory prediction.

方向意图损失 -- 确保预测轨迹的运动方向与真值一致。
使用余弦相似度衡量预测位移方向与真值位移方向的对齐程度。

核心计算:
  1. 位移向量: d_pred = pred_pos[:, 1:, :] - pred_pos[:, :-1, :] → [B, H-1, 3]
              d_gt   = target_pos[:, 1:, :] - target_pos[:, :-1, :] → [B, H-1, 3]
  2. 归一化后计算余弦相似度: cos_sim = dot(d_pred_norm, d_gt_norm) → [B, H-1]
  3. 损失: L_dir = mean(1 - cos_sim)
     方向对齐时 cos=1, L=0; 方向相反时 cos=-1, L=2
  4. 静止掩码: 忽略位移接近零的时间步 (无法定义方向)

L_dir = mean(1 - cos(d_pred, d_gt))

Ensures the predicted trajectory moves in the correct direction.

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

    基于余弦相似度的方向意图损失。
    惩罚预测轨迹中运动方向错误的时间步。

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

        初始化方向意图损失。

        Args:
            position_indices: 位置分量在状态向量中的索引范围 (start, end)
                             例如 PVA 模式下为 (0, 3)
            eps: 极小常数，防止零向量除法导致 NaN
            reduction: 规约方式 — 'mean', 'sum', 'none'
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

        计算方向意图损失。

        Args:
            pred: 预测值 [B, H, D] — B=批大小, H=预测时域, D=状态维度
            target: 真值 [B, H, D]
            mask: 可选掩码 [B, H]

        Returns:
            方向意图损失 (标量)
        """
        start, end = self.position_indices

        # 从状态向量中提取位置分量
        # pred [B, H, D] → pred_pos [B, H, 3] (仅 x, y, z)
        # Extract positions
        pred_pos = pred[..., start:end]  # [B, H, 3]
        target_pos = target[..., start:end]  # [B, H, 3]

        # 计算相邻步的位移向量 (方向向量)
        # 第 t+1 步位置减第 t 步位置 → 位移方向
        # [B, H, 3] → [B, H-1, 3]，时域减少一步
        # Compute displacement vectors
        d_pred = pred_pos[:, 1:, :] - pred_pos[:, :-1, :]  # [B, H-1, 3] — 预测位移向量
        d_gt = target_pos[:, 1:, :] - target_pos[:, :-1, :]  # [B, H-1, 3] — 真值位移向量

        # 计算位移向量的 L2 范数 (模长)
        # [B, H-1, 3] → [B, H-1, 1]，保留最后一维以便后续广播除法
        # Compute norms
        norm_pred = torch.norm(d_pred, dim=-1, keepdim=True) + self.eps  # [B, H-1, 1]
        norm_gt = torch.norm(d_gt, dim=-1, keepdim=True) + self.eps  # [B, H-1, 1]

        # 归一化为单位方向向量: d / ||d|| → [B, H-1, 3]
        # Normalize vectors
        d_pred_norm = d_pred / norm_pred   # [B, H-1, 3] — 预测单位方向
        d_gt_norm = d_gt / norm_gt         # [B, H-1, 3] — 真值单位方向

        # 计算余弦相似度: 逐元素相乘后沿最后一维求和
        # [B, H-1, 3] * [B, H-1, 3] → sum → [B, H-1]
        # 值域 [-1, 1]: 1=完全同向, 0=垂直, -1=完全反向
        # Compute cosine similarity
        cos_sim = (d_pred_norm * d_gt_norm).sum(dim=-1)  # [B, H-1]

        # 损失 = 1 - cos_sim → 值域 [0, 2]
        # 同向时 loss=0, 反向时 loss=2
        # Loss = 1 - cos_sim (0 when aligned, 2 when opposite)
        loss = 1.0 - cos_sim  # [B, H-1]

        # 静止掩码: 忽略真值位移接近零的时间步
        # 当无人机几乎静止时，位移向量趋近于零，方向无意义
        # 阈值设为 eps * 10，低于此值视为静止
        # Mask out near-zero displacements (stationary points)
        stationary_mask = (norm_gt.squeeze(-1) > self.eps * 10)  # [B, H-1] — True=运动中, False=静止
        loss = loss * stationary_mask.float()

        # 施加用户提供的掩码
        # Apply user mask
        if mask is not None:
            # 差分掩码: 相邻两步均有效 → [B, H-1]
            diff_mask = mask[:, 1:] * mask[:, :-1]  # [B, H-1]
            loss = loss * diff_mask

            # 有效步数: 同时满足差分掩码和非静止掩码
            valid_count = (diff_mask * stationary_mask.float()).sum()
        else:
            # 无用户掩码时，有效步数仅由非静止掩码决定
            valid_count = stationary_mask.float().sum()

        # 规约: 仅对有效步求均值 (排除静止步和无效步)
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

    航向对齐损失 -- 用于偏航角 (yaw) 的对齐约束。

    L_heading = mean(1 - cos(yaw_pred - yaw_gt))

    使用余弦函数自然处理角度环绕问题 (angle wrapping),
    无需显式将角度差限制在 [-pi, pi]。

    Handles angle wrapping correctly.
    """

    def __init__(
        self,
        yaw_index: int = -1,
        reduction: str = "mean",
    ):
        """
        Initialize heading alignment loss.

        初始化航向对齐损失。

        Args:
            yaw_index: 偏航角在状态向量中的索引 (-1 表示最后一维)
            reduction: 规约方式 — 'mean', 'sum', 'none'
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

        计算航向对齐损失。

        Args:
            pred: 预测值 [B, H, D]
            target: 真值 [B, H, D]
            mask: 可选掩码 [B, H]

        Returns:
            航向对齐损失 (标量)
        """
        # 提取偏航角: [B, H, D] → [B, H]
        # Extract yaw
        pred_yaw = pred[..., self.yaw_index]  # [B, H] — 预测偏航角
        target_yaw = target[..., self.yaw_index]  # [B, H] — 真值偏航角

        # 计算角度差并用余弦函数转换为损失
        # cos(0) = 1 → loss = 0 (完全对齐)
        # cos(pi) = -1 → loss = 2 (完全反向)
        # 使用 cos 自动处理角度环绕，无需手动 wrap
        # Compute angle difference using cosine
        # This correctly handles wrapping
        diff = pred_yaw - target_yaw
        loss = 1.0 - torch.cos(diff)  # [B, H]

        # 施加掩码
        # Apply mask
        if mask is not None:
            loss = loss * mask

        # 规约
        # Reduce
        if self.reduction == "mean":
            if mask is not None:
                return loss.sum() / (mask.sum() + 1e-8)
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss

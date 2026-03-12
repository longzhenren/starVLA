# Copyright 2026 UAV-VLA Amur@BUAA-ColaLAB
# Endpoint Loss

"""
Endpoint Loss: Penalizes error at the final predicted position.

终点误差损失 -- 惩罚预测轨迹终点与真值终点之间的偏差。
对于需要精确到达目标位置的无人机轨迹预测任务尤为重要。

核心计算:
  1. 提取终点: pred[:, -1, :] → [B, D] (取预测时域的最后一步)
  2. 提取位置分量: [B, D] → [B, 3] (仅取位置 x, y, z)
  3. 计算 L2 距离: sqrt(sum((pred_pos - target_pos)²)) → [B]

Critical for trajectory prediction where reaching the correct endpoint is important.
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple


class EndpointLoss(nn.Module):
    """
    Endpoint Loss - penalizes error at the final horizon step.

    终点损失 -- 惩罚预测时域最后一步的误差。

    L_endpoint = || p_pred[H-1] - p_gt[H-1] ||_2

    Can be applied to:
    可应用于:
    - Position only (most common) / 仅位置分量 (最常用)
    - Full state (position + velocity + acceleration) / 完整状态向量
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

        初始化终点损失。

        Args:
            position_only: 若为 True，仅计算位置分量的终点误差
            position_indices: 位置分量在状态向量中的索引范围 (start, end)
                             例如 PVA 模式下位置为 (0, 3)
            use_l2: 若为 True 使用 L2 范数 (欧氏距离); 否则使用 L1 范数
            reduction: 规约方式 — 'mean', 'sum', 'none'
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

        计算终点损失。

        处理流程:
          1. 提取终点 (最后有效时间步)
          2. 可选: 仅提取位置分量
          3. 计算 L2 或 L1 距离
          4. 按 reduction 规约

        Args:
            pred: 预测值 [B, H, D] — B=批大小, H=预测时域, D=状态维度
            target: 真值 [B, H, D]
            mask: 可选掩码 [B, H] — 用于确定每个样本的最后有效步

        Returns:
            终点损失 (标量)
        """
        B, H, D = pred.shape

        # 获取终点 (最后有效时间步)
        # Get endpoint (last valid step)
        if mask is not None:
            # 有掩码时: 找到每个样本的最后有效索引
            # mask 形状: [B, H]
            valid_lens = mask.sum(dim=1).long()  # [B] — 每个样本的有效步数
            endpoint_indices = (valid_lens - 1).clamp(min=0)  # [B] — 最后有效步的索引

            # 用高级索引提取终点
            # Gather endpoints
            batch_indices = torch.arange(B, device=pred.device)
            pred_endpoint = pred[batch_indices, endpoint_indices]  # [B, D] — 预测终点
            target_endpoint = target[batch_indices, endpoint_indices]  # [B, D] — 真值终点
        else:
            # 无掩码时: 直接取最后一步
            # pred[:, -1, :] 从 [B, H, D] 中取 H 维的最后一个 → [B, D]
            # Use last step
            pred_endpoint = pred[:, -1, :]  # [B, D]
            target_endpoint = target[:, -1, :]  # [B, D]

        # 提取位置分量 (如果 position_only=True)
        # [B, D] → [B, 3]，其中 3 = end - start (x, y, z 三个坐标)
        # Extract position if needed
        if self.position_only:
            start, end = self.position_indices
            pred_endpoint = pred_endpoint[:, start:end]      # [B, 3] — 预测终点位置
            target_endpoint = target_endpoint[:, start:end]  # [B, 3] — 真值终点位置

        # 计算预测终点与真值终点的差值 → [B, 3] (或 [B, D])
        # Compute distance
        diff = pred_endpoint - target_endpoint

        if self.use_l2:
            # L2 范数 (欧氏距离): sqrt(Σ(diff²)) → [B]
            # 加 1e-8 防止 sqrt(0) 导致梯度为 NaN
            # Euclidean distance
            dist = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-8)  # [B]
        else:
            # L1 范数 (曼哈顿距离): Σ|diff| → [B]
            # L1 distance
            dist = torch.abs(diff).sum(dim=-1)  # [B]

        # 规约: 对 batch 维取均值/求和/不规约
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

    最终位移误差 (FDE) -- 轨迹预测中常用的评估指标。
    计算预测终点与真值终点之间的欧氏距离。
    与 EndpointLoss 类似，但接口更简洁，专用于评估而非训练。

    Computes Euclidean distance between predicted and ground truth endpoints.
    """

    def __init__(self, position_indices: Tuple[int, int] = (0, 3)):
        """
        Args:
            position_indices: 位置分量在状态向量中的索引 (start, end)
        """
        super().__init__()
        self.position_indices = position_indices

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute FDE.

        计算最终位移误差。

        Args:
            pred: 预测值 [B, H, D]
            target: 真值 [B, H, D]

        Returns:
            批次平均 FDE (标量)
        """
        start, end = self.position_indices

        # 提取终点位置: [B, H, D] 取最后一步并切片 → [B, 3]
        pred_end = pred[:, -1, start:end]  # [B, 3] — 预测终点位置
        target_end = target[:, -1, start:end]  # [B, 3] — 真值终点位置

        # 计算欧氏距离: sqrt(Σ((pred - target)²)) → [B]
        fde = torch.sqrt(((pred_end - target_end) ** 2).sum(dim=-1) + 1e-8)

        # 返回批次平均 FDE
        return fde.mean()

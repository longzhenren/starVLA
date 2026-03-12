# Copyright 2026 UAV-VLA Amur@BUAA-ColaLAB
# Base Regression Losses: L1, MSE, Huber (SmoothL1)

"""
Base regression losses for continuous control.

基础回归损失模块 -- 提供 L1、MSE、Huber (SmoothL1) 三种回归损失。
所有损失均支持:
  - 按物理分量加权: 对 position/velocity/acceleration 等分量独立计算并按权重组合
  - 时间步加权 (temporal_weights): 可对预测时域内的不同步赋予不同权重 (如越远越重要)
  - 掩码 (mask): 支持变长序列的有效步标记

张量形状约定:
  pred / target: [B, H, D] — B=批大小, H=预测时域, D=状态维度
  mask: [B, H] 或 [B, H, D]
  temporal_weights: [H] — 长度等于预测时域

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
    """
    Base class for regression losses with component weighting.

    基础回归损失的抽象基类，提供:
      - _apply_weights: 时间步加权 + 掩码 + 规约
      - _compute_component_loss: 按分量索引切片并加权求和
    """

    def __init__(
        self,
        component_weights: Optional[Dict[str, float]] = None,
        temporal_weights: Optional[torch.Tensor] = None,
        reduction: str = "mean",
    ):
        """
        Initialize base regression loss.

        初始化基础回归损失。

        Args:
            component_weights: 分量名称到权重的映射字典
                              例如 {"position": 1.0, "velocity": 0.5, "acceleration": 0.3}
                              位置权重最高，加速度权重最低
            temporal_weights: 形状 [H] 的张量，对预测时域的每一步赋予不同权重
                             例如 [0.5, 0.6, 0.7, ..., 1.0] 表示越靠后的步越重要
            reduction: 规约方式 — 'mean' (均值), 'sum' (求和), 'none' (不规约)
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
        """
        Apply temporal weights and mask to loss tensor.

        对损失张量施加时间步权重和掩码。

        处理流程:
          1. 若提供了 temporal_weights [H]:
             - 当 loss 为 [B, H, D] 时: 将 [H] 扩展为 [1, H, 1] 以广播乘法
             - 当 loss 为 [B, H] 时: 将 [H] 扩展为 [1, H] 以广播乘法
          2. 若提供了 mask: 逐元素相乘以屏蔽无效步
          3. 根据 reduction 进行规约
        """
        # loss 形状: [B, H, D] 或 [B, H]

        # 施加时间步权重: temporal_weights [H] → 广播到 loss 的形状
        # Apply temporal weights
        if self.temporal_weights is not None:
            weights = self.temporal_weights.to(loss.device)
            if loss.dim() == 3:
                # loss [B, H, D]: weights [H] → [1, H, 1]，沿 B 和 D 维广播
                weights = weights.unsqueeze(0).unsqueeze(-1)  # [1, H, 1]
            else:
                # loss [B, H]: weights [H] → [1, H]，沿 B 维广播
                weights = weights.unsqueeze(0)  # [1, H]
            loss = loss * weights

        # 施加掩码: 将无效时间步的损失置零
        # Apply mask
        if mask is not None:
            mask = mask.to(loss.dtype)
            if loss.dim() == 3 and mask.dim() == 2:
                mask = mask.unsqueeze(-1)  # [B, H] -> [B, H, 1]
            loss = loss * mask

        # 规约: mean / sum / none
        # Reduce
        if self.reduction == "mean":
            if mask is not None:
                # 有掩码时按“有效元素数”归一化，确保不同维度设置下量纲一致
                if mask.shape != loss.shape:
                    valid_count = mask.expand_as(loss).sum()
                else:
                    valid_count = mask.sum()
                return loss.sum() / (valid_count + 1e-8)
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
        mask: Optional[torch.Tensor],
        loss_fn: callable,
    ) -> torch.Tensor:
        """
        Compute weighted loss per component.

        按物理分量逐一计算损失并加权求和。

        遍历 component_indices 字典，例如:
          {"position": (0, 3), "velocity": (3, 6), "acceleration": (6, 9)}

        对每个分量:
          1. 切片: pred_comp = pred[..., start:end] → [B, H, 3]
          2. 计算损失: loss_fn(pred_comp, target_comp) → 标量
          3. 加权: weight * comp_loss (weight 来自 component_weights)
          4. 累加: total_loss += weight * comp_loss
        最后除以权重之和进行归一化。
        """
        total_loss = 0.0
        total_weight = 0.0

        for name, (start, end) in component_indices.items():
            # 获取该分量的权重，默认为 1.0
            weight = self.component_weights.get(name, 1.0)
            if weight <= 0:
                continue

            # 从状态向量 D 维中切片提取该分量
            # pred/target [B, H, D] → pred_comp/target_comp [B, H, end-start]
            pred_comp = pred[..., start:end]
            target_comp = target[..., start:end]
            comp_loss = loss_fn(pred_comp, target_comp)
            if torch.is_tensor(comp_loss) and comp_loss.dim() > 0:
                comp_loss = self._apply_weights(comp_loss, mask)

            # 加权累加
            total_loss = total_loss + weight * comp_loss
            total_weight += weight

        # 按权重之和归一化，使总损失与权重大小无关
        if total_weight > 0:
            return total_loss / total_weight
        return total_loss


class L1Loss(BaseRegressionLoss):
    """
    L1 (Mean Absolute Error) Loss.

    L1 (平均绝对误差) 损失: L = mean(|pred - target|)
    对离群值敏感度介于 MSE 和 Huber 之间。
    """

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        component_indices: Optional[Dict[str, Tuple[int, int]]] = None,
    ) -> torch.Tensor:
        """
        Compute L1 loss.

        计算 L1 损失。

        Args:
            pred: 预测值 [B, H, D]
            target: 真值 [B, H, D]
            mask: 可选掩码 [B, H] 或 [B, H, D]
            component_indices: 可选的分量索引字典，如 {"position": (0,3), "velocity": (3,6)}
                              提供时按分量加权计算

        Returns:
            标量损失张量
        """
        if component_indices and self.component_weights:
            # 按分量分别计算 L1 损失并加权
            loss = self._compute_component_loss(
                pred, target, component_indices, mask,
                lambda p, t: torch.abs(p - t)
            )
        else:
            # 整体计算: |pred - target| → [B, H, D]
            loss = torch.abs(pred - target)
            loss = self._apply_weights(loss, mask)

        return loss


class MSELoss(BaseRegressionLoss):
    """
    Mean Squared Error Loss.

    MSE (均方误差) 损失: L = mean((pred - target)²)
    对大误差惩罚更重，适合误差分布接近高斯的情况。
    """

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        component_indices: Optional[Dict[str, Tuple[int, int]]] = None,
    ) -> torch.Tensor:
        """
        Compute MSE loss.

        计算 MSE 损失: (pred - target)² → [B, H, D]
        """
        if component_indices and self.component_weights:
            # 按分量分别计算 MSE 损失并加权
            loss = self._compute_component_loss(
                pred, target, component_indices, mask,
                lambda p, t: ((p - t) ** 2)
            )
        else:
            # 整体计算: (pred - target)² → [B, H, D]
            loss = (pred - target) ** 2
            loss = self._apply_weights(loss, mask)

        return loss


class HuberLoss(BaseRegressionLoss):
    """
    Huber (Smooth L1) Loss - robust to outliers.

    Huber (SmoothL1) 损失 -- 对离群值鲁棒。
    原理: 当 |error| < delta 时使用 L2 (0.5 * error² / delta),
          当 |error| >= delta 时使用 L1 (|error| - 0.5 * delta)。
    这样既保留了 L2 在小误差处的平滑梯度，又避免了 L2 在大误差处的梯度爆炸。
    delta 参数控制 L2 与 L1 之间的切换阈值。
    """

    def __init__(
        self,
        delta: float = 1.0,
        component_weights: Optional[Dict[str, float]] = None,
        temporal_weights: Optional[torch.Tensor] = None,
        reduction: str = "mean",
    ):
        """
        Initialize Huber loss.

        初始化 Huber 损失。

        Args:
            delta: L1/L2 切换阈值 -- |error| < delta 用 L2, 否则用 L1
            component_weights: 各物理分量权重 (如 position/velocity/acceleration)
            temporal_weights: 各时间步权重 [H]
            reduction: 规约模式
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
        """
        Compute Huber loss.

        计算 Huber 损失。
        使用 PyTorch 的 F.smooth_l1_loss，其中 beta 参数对应 delta:
          |error| < beta: loss = 0.5 * error² / beta
          |error| >= beta: loss = |error| - 0.5 * beta
        """
        if component_indices and self.component_weights:
            # 按分量分别计算 Huber 损失并加权
            loss = self._compute_component_loss(
                pred, target, component_indices, mask,
                lambda p, t: F.smooth_l1_loss(p, t, beta=self.delta, reduction="none")
            )
        else:
            # 整体计算 Huber 损失: 输出 [B, H, D] (reduction="none")
            loss = F.smooth_l1_loss(pred, target, beta=self.delta, reduction="none")
            loss = self._apply_weights(loss, mask)

        return loss

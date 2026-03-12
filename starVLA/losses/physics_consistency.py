# Copyright 2026 UAV-VLA Amur@BUAA-ColaLAB
# Physics Consistency Loss

"""
Physics Consistency Loss for trajectory prediction.

物理一致性损失 -- 强制预测轨迹满足运动学约束。
确保位置、速度、加速度之间的物理关系一致。

内部物理模型模式 (由 LossManager 根据 component_indices 自动设置):
  PVA 模式 (含加速度): 适用于 PWVA 数据模式
    位置约束残差: r_p = p_{t+1} - (p_t + v_t·dt + 0.5·a_t·dt²)
    速度约束残差: r_v = v_{t+1} - (v_t + a_t·dt)
  PV 模式 (无加速度): 理论上适用于有速度但无加速度的数据
    位置约束残差: r_p = p_{t+1} - (p_t + v_t·dt)

注意: 这里的 PV/PVA 指物理模型（是否含加速度项），不是数据输出模式。
数据模式 PW (6D) 不含速度，因此不会启用物理一致性损失。
数据模式 PWVA (12D) 含速度+加速度，使用 PVA 物理模型。

Enforces physical constraints between position, velocity, and acceleration.
Internal physics model modes (set by LossManager based on component_indices):
- PVA (has acceleration): r_p = p_{t+1} - (p_t + v_t*dt + 0.5*a_t*dt^2), r_v = v_{t+1} - (v_t + a_t*dt)
- PV (no acceleration): r_p = p_{t+1} - (p_t + v_t*dt)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Literal


class PhysicsConsistencyLoss(nn.Module):
    """
    Physics consistency loss ensuring kinematic constraints.

    物理一致性损失 -- 确保预测满足运动学约束。
    惩罚违反基本物理规律的预测:
      - 位置应与速度积分一致: p_{t+1} ≈ p_t + v_t·dt (+ 0.5·a_t·dt²)
      - 速度应与加速度积分一致: v_{t+1} ≈ v_t + a_t·dt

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
        component_indices: Optional[dict] = None,
    ):
        """
        Initialize physics consistency loss.

        Args:
            mode: 物理约束模式 — 'PV' 或 'PVA'
            dt: 预测步之间的时间间隔
            position_weight: 位置一致性权重
            velocity_weight: 速度一致性权重 (仅 PVA)
            use_huber: 使用 Huber 还是 L2
            huber_delta: Huber delta
            reduction: 'mean', 'sum', 'none'
            component_indices: 自定义分量索引 (用于 PWVA 等模式)
                例如: {"position": (0,3), "attitude": (3,6), "velocity": (6,9), "acceleration": (9,12)}
                如果为 None，使用 mode 的默认连续索引
        """
        super().__init__()
        self.mode = mode
        self.dt = dt
        self.position_weight = position_weight
        self.velocity_weight = velocity_weight
        self.use_huber = use_huber
        self.huber_delta = huber_delta
        self.reduction = reduction

        if component_indices is not None:
            self.p_idx = component_indices.get("position", (0, 3))
            self.v_idx = component_indices.get("velocity", (3, 6))
            self.a_idx = component_indices.get("acceleration", None)
        elif mode == "PVA":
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
        """
        Extract P, V, A components from state tensor.

        从状态张量中提取位置、速度、加速度分量。
        x: [B, H, D] → p: [B, H, 3], v: [B, H, 3], a: [B, H, 3] 或 None
        """
        p = x[..., self.p_idx[0]:self.p_idx[1]]   # [B, H, 3] — 位置
        v = x[..., self.v_idx[0]:self.v_idx[1]]   # [B, H, 3] — 速度
        a = x[..., self.a_idx[0]:self.a_idx[1]] if self.a_idx else None  # [B, H, 3] 或 None — 加速度
        return p, v, a

    def _compute_residual_loss(self, residual: torch.Tensor) -> torch.Tensor:
        """
        Compute loss on residual.

        对物理残差计算损失。
        residual: [B, H-1, 3] — 运动学方程的残差 (理想情况下应全为 0)
        """
        if self.use_huber:
            # Huber 损失: 将残差与零向量比较，使用 SmoothL1
            return F.smooth_l1_loss(
                residual,
                torch.zeros_like(residual),
                beta=self.huber_delta,
                reduction="none"
            )
        else:
            # L2 损失: 残差的平方
            return residual ** 2

    def forward(
        self,
        pred: torch.Tensor,
        target: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute physics consistency loss.

        计算物理一致性损失。
        对预测自身进行自洽性检验 (不需要真值)。

        Args:
            pred: 预测值 [B, H, D] — D 取决于模式: PV→6, PVA→9
            target: 真值 [B, H, D] (可选, 本损失使用 pred 进行自洽性检查)
            mask: 可选掩码 [B, H]

        Returns:
            物理一致性损失 (标量)
        """
        # 使用预测值进行自洽性检查 (不使用 target)
        # Use predictions for self-consistency if target not provided
        x = pred

        B, H, D = x.shape

        # 提取各物理分量: p [B, H, 3], v [B, H, 3], a [B, H, 3] 或 None
        # Extract components
        p, v, a = self._extract_components(x)

        total_loss = 0.0
        weight_sum = 0.0

        # ===== 位置一致性约束 =====
        # PVA: p_{t+1} = p_t + v_t * dt + 0.5 * a_t * dt²  (匀变速运动方程)
        # PV:  p_{t+1} = p_t + v_t * dt                     (匀速运动方程)
        # Position consistency: p_{t+1} = p_t + v_t * dt (+ 0.5 * a_t * dt^2 for PVA)
        p_curr = p[:, :-1, :]  # [B, H-1, 3] — 当前步位置 (第 0 到 H-2 步)
        p_next = p[:, 1:, :]   # [B, H-1, 3] — 下一步位置 (第 1 到 H-1 步)
        v_curr = v[:, :-1, :]  # [B, H-1, 3] — 当前步速度

        if self.mode == "PVA" and a is not None:
            a_curr = a[:, :-1, :]  # [B, H-1, 3] — 当前步加速度
            # 由运动学方程预测的下一步位置: p_t + v_t·dt + 0.5·a_t·dt²
            p_pred = p_curr + v_curr * self.dt + 0.5 * a_curr * self.dt ** 2
        else:
            # PV 模式: p_t + v_t·dt
            p_pred = p_curr + v_curr * self.dt

        # 位置残差: 实际下一步位置 - 物理预测位置 → [B, H-1, 3]
        # 理想情况下 r_p ≈ 0
        r_p = p_next - p_pred  # Position residual
        # 计算残差损失 → [B, H-1, 3]
        loss_p = self._compute_residual_loss(r_p)

        if mask is not None:
            # 差分掩码: 相邻两步均有效 → [B, H-1] → [B, H-1, 1] 用于广播
            diff_mask = (mask[:, 1:] * mask[:, :-1]).unsqueeze(-1)  # [B, H-1, 1]
            loss_p = loss_p * diff_mask

        # 对最后一维 (3维坐标) 求和 → [B, H-1]，再按位置权重缩放
        # Later reductions normalize by both coordinate dimension and sum of enabled term weights.
        coord_dim = loss_p.shape[-1]
        total_loss = total_loss + self.position_weight * loss_p.sum(dim=-1)  # [B, H-1]
        if self.position_weight > 0:
            weight_sum += self.position_weight

        # ===== 速度一致性约束 (仅 PVA 模式) =====
        # v_{t+1} = v_t + a_t * dt  (速度的一阶积分)
        # Velocity consistency (only for PVA): v_{t+1} = v_t + a_t * dt
        if self.mode == "PVA" and a is not None:
            v_next = v[:, 1:, :]      # [B, H-1, 3] — 下一步速度
            a_curr = a[:, :-1, :]      # [B, H-1, 3] — 当前步加速度
            # 由运动学方程预测的下一步速度: v_t + a_t·dt
            v_pred = v[:, :-1, :] + a_curr * self.dt  # [B, H-1, 3]

            # 速度残差: 实际下一步速度 - 物理预测速度 → [B, H-1, 3]
            r_v = v_next - v_pred  # Velocity residual
            loss_v = self._compute_residual_loss(r_v)  # [B, H-1, 3]

            if mask is not None:
                loss_v = loss_v * diff_mask

            # 对最后一维求和 → [B, H-1]，按速度权重缩放
            total_loss = total_loss + self.velocity_weight * loss_v.sum(dim=-1)
            if self.velocity_weight > 0:
                weight_sum += self.velocity_weight

        # 规约: 对 [B, H-1] 进行均值/求和
        # Reduce
        norm_weight = max(weight_sum, 1e-8)
        if self.reduction == "mean":
            if mask is not None:
                diff_mask_sum = (mask[:, 1:] * mask[:, :-1]).sum()
                return total_loss.sum() / (diff_mask_sum * coord_dim * norm_weight + 1e-8)
            return total_loss.mean() / (coord_dim * norm_weight)
        elif self.reduction == "sum":
            return total_loss.sum() / norm_weight
        else:
            return total_loss / (coord_dim * norm_weight)

    def compute_metrics(self, pred: torch.Tensor) -> dict:
        """
        Compute physics consistency metrics (not for training).

        计算物理一致性指标 (用于评估，不用于训练)。
        返回位置残差和速度残差的统计信息。

        Args:
            pred: 预测值 [B, H, D]

        Returns:
            包含残差统计信息的字典 (均值和最大值)
        """
        # 提取各分量: p [B, H, 3], v [B, H, 3], a [B, H, 3] 或 None
        p, v, a = self._extract_components(pred)

        metrics = {}

        # 位置残差统计
        # Position residual
        p_curr, p_next = p[:, :-1, :], p[:, 1:, :]   # 各 [B, H-1, 3]
        v_curr = v[:, :-1, :]                          # [B, H-1, 3]

        if self.mode == "PVA" and a is not None:
            a_curr = a[:, :-1, :]
            p_pred = p_curr + v_curr * self.dt + 0.5 * a_curr * self.dt ** 2
        else:
            p_pred = p_curr + v_curr * self.dt

        r_p = (p_next - p_pred).abs()  # [B, H-1, 3] — 位置残差绝对值
        metrics["position_residual_mean"] = r_p.mean().item()
        metrics["position_residual_max"] = r_p.max().item()

        # 速度残差统计 (仅 PVA 模式)
        # Velocity residual (PVA only)
        if self.mode == "PVA" and a is not None:
            v_next = v[:, 1:, :]
            v_pred = v[:, :-1, :] + a[:, :-1, :] * self.dt
            r_v = (v_next - v_pred).abs()  # [B, H-1, 3] — 速度残差绝对值
            metrics["velocity_residual_mean"] = r_v.mean().item()
            metrics["velocity_residual_max"] = r_v.max().item()

        return metrics

# Copyright 2026 UAV-VLA Amur@BUAA-ColaLAB
# LossManager: Modular loss orchestration for continuous control

"""
LossManager: Orchestrates multiple loss functions with configurable weights.

损失管理器 -- 编排多个损失函数的加权组合。
本模块是 UAV 轨迹预测训练的损失核心，负责：
  1. 根据输出模式 (PW/PWVA) 确定各物理分量在状态向量中的索引;
  2. 按照 Hydra 配置动态启用/禁用各损失项;
  3. 计算 total_loss = Σ(λᵢ * Lᵢ)，其中 λᵢ 为各损失权重。

所有损失均作用于形状为 [B, H, D] 的张量:
  B = batch size (批大小)
  H = prediction horizon (预测时域，默认 10)
  D = state dimension (状态维度，取决于输出模式: PW→6, PWVA→12)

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
    """
    Configuration for LossManager.

    损失管理器配置类 -- 包含所有损失函数的启用开关、权重系数及超参数。
    """
    # 输出模式，决定状态向量的分量索引划分
    # Output mode determines component indices
    # "PW"→位置+姿态(6维), "PWVA"→位置+姿态+速度+加速度(12维)
    output_mode: Literal["PW", "PWVA"] = "PWVA"

    # 时间步长 (dt)，对应采样频率 5Hz → dt=0.2s
    dt: float = 0.2  # Time step (5Hz)

    # --- Dual Action Head Configuration (for PWVA mode) ---
    use_dual_head: bool = False  # Enable dual action head for PWVA tasks
    dual_head_pw_weight: float = 4.0  # Loss weight for PW head (position + orientation)
    dual_head_va_weight: float = 1.0  # Loss weight for VA head (velocity + acceleration)

    # --- 各损失项启用开关 ---
    enable_base: bool = True          # 基础回归损失 (Huber/L1/MSE)
    enable_rmse: bool = False         # RMSE 均方根误差损失
    enable_endpoint: bool = True      # 终点误差损失 (关注轨迹末端精度)
    enable_smoothness: bool = True    # 平滑性损失 (惩罚相邻步之间的突变)
    enable_jerk: bool = False         # 急动度损失 (惩罚加速度的突变，即二阶差分)
    enable_physics: bool = True       # 物理一致性损失 (运动学约束)
    enable_directional: bool = True   # 方向意图损失 (余弦相似度约束运动方向)

    # --- 各损失项权重系数 (λ 值) ---
    # total_loss = λ_base * L_base + λ_rmse * L_rmse + ... + λ_dir * L_dir
    lambda_base: float = 1.0         # 基础回归损失权重
    lambda_rmse: float = 0.1         # RMSE 损失权重
    lambda_endpoint: float = 0.5     # 终点误差损失权重
    lambda_smoothness: float = 0.1   # 平滑性损失权重
    lambda_jerk: float = 0.05        # 急动度损失权重
    lambda_physics: float = 0.3      # 物理一致性损失权重
    lambda_directional: float = 0.2  # 方向意图损失权重
    normalize_total_by_lambda_sum: bool = True  # 对 Σ(λᵢLᵢ) 按 Σλᵢ 归一化
    normalize_dual_head_by_weight_sum: bool = True  # dual-head 按 (w_pw+w_va) 归一化

    # 基础损失类型选择: "huber" (对离群值鲁棒), "l1", "mse"
    # Base loss type
    base_loss_type: Literal["huber", "l1", "mse"] = "huber"
    # Huber 损失的阈值参数 delta
    huber_delta: float = 1.0

    # --- 各物理分量在基础损失中的权重 ---
    # PWVA 12D: [Δx,Δy,Δz | Δroll,Δyaw,Δpitch | vx,vy,vz | ax,ay,az]
    # Component weights for base loss
    w_pos: float = 1.0   # 位置 delta 权重 (indices 0:3)
    w_att: float = 0.5   # 姿态 delta 权重 (indices 3:6)
    w_vel: float = 0.5   # 速度权重 (indices 6:9)
    w_acc: float = 0.3   # 加速度权重 (indices 9:12)

    # --- 物理一致性损失中的子项权重 ---
    # Physics consistency
    physics_position_weight: float = 1.0   # 位置一致性权重 (p_{t+1} ≈ p_t + v_t·dt + ...)
    physics_velocity_weight: float = 1.0   # 速度一致性权重 (v_{t+1} ≈ v_t + a_t·dt)


class LossManager(nn.Module):
    """
    Modular loss manager for UAV trajectory prediction.

    无人机轨迹预测的模块化损失管理器。
    将多个损失函数按可配置权重组合，所有损失均在
    pred [B, H, D] 与 target [B, H, D] 上计算。

    Combines multiple loss functions with configurable weights.
    All losses are computed on predictions [B, H, D] and targets [B, H, D].
    """

    def __init__(self, config: LossConfig):
        """
        Initialize LossManager.

        初始化损失管理器:
          1. 根据 output_mode 构建 component_indices，将状态向量 D 维按物理含义切分
             例如 PWVA → {"position": (0,3), "attitude": (3,6), "velocity": (6,9), "acceleration": (9,12)}
             PW   → {"position": (0,3), "attitude": (3,6)}
          2. 构建各分量权重字典 component_weights
          3. 初始化所有启用的损失函数实例

        Args:
            config: LossConfig with enable flags and weights
        """
        super().__init__()
        self.config = config

        # 根据输出模式确定各分量的索引范围
        # 例如 "PWVA" → {"position": (0,3), "attitude": (3,6), "velocity": (6,9), "acceleration": (9,12)}
        # 例如 "PW"   → {"position": (0,3), "attitude": (3,6)}
        # Determine component indices based on output mode
        self.component_indices = self._get_component_indices(config.output_mode)

        # 构建各分量权重字典，用于基础损失中的分量加权
        # Build component weights dict
        self.component_weights = self._build_component_weights()

        # 根据配置中的 enable 开关，实例化各损失函数
        # Initialize loss functions
        self._init_losses()

    def _get_component_indices(self, mode: str) -> Dict[str, tuple]:
        """
        Get component indices based on output mode.

        根据输出模式确定状态向量各分量的索引范围。
        采用偏移量递增方式: 每个分量占 3 维。

        支持的模式及对应的布局:
          "PWVA" → P(0:3) + W(3:6) + V(6:9) + A(9:12)  总共 12D
            P = position delta (Δx, Δy, Δz)
            W = attitude delta (Δroll, Δyaw, Δpitch)
            V = velocity       (vx, vy, vz)
            A = acceleration   (ax, ay, az)

          "PW"   → P(0:3) + W(3:6)            总共 6D
        """
        indices = {}
        offset = 0

        if "P" in mode:
            indices["position"] = (offset, offset + 3)
            offset += 3
        if "W" in mode:
            indices["attitude"] = (offset, offset + 3)
            offset += 3
        if "V" in mode:
            indices["velocity"] = (offset, offset + 3)
            offset += 3
        if "A" in mode:
            indices["acceleration"] = (offset, offset + 3)
            offset += 3

        return indices

    def _build_component_weights(self) -> Dict[str, float]:
        """
        Build component weights dict from config.

        从配置中构建分量权重字典。
        只为存在的分量分配权重 (由 component_indices 决定)。

        PWVA 12D 权重映射:
          position(0:3)     → w_pos  (默认 1.0)
          attitude(3:6)     → w_att  (默认 0.5)
          velocity(6:9)     → w_vel  (默认 0.5)
          acceleration(9:12)→ w_acc  (默认 0.3)
        """
        weights = {}
        if "position" in self.component_indices:
            weights["position"] = self.config.w_pos
        if "attitude" in self.component_indices:
            weights["attitude"] = self.config.w_att
        if "velocity" in self.component_indices:
            weights["velocity"] = self.config.w_vel
        if "acceleration" in self.component_indices:
            weights["acceleration"] = self.config.w_acc
        return weights

    def _init_losses(self):
        """
        Initialize all loss functions.

        根据 LossConfig 中的 enable 开关逐一初始化损失函数。
        未启用的损失设为 None，在 forward 中会被跳过。
        """
        cfg = self.config

        # --- 基础回归损失 ---
        # 根据 base_loss_type 选择 Huber / L1 / MSE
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

        # --- RMSE 损失 ---
        # RMSE loss
        self.rmse_loss = RMSELoss() if cfg.enable_rmse else None

        # --- 终点误差损失 ---
        # 仅在包含位置分量时才启用 (需要 position 索引来提取终点位置)
        # Endpoint loss
        if cfg.enable_endpoint and "position" in self.component_indices:
            self.endpoint_loss = EndpointLoss(
                position_only=True,
                position_indices=self.component_indices["position"],
            )
        else:
            self.endpoint_loss = None

        # --- 平滑性损失 ---
        # 优先对速度分量施加平滑约束；若无速度则对位置施加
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

        # --- 急动度损失 ---
        # 仅在包含加速度分量时启用 (对加速度序列施加二阶平滑约束)
        # Jerk loss (on acceleration if available)
        if cfg.enable_jerk and "acceleration" in self.component_indices:
            self.jerk_loss = JerkLoss(
                target_indices=self.component_indices["acceleration"]
            )
        else:
            self.jerk_loss = None

        # --- 物理一致性损失 ---
        # 在包含位置和速度分量时启用 (需要位置和速度来构建运动学约束)
        # PWVA 模式: 位置(0:3), 速度(6:9), 加速度(9:12) — 映射为 PVA 语义
        # Physics consistency loss
        has_pos_and_vel = ("position" in self.component_indices and
                          "velocity" in self.component_indices)
        if cfg.enable_physics and has_pos_and_vel:
            has_acc = "acceleration" in self.component_indices
            physics_mode = "PVA" if has_acc else "PV"
            self.physics_loss = PhysicsConsistencyLoss(
                mode=physics_mode,
                dt=cfg.dt,
                position_weight=cfg.physics_position_weight,
                velocity_weight=cfg.physics_velocity_weight,
                component_indices=self.component_indices,
            )
        else:
            self.physics_loss = None

        # --- 方向意图损失 ---
        # 仅在包含位置分量时启用 (需要位置来计算位移向量和方向)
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

        前向传播: 计算所有已启用损失并加权求和。

        核心公式: total_loss = Σ(λᵢ * Lᵢ)
          = λ_base * L_base + λ_endpoint * L_endpoint + λ_smooth * L_smooth
          + λ_physics * L_physics + λ_dir * L_directional + ...

        For dual action head mode (PWVA):
          total_loss = pw_weight * loss_pw + va_weight * loss_va

        Args:
            pred: 预测值 [B, H, D] 或字典 {"pw": [B, H, 6], "va": [B, H, 6]}
            target: 真值 [B, H, D] 或字典 {"pw": [B, H, 6], "va": [B, H, 6]}
            mask: 可选掩码 [B, H] — 标记有效时间步 (用于变长序列)

        Returns:
            字典，包含:
            - 'total_loss': 所有损失的加权总和，用于反向传播
            - 各单项损失值 (如 'loss_base', 'loss_endpoint' 等)，用于日志记录
        """
        cfg = self.config

        # Check if using dual action head mode
        if cfg.use_dual_head and isinstance(pred, dict) and isinstance(target, dict):
            # Dual action head mode: compute losses separately for PW and VA
            return self._forward_dual_head(pred, target, mask)

        # Standard single head mode
        losses = {}
        total_loss = 0.0
        lambda_sum = 0.0

        # --- 基础回归损失 ---
        # 输入 pred [B, H, D], target [B, H, D]
        # 按 component_indices 分量加权计算 Huber/L1/MSE 损失
        # Base regression loss
        if self.base_loss is not None:
            loss = self.base_loss(pred, target, mask, self.component_indices)
            losses["loss_base"] = loss
            total_loss = total_loss + cfg.lambda_base * loss  # λ_base * L_base
            lambda_sum += cfg.lambda_base

        # --- RMSE 损失 ---
        # 输入 pred [B, H, D], target [B, H, D] → sqrt(mean((pred-target)²))
        # RMSE loss
        if self.rmse_loss is not None:
            loss = self.rmse_loss(pred, target, mask)
            losses["loss_rmse"] = loss
            total_loss = total_loss + cfg.lambda_rmse * loss  # λ_rmse * L_rmse
            lambda_sum += cfg.lambda_rmse

        # --- 终点误差损失 ---
        # 从 pred/target 中取最后一步 [:, -1, :] → [B, D]，再提取位置 [B, 3]
        # 计算终点 L2 距离
        # Endpoint loss
        if self.endpoint_loss is not None:
            loss = self.endpoint_loss(pred, target, mask)
            losses["loss_endpoint"] = loss
            total_loss = total_loss + cfg.lambda_endpoint * loss  # λ_endpoint * L_endpoint
            lambda_sum += cfg.lambda_endpoint

        # --- 平滑性损失 ---
        # 仅使用 pred [B, H, D]，计算相邻步差分 [B, H-1, D_sub] 的范数
        # Smoothness loss
        if self.smoothness_loss is not None:
            loss = self.smoothness_loss(pred, mask)
            losses["loss_smoothness"] = loss
            total_loss = total_loss + cfg.lambda_smoothness * loss  # λ_smooth * L_smooth
            lambda_sum += cfg.lambda_smoothness

        # --- 急动度损失 ---
        # 仅使用 pred [B, H, D]，计算二阶差分 [B, H-2, D_sub] 的范数
        # Jerk loss
        if self.jerk_loss is not None:
            loss = self.jerk_loss(pred, mask)
            losses["loss_jerk"] = loss
            total_loss = total_loss + cfg.lambda_jerk * loss  # λ_jerk * L_jerk
            lambda_sum += cfg.lambda_jerk

        # --- 物理一致性损失 ---
        # 验证预测是否满足运动学方程:
        #   PVA: p_{t+1} ≈ p_t + v_t·dt + 0.5·a_t·dt², v_{t+1} ≈ v_t + a_t·dt
        #   PV:  p_{t+1} ≈ p_t + v_t·dt
        # Physics consistency loss
        if self.physics_loss is not None:
            loss = self.physics_loss(pred, target, mask)
            losses["loss_physics"] = loss
            total_loss = total_loss + cfg.lambda_physics * loss  # λ_physics * L_physics
            lambda_sum += cfg.lambda_physics

        # --- 方向意图损失 ---
        # 比较预测位移方向与真值位移方向的余弦相似度
        # L_dir = mean(1 - cos(d_pred, d_gt))
        # Directional intent loss
        if self.directional_loss is not None:
            loss = self.directional_loss(pred, target, mask)
            losses["loss_directional"] = loss
            total_loss = total_loss + cfg.lambda_directional * loss  # λ_dir * L_dir
            lambda_sum += cfg.lambda_directional

        if cfg.normalize_total_by_lambda_sum and lambda_sum > 0:
            total_loss = total_loss / lambda_sum
        losses["diag_lambda_sum"] = float(lambda_sum)

        # 总损失 = Σ(λᵢ * Lᵢ)，用于反向传播
        losses["total_loss"] = total_loss

        return losses

    def _forward_dual_head(
        self,
        pred: Dict[str, torch.Tensor],
        target: Dict[str, torch.Tensor],
        mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute losses for dual action head mode (PWVA).

        双动作头模式的损失计算：分别计算PW和VA的loss，然后按权重组合。

        Args:
            pred: 字典 {"pw": [B, H, 6], "va": [B, H, 6]}
            target: 字典 {"pw": [B, H, 6], "va": [B, H, 6]}
            mask: 可选掩码 [B, H]

        Returns:
            字典，包含:
            - 'total_loss': 加权总损失 = pw_weight * loss_pw + va_weight * loss_va
            - 'loss_pw': PW头的总损失
            - 'loss_va': VA头的总损失
            - 各单项损失（带pw_/va_前缀）
        """
        cfg = self.config

        # Extract PW and VA predictions and targets
        pw_pred = pred['pw']  # [B, H, 6] - Position + Orientation
        va_pred = pred['va']  # [B, H, 6] - Velocity + Acceleration
        pw_target = target['pw']  # [B, H, 6]
        va_target = target['va']  # [B, H, 6]

        # Compute losses for PW head (position + orientation)
        pw_component_indices = {
            'position': (0, 3),  # First 3 dims: position
            'attitude': (3, 6),  # Last 3 dims: attitude
        }
        pw_losses = self._compute_component_losses(
            pw_pred, pw_target, mask, pw_component_indices, prefix='pw'
        )

        # Compute losses for VA head (velocity + acceleration)
        va_component_indices = {
            'velocity': (0, 3),  # First 3 dims: velocity
            'acceleration': (3, 6),  # Last 3 dims: acceleration
        }
        va_losses = self._compute_component_losses(
            va_pred, va_target, mask, va_component_indices, prefix='va'
        )

        # Combine losses with configurable PW:VA ratio; optionally normalize by weight sum.
        dual_weight_sum = cfg.dual_head_pw_weight + cfg.dual_head_va_weight
        total_loss = (cfg.dual_head_pw_weight * pw_losses['total_loss'] +
                      cfg.dual_head_va_weight * va_losses['total_loss'])
        if cfg.normalize_dual_head_by_weight_sum and dual_weight_sum > 0:
            total_loss = total_loss / dual_weight_sum

        # Prepare output dictionary
        losses = {
            'total_loss': total_loss,
            'loss_pw': pw_losses['total_loss'],
            'loss_va': va_losses['total_loss'],
            'diag_dual_weight_sum': float(dual_weight_sum),
        }

        # Add individual loss components
        for key, value in pw_losses.items():
            if key != 'total_loss':
                losses[key] = value
        for key, value in va_losses.items():
            if key != 'total_loss':
                losses[key] = value

        return losses

    def _compute_component_losses(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor],
        component_indices: Dict[str, tuple],
        prefix: str = '',
    ) -> Dict[str, torch.Tensor]:
        """
        Compute all enabled losses for a single component (PW or VA).

        为单个组件（PW或VA）计算所有启用的损失。

        Args:
            pred: [B, H, D] - Predictions
            target: [B, H, D] - Ground truth
            mask: Optional mask [B, H]
            component_indices: Component index mapping
            prefix: Prefix for loss names (e.g., 'pw' or 'va')

        Returns:
            Dictionary of losses with prefix
        """
        cfg = self.config
        losses = {}
        total_loss = 0.0
        lambda_sum = 0.0

        # Base regression loss
        if self.base_loss is not None:
            loss = self.base_loss(pred, target, mask, component_indices)
            losses[f'{prefix}_loss_base'] = loss
            total_loss = total_loss + cfg.lambda_base * loss
            lambda_sum += cfg.lambda_base

        # RMSE loss
        if self.rmse_loss is not None:
            loss = self.rmse_loss(pred, target, mask)
            losses[f'{prefix}_loss_rmse'] = loss
            total_loss = total_loss + cfg.lambda_rmse * loss
            lambda_sum += cfg.lambda_rmse

        # Endpoint loss (only for PW head with position)
        if self.endpoint_loss is not None and 'position' in component_indices:
            loss = self.endpoint_loss(pred, target, mask)
            losses[f'{prefix}_loss_endpoint'] = loss
            total_loss = total_loss + cfg.lambda_endpoint * loss
            lambda_sum += cfg.lambda_endpoint

        # Smoothness loss
        if self.smoothness_loss is not None:
            # Use velocity for VA head, position for PW head
            if 'velocity' in component_indices:
                target_idx = component_indices['velocity']
            elif 'position' in component_indices:
                target_idx = component_indices['position']
            else:
                target_idx = None

            if target_idx is not None:
                # Create temporary smoothness loss with correct indices
                from .smoothness import SmoothnessLoss
                temp_smoothness = SmoothnessLoss(target_indices=target_idx)
                loss = temp_smoothness(pred, mask)
                losses[f'{prefix}_loss_smoothness'] = loss
                total_loss = total_loss + cfg.lambda_smoothness * loss
                lambda_sum += cfg.lambda_smoothness

        # Directional intent loss (only for PW head with position)
        if self.directional_loss is not None and 'position' in component_indices:
            # Create temporary directional loss with correct indices
            from .directional_intent import DirectionalIntentLoss
            temp_directional = DirectionalIntentLoss(
                position_indices=component_indices['position']
            )
            loss = temp_directional(pred, target, mask)
            losses[f'{prefix}_loss_directional'] = loss
            total_loss = total_loss + cfg.lambda_directional * loss
            lambda_sum += cfg.lambda_directional

        if cfg.normalize_total_by_lambda_sum and lambda_sum > 0:
            total_loss = total_loss / lambda_sum
        losses[f'diag_{prefix}_lambda_sum'] = float(lambda_sum)

        losses['total_loss'] = total_loss
        return losses

    def get_enabled_losses(self) -> List[str]:
        """
        Get list of enabled loss names.

        获取当前已启用的损失名称列表，用于日志打印。
        """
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
    output_mode: str = "PWVA",
    dt: float = 0.2,
    loss_config: Optional[Dict] = None,
) -> LossManager:
    """
    Factory function to create LossManager from config dict.

    工厂函数: 从配置字典创建 LossManager 实例。
    先创建默认 LossConfig，再用 loss_config 字典覆盖对应字段。

    Args:
        output_mode: 输出模式 (PW, PWVA 等)
        dt: 时间步长 (秒)
        loss_config: 可选的损失配置字典，键名与 LossConfig 字段一致

    Returns:
        配置好的 LossManager 实例
    """
    cfg = LossConfig(output_mode=output_mode, dt=dt)

    if loss_config:
        for key, value in loss_config.items():
            if hasattr(cfg, key):
                setattr(cfg, key, value)

    return LossManager(cfg)


# 预定义的损失配置方案，适用于不同训练场景
# Default loss configurations for different scenarios
DEFAULT_LOSS_CONFIGS = {
    # "minimal": 最小配置 — 仅基础损失 + 终点损失，适合快速调试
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
    # "balanced": 均衡配置 — 启用主要损失项，权重适中，适合常规训练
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
    # "physics_heavy": 物理约束增强 — 提高物理一致性权重，适合物理仿真场景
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

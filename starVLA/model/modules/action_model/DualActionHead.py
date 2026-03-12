# Copyright 2026 UAV-VLA Amur@BUAA-ColaLAB
# Dual Action Head: Separate heads for PW and VA with shared backbone

"""
Dual Action Head for PWVA tasks.

For PWVA (12D) tasks, this module provides two independent action heads:
- PW Head: Predicts Position + Orientation (6D)
- VA Head: Predicts Velocity + Acceleration (6D)

Both heads share the same VLM backbone and only decouple at the final output layer.
This allows the model to learn specialized representations for position/orientation
and velocity/acceleration while sharing most parameters.

Architecture:
    VLM Backbone (shared)
         |
         ├─> PW Head (6D output)
         └─> VA Head (6D output)
"""

import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple

from .MLP_ActionHeader import L1RegressionActionHead
from .GR00T_ActionHeader import FlowmatchingActionHead


class DualActionHeadMLP(nn.Module):
    """
    Dual MLP-based action heads for PWVA tasks.

    Uses two independent L1RegressionActionHead instances:
    - PW Head: 6D output (position + orientation)
    - VA Head: 6D output (velocity + acceleration)
    """

    def __init__(
        self,
        input_dim: int = 2048,
        hidden_dim: int = 4096,
        pw_dim: int = 6,  # Position + Orientation
        va_dim: int = 6,  # Velocity + Acceleration
        num_actions_chunk: int = 16,
    ):
        super().__init__()
        self.pw_dim = pw_dim
        self.va_dim = va_dim
        self.num_actions_chunk = num_actions_chunk

        # PW Head: Position + Orientation
        self.pw_head = L1RegressionActionHead(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            action_dim=pw_dim,
            NUM_ACTIONS_CHUNK=num_actions_chunk,
        )

        # VA Head: Velocity + Acceleration
        self.va_head = L1RegressionActionHead(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            action_dim=va_dim,
            NUM_ACTIONS_CHUNK=num_actions_chunk,
        )

    def forward(self, actions_hidden_states: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass with dual heads.

        Args:
            actions_hidden_states: (B, chunk_len, hidden_dim)

        Returns:
            Dict with keys:
                - 'pw': (B, chunk_len, 6) - Position + Orientation predictions
                - 'va': (B, chunk_len, 6) - Velocity + Acceleration predictions
                - 'combined': (B, chunk_len, 12) - Concatenated output
        """
        pw_output = self.pw_head(actions_hidden_states)  # (B, chunk_len, 6)
        va_output = self.va_head(actions_hidden_states)  # (B, chunk_len, 6)

        # Concatenate for compatibility with single-head interface
        combined_output = torch.cat([pw_output, va_output], dim=-1)  # (B, chunk_len, 12)

        return {
            'pw': pw_output,
            'va': va_output,
            'combined': combined_output,
        }

    def predict_action(self, actions_hidden_states: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Alias for forward (for compatibility)."""
        return self.forward(actions_hidden_states)


# class DualActionHeadFlowMatching(nn.Module):
#     """
#     Dual Flow-Matching action heads for PWVA tasks.

#     Uses two independent FlowmatchingActionHead instances:
#     - PW Head: 6D output (position + orientation)
#     - VA Head: 6D output (velocity + acceleration)
#     """

#     def __init__(
#         self,
#         config: Optional[dict] = None,
#         pw_dim: int = 6,
#         va_dim: int = 6,
#     ):
#         super().__init__()
#         self.config = config
#         self.pw_dim = pw_dim
#         self.va_dim = va_dim

#         # Get loss weights from config (default 3:1 ratio for PW:VA)
#         self.pw_weight = config.loss.get("dual_head_pw_weight", 0.75) if config and hasattr(config, 'loss') else 0.75
#         self.va_weight = config.loss.get("dual_head_va_weight", 0.25) if config and hasattr(config, 'loss') else 0.25

#         # Create separate configs for PW and VA heads
#         pw_config = self._create_head_config(config, pw_dim)
#         va_config = self._create_head_config(config, va_dim)

#         # PW Head: Position + Orientation
#         self.pw_head = FlowmatchingActionHead(pw_config)

#         # VA Head: Velocity + Acceleration
#         self.va_head = FlowmatchingActionHead(va_config)

#     def _create_head_config(self, config: dict, action_dim: int) -> dict:
#         """Create a modified config with specified action_dim."""
#         import copy
#         head_config = copy.deepcopy(config)
#         head_config.framework.action_model.action_dim = action_dim
#         head_config.framework.action_model.state_dim = action_dim
#         return head_config

#     def forward(
#         self,
#         vl_embs: torch.Tensor,
#         actions: torch.Tensor,
#         state: Optional[torch.Tensor] = None,
#     ) -> Dict[str, torch.Tensor]:
#         """
#         Forward pass with dual heads (training mode).

#         Args:
#             vl_embs: (B, L, H) - VLM hidden states
#             actions: (B, T, 12) - Ground truth actions (PW + VA)
#             state: (B, 1, 12) - Current state (optional)

#         Returns:
#             Dict with keys:
#                 - 'pw_loss': Scalar - PW head loss
#                 - 'va_loss': Scalar - VA head loss
#                 - 'total_loss': Scalar - Combined loss (for compatibility)
#         """
#         # Split actions into PW and VA
#         pw_actions = actions[..., :self.pw_dim]  # (B, T, 6)
#         va_actions = actions[..., self.pw_dim:]  # (B, T, 6)

#         # Split state if provided
#         pw_state = state[..., :self.pw_dim] if state is not None else None
#         va_state = state[..., self.pw_dim:] if state is not None else None

#         # Forward through both heads
#         pw_loss = self.pw_head(vl_embs, pw_actions, pw_state)
#         va_loss = self.va_head(vl_embs, va_actions, va_state)

#         # Apply loss weights (default 4:1 ratio for PW:VA)
#         weighted_total_loss = self.pw_weight * pw_loss + self.va_weight * va_loss

#         return {
#             'pw_loss': pw_loss,
#             'va_loss': va_loss,
#             'total_loss': weighted_total_loss,
#         }

#     def predict_action(
#         self,
#         vl_embs: torch.Tensor,
#         state: Optional[torch.Tensor] = None,
#         use_ddim: bool = True,
#         num_ddim_steps: int = 10,
#     ) -> Dict[str, torch.Tensor]:
#         """
#         Predict actions with dual heads (inference mode).

#         Args:
#             vl_embs: (B, L, H) - VLM hidden states
#             state: (B, 1, 12) - Current state (optional)
#             use_ddim: Whether to use DDIM sampling
#             num_ddim_steps: Number of DDIM steps

#         Returns:
#             Dict with keys:
#                 - 'pw': (B, T, 6) - PW predictions
#                 - 'va': (B, T, 6) - VA predictions
#                 - 'combined': (B, T, 12) - Concatenated output
#         """
#         # Split state if provided
#         pw_state = state[..., :self.pw_dim] if state is not None else None
#         va_state = state[..., self.pw_dim:] if state is not None else None

#         # Predict with both heads
#         pw_output = self.pw_head.predict_action(
#             vl_embs, pw_state, use_ddim, num_ddim_steps
#         )
#         va_output = self.va_head.predict_action(
#             vl_embs, va_state, use_ddim, num_ddim_steps
#         )

#         # Concatenate for compatibility
#         combined_output = torch.cat([pw_output, va_output], dim=-1)

#         return {
#             'pw': pw_output,
#             'va': va_output,
#             'combined': combined_output,
#         }




class DualDecoder(nn.Module):
    """
    自定义的双分支解码器，用于“无缝替换”底层的 action_decoder。
    使得 DiT 输出后分裂为 PW 和 VA 两个独立的头部网络。
    """
    def __init__(self, dit_output_dim: int, hidden_dim: int, pw_dim: int, va_dim: int):
        super().__init__()
        self.pw_head = nn.Sequential(
            nn.Linear(dit_output_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, pw_dim)
        )
        self.va_head = nn.Sequential(
            nn.Linear(dit_output_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, va_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 拼接回 12D。这样底层的 predict_action ODE 循环就能无缝处理！
        return torch.cat([self.pw_head(x), self.va_head(x)], dim=-1)


class DualActionHeadFlowMatching(nn.Module):
    """
    True Dual Flow-Matching action head for PWVA tasks.
    保证对外接口一致，同时实现 DiT 主干共享。
    """

    def __init__(
        self,
        config: Optional[dict] = None,
        pw_dim: int = 6,
        va_dim: int = 6,
    ):
        super().__init__()
        self.config = config
        self.pw_dim = pw_dim
        self.va_dim = va_dim
        self.total_dim = pw_dim + va_dim

        # 获取 Loss 权重
        self.pw_weight = config.loss.get("dual_head_pw_weight", 4.0) if config and hasattr(config, 'loss') else 4.0
        self.va_weight = config.loss.get("dual_head_va_weight", 1.0) if config and hasattr(config, 'loss') else 1.0

        # 1. 创建一个 12D (PW+VA) 的共享配置
        shared_config = self._create_head_config(config, self.total_dim)

        # 2. 实例化唯一的共享 FlowMatching 动作头（包含完整的 DiT 主干，省下 50% 显存）
        self.shared_head = FlowmatchingActionHead(shared_config)

        # 3. 拦截并替换共享头的 action_decoder 为我们的双分支解码器
        dit_output_dim = self.shared_head.model.config.output_dim
        hidden_dim = self.shared_head.hidden_size
        
        self.dual_decoder = DualDecoder(
            dit_output_dim=dit_output_dim, 
            hidden_dim=hidden_dim, 
            pw_dim=pw_dim, 
            va_dim=va_dim
        )
        self.shared_head.action_decoder = self.dual_decoder

    def _create_head_config(self, config: dict, action_dim: int) -> dict:
        import copy
        head_config = copy.deepcopy(config)
        head_config.framework.action_model.action_dim = action_dim
        head_config.framework.action_model.state_dim = action_dim
        return head_config

    def forward(
        self,
        vl_embs: torch.Tensor,
        actions: torch.Tensor,
        state: Optional[torch.Tensor] = None,
        **kwargs # 捕获底层可能传入的 encoder_attention_mask 等参数
    ) -> Dict[str, torch.Tensor]:
        """
        训练模式 (Training Mode):
        复用 shared_head 的组件前向传播，并在最后一层解耦计算加权 Loss。
        """
        sh = self.shared_head
        device = vl_embs.device
        encoder_attention_mask = kwargs.get('encoder_attention_mask', None)
        
        # --- 1. FlowMatching 噪声构建 ---
        noise = torch.randn_like(actions)
        t = sh.sample_time(actions.shape[0], device, actions.dtype)[:, None, None]
        noisy_trajectory = (1 - t) * noise + t * actions
        velocity = actions - noise  # [B, T, 12] 目标速度场

        # --- 2. 状态与动作编码 ---
        t_discretized = (t[:, 0, 0] * sh.num_timestep_buckets).long()
        action_features = sh.action_encoder(noisy_trajectory, t_discretized)
        
        if sh.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
            action_features = action_features + sh.position_embedding(pos_ids).unsqueeze(0)

        state_features = sh.state_encoder(state) if state is not None else None
        
        # 【Bug 修复】为多帧 State 添加位置编码，保留动力学时序感知能力
        if state_features is not None and state_features.shape[1] > 1 and sh.config.add_pos_embed:
            state_pos_ids = torch.arange(state_features.shape[1], dtype=torch.long, device=device)
            state_features = state_features + sh.position_embedding(state_pos_ids).unsqueeze(0)

        future_tokens = sh.future_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1)

        # 拼接传入 DiT
        sa_embs = torch.cat((state_features, future_tokens, action_features), dim=1) \
            if state_features is not None else torch.cat((future_tokens, action_features), dim=1)

        # --- 3. DiT 共享主干特征提取 ---
        model_output = sh.model(
            hidden_states=sa_embs,
            encoder_hidden_states=vl_embs,
            encoder_attention_mask=encoder_attention_mask,
            timestep=t_discretized,
            return_all_hidden_states=False,
        )

        # --- 4. 双头解码与独立 Loss 加权计算 ---
        pred_pw = self.dual_decoder.pw_head(model_output)[:, -actions.shape[1] :]
        pred_va = self.dual_decoder.va_head(model_output)[:, -actions.shape[1] :]

        target_pw = velocity[..., :self.pw_dim]
        target_va = velocity[..., self.pw_dim:]

        # Per-dimension weights from global 12D ranges:
        # PW: [0:3]=pos, [3:6]=att ; VA: [0:3]=vel, [3:6]=acc
        dim_w_pw = torch.ones(self.pw_dim, device=pred_pw.device, dtype=pred_pw.dtype)
        dim_w_va = torch.ones(self.va_dim, device=pred_va.device, dtype=pred_va.dtype)
        component_weights = kwargs.get('component_weights', None)
        if component_weights is not None:
            for (start, end), weight in component_weights:
                w = float(weight)
                if end <= self.pw_dim:
                    dim_w_pw[start:end] = w
                elif start >= self.pw_dim:
                    va_start = start - self.pw_dim
                    va_end = min(end - self.pw_dim, self.va_dim)
                    if va_start < self.va_dim and va_end > va_start:
                        dim_w_va[va_start:va_end] = w

        sq_pw = (pred_pw - target_pw) ** 2
        sq_va = (pred_va - target_va) ** 2
        sq_pw_weighted = sq_pw * dim_w_pw.view(1, 1, -1)
        sq_va_weighted = sq_va * dim_w_va.view(1, 1, -1)
        dim_w_pw_sum = dim_w_pw.sum()
        dim_w_va_sum = dim_w_va.sum()

        # Apply action_mask if provided: [B, T] → [B, T, 1] broadcast
        action_mask = kwargs.get('action_mask', None)
        mask = None
        if action_mask is not None:
            mask = action_mask.unsqueeze(-1).to(dtype=pred_pw.dtype)

        def _weighted_masked_mean(err: torch.Tensor, dim_weight_sum: torch.Tensor) -> torch.Tensor:
            if mask is None:
                return err.sum() / (err.shape[0] * err.shape[1] * dim_weight_sum + 1e-8)
            return (err * mask).sum() / (mask.sum() * dim_weight_sum + 1e-8)

        pw_loss = _weighted_masked_mean(sq_pw_weighted, dim_w_pw_sum)
        va_loss = _weighted_masked_mean(sq_va_weighted, dim_w_va_sum)
        pw_pos_loss = _weighted_masked_mean(sq_pw_weighted[..., :3], dim_w_pw[:3].sum())
        pw_att_loss = _weighted_masked_mean(sq_pw_weighted[..., 3:6], dim_w_pw[3:6].sum())
        va_vel_loss = _weighted_masked_mean(sq_va_weighted[..., :3], dim_w_va[:3].sum())
        va_acc_loss = _weighted_masked_mean(sq_va_weighted[..., 3:6], dim_w_va[3:6].sum())

        dual_weight_sum = self.pw_weight + self.va_weight
        weighted_total_loss = self.pw_weight * pw_loss + self.va_weight * va_loss
        weighted_total_loss = weighted_total_loss / (dual_weight_sum + 1e-8)
        if action_mask is not None:
            mask_valid_ratio = action_mask.float().mean()
        else:
            mask_valid_ratio = torch.tensor(1.0, device=pred_pw.device, dtype=pred_pw.dtype)

        return {
            'pw_loss': pw_loss,
            'va_loss': va_loss,
            'pw_pos_loss': pw_pos_loss,
            'pw_att_loss': pw_att_loss,
            'va_vel_loss': va_vel_loss,
            'va_acc_loss': va_acc_loss,
            'total_loss': weighted_total_loss,
            'mask_valid_ratio': mask_valid_ratio,
            'diag_dual_weight_sum': float(dual_weight_sum),
            'diag_dim_weight_sum_pw': float(dim_w_pw_sum.item()),
            'diag_dim_weight_sum_va': float(dim_w_va_sum.item()),
        }

    def predict_action(
        self,
        vl_embs: torch.Tensor,
        state: Optional[torch.Tensor] = None,
        **kwargs 
    ) -> Dict[str, torch.Tensor]:
        """
        推理模式 (Inference Mode):
        完美利用底层的 Euler 积分循环，将生成的 12D 结果拆包分发。
        """
        # 1. 跑完底层的 Euler 去噪循环，直接获得 12D 的完整预测
        # 因为在 __init__ 里替换了 action_decoder，这里的 ODE 每一步都会自动走我们的 DualDecoder
        combined_output = self.shared_head.predict_action(vl_embs, state=state)

        # 2. 将 12D 结果切片，严格保证对外返回字典结构一致
        pw_output = combined_output[..., :self.pw_dim]
        va_output = combined_output[..., self.pw_dim:]

        return {
            'pw': pw_output,
            'va': va_output,
            'combined': combined_output,
        }

def get_dual_action_head(config: dict, action_model_type: str):
    """
    Factory function to create dual action head based on model type.

    Args:
        config: Global configuration
        action_model_type: "MLP" or "FlowMatching"

    Returns:
        DualActionHead instance
    """
    action_model_cfg = config.framework.action_model

    if action_model_type == "MLP":
        return DualActionHeadMLP(
            input_dim=action_model_cfg.action_hidden_dim,
            hidden_dim=action_model_cfg.hidden_dim,
            pw_dim=6,
            va_dim=6,
            num_actions_chunk=action_model_cfg.num_actions_chunk,
        )
    elif action_model_type == "FlowMatching":
        return DualActionHeadFlowMatching(
            config=config,
            pw_dim=6,
            va_dim=6,
        )
    else:
        raise ValueError(f"Unsupported action_model_type: {action_model_type}")

# Copyright 2026 UAV-VLA Amur@BUAA-ColaLAB
# Qwen-GR00T with Memory Context

"""
QwenGR00T Memory版本：带历史上下文的VLA模型

与baseline的关键区别：
1. 历史编码器（Temporal Transformer/LSTM）处理历史帧
2. 相对位姿编码融合历史知识
3. 历史状态和动作缓存
"""

import sys
from pathlib import Path
from typing import List, Optional, Tuple, Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image

_workspace_root = Path(__file__).parent.parent.parent.parent
if str(_workspace_root) not in sys.path:
    sys.path.insert(0, str(_workspace_root))

from starVLA.training.trainer_utils import initialize_overwatch
from starVLA.model.framework.base_framework import baseframework
from starVLA.model.modules.vlm import get_vlm_model
from starVLA.model.modules.action_model.GR00T_ActionHeader import get_action_model, FlowmatchingActionHead
from starVLA.model.tools import FRAMEWORK_REGISTRY

logger = initialize_overwatch(__name__)
IGNORE_INDEX = -100


class TemporalTransformerEncoder(nn.Module):
    """时序Transformer编码器：处理历史帧序列"""

    def __init__(
        self,
        input_dim: int = 2048,  # VLM hidden dim
        hidden_dim: int = 512,
        num_layers: int = 2,
        num_heads: int = 8,
        dropout: float = 0.1,
        use_relative_pose: bool = True,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.use_relative_pose = use_relative_pose

        # 输入投影
        self.input_proj = nn.Linear(input_dim, hidden_dim)

        # 相对位姿编码器（如果启用）
        if use_relative_pose:
            self.pose_encoder = nn.Sequential(
                nn.Linear(4, hidden_dim // 4),  # (dx, dy, dz, dyaw) -> hidden
                nn.ReLU(),
                nn.Linear(hidden_dim // 4, hidden_dim),
            )

        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 输出投影
        self.output_proj = nn.Linear(hidden_dim, input_dim)

    def forward(
        self,
        history_features: torch.Tensor,  # [B, N, input_dim] - 历史帧的VLM特征
        relative_poses: Optional[torch.Tensor] = None,  # [B, N, 4] - 相对位姿
        attention_mask: Optional[torch.Tensor] = None,  # [B, N] - mask
    ) -> torch.Tensor:
        """
        Args:
            history_features: [B, N, input_dim] - 历史帧的VLM特征
            relative_poses: [B, N, 4] - 相对位姿 (dx, dy, dz, dyaw)
            attention_mask: [B, N] - attention mask (1=valid, 0=padding)

        Returns:
            encoded_history: [B, input_dim] - 编码后的历史上下文
        """
        B, N, _ = history_features.shape

        # 投影到hidden_dim
        x = self.input_proj(history_features)  # [B, N, hidden_dim]

        # 融合相对位姿信息
        if self.use_relative_pose and relative_poses is not None:
            pose_emb = self.pose_encoder(relative_poses)  # [B, N, hidden_dim]
            x = x + pose_emb

        # Transformer编码
        # 注意：TransformerEncoder的mask是反的（True=masked）
        if attention_mask is not None:
            # 转换mask：1=valid -> False, 0=padding -> True
            src_key_padding_mask = (attention_mask == 0)
        else:
            src_key_padding_mask = None

        x = self.transformer(x, src_key_padding_mask=src_key_padding_mask)  # [B, N, hidden_dim]

        # 聚合：使用mean pooling（考虑mask）
        if attention_mask is not None:
            mask_expanded = attention_mask.unsqueeze(-1)  # [B, N, 1]
            x_masked = x * mask_expanded
            x_pooled = x_masked.sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1)  # [B, hidden_dim]
        else:
            x_pooled = x.mean(dim=1)  # [B, hidden_dim]

        # 投影回input_dim
        encoded_history = self.output_proj(x_pooled)  # [B, input_dim]

        return encoded_history


@FRAMEWORK_REGISTRY.register("QwenGR00TMemory")
class Qwen_GR00T_Memory(baseframework):
    """
    带记忆上下文的VLA模型

    架构：
    1. VLM编码当前帧 -> current_hidden [B, L, H]
    2. VLM编码历史帧 -> history_hidden [B, N, L, H]
    3. TemporalTransformer聚合历史 -> history_context [B, H]
    4. 融合当前和历史 -> fused_hidden [B, L+1, H]
    5. Action Model预测未来动作
    """

    def __init__(self, config: Optional[dict] = None, **kwargs) -> None:
        super().__init__()
        self.config = config

        # VLM接口
        self.qwen_vl_interface = get_vlm_model(config=self.config)

        # 历史编码器
        history_cfg = config.framework.get("history_encoder", {})
        self.history_encoder = TemporalTransformerEncoder(
            input_dim=self.qwen_vl_interface.model.config.hidden_size,
            hidden_dim=history_cfg.get("hidden_dim", 512),
            num_layers=history_cfg.get("num_layers", 2),
            num_heads=history_cfg.get("num_heads", 8),
            dropout=history_cfg.get("dropout", 0.1),
            use_relative_pose=history_cfg.get("use_relative_pose", True),
        )

        # Action Model配置
        if hasattr(self.config.framework.action_model, 'diffusion_model_cfg'):
            self.config.framework.action_model.diffusion_model_cfg.cross_attention_dim = \
                self.qwen_vl_interface.model.config.hidden_size

        self.action_model: FlowmatchingActionHead = get_action_model(config=self.config)

        self.future_action_window_size = config.framework.action_model.future_action_window_size
        self.past_action_window_size = config.framework.action_model.past_action_window_size
        self.chunk_len = self.past_action_window_size + 1 + self.future_action_window_size

    def _encode_history(
        self,
        history_images: List[List[Image.Image]],  # [B, [N images]]
        history_relative_poses: List[np.ndarray],  # [B, [N, 4]]
        instructions: List[str],  # [B]
    ) -> torch.Tensor:
        """编码历史帧序列

        Args:
            history_images: [B, [N images]] - 每个样本的历史图像列表
            history_relative_poses: [B, [N, 4]] - 相对位姿
            instructions: [B] - 指令（与历史帧共享）

        Returns:
            history_context: [B, H] - 编码后的历史上下文
        """
        batch_size = len(history_images)
        device = next(self.parameters()).device

        # 检查是否有历史帧
        history_lengths = [len(imgs) for imgs in history_images]
        max_history_len = max(history_lengths) if history_lengths else 0

        if max_history_len == 0:
            # 没有历史帧，返回零向量
            return torch.zeros(
                batch_size,
                self.qwen_vl_interface.model.config.hidden_size,
                device=device,
                dtype=torch.bfloat16
            )

        # 编码每个历史帧
        history_features_list = []
        attention_masks = []

        for b in range(batch_size):
            imgs = history_images[b]
            n_frames = len(imgs)

            if n_frames == 0:
                # 该样本无历史帧，用零填充
                history_features_list.append(
                    torch.zeros(
                        max_history_len,
                        self.qwen_vl_interface.model.config.hidden_size,
                        device=device,
                        dtype=torch.bfloat16
                    )
                )
                attention_masks.append(torch.zeros(max_history_len, device=device))
            else:
                # 编码历史帧
                frame_features = []
                for img in imgs:
                    # 使用VLM编码单帧
                    qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(
                        images=[[img]],
                        instructions=[instructions[b]]
                    )
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        outputs = self.qwen_vl_interface(**qwen_inputs, output_hidden_states=True)
                        # 使用最后一层的mean pooling作为帧特征
                        frame_feat = outputs.hidden_states[-1].mean(dim=1)  # [1, H]
                        frame_features.append(frame_feat)

                # Stack历史帧特征
                history_feat = torch.cat(frame_features, dim=0)  # [N, H]

                # Padding到max_history_len
                if n_frames < max_history_len:
                    padding = torch.zeros(
                        max_history_len - n_frames,
                        history_feat.shape[1],
                        device=device,
                        dtype=history_feat.dtype
                    )
                    history_feat = torch.cat([history_feat, padding], dim=0)

                history_features_list.append(history_feat)

                # Attention mask
                mask = torch.ones(max_history_len, device=device)
                mask[n_frames:] = 0
                attention_masks.append(mask)

        # Stack batch
        history_features = torch.stack(history_features_list, dim=0)  # [B, N, H]
        attention_mask = torch.stack(attention_masks, dim=0)  # [B, N]

        # 准备相对位姿
        relative_poses_tensor = torch.zeros(batch_size, max_history_len, 4, device=device)
        for b in range(batch_size):
            poses = history_relative_poses[b]
            if len(poses) > 0:
                n = min(len(poses), max_history_len)
                relative_poses_tensor[b, :n] = torch.from_numpy(poses[:n]).to(device)

        # 使用历史编码器
        history_context = self.history_encoder(
            history_features,
            relative_poses_tensor,
            attention_mask
        )  # [B, H]

        return history_context

    def forward(self, examples: List[dict] = None, **kwargs) -> Dict:
        """Forward pass with memory context"""
        # 提取输入
        batch_images = [example["image"] for example in examples]
        instructions = [example["lang"] for example in examples]
        actions = [example["action"] for example in examples]
        state = [example["state"] for example in examples] if "state" in examples[0] else None

        # 提取历史上下文
        history_images = [example.get("history_images", []) for example in examples]
        history_relative_poses = [example.get("history_relative_poses", np.array([])) for example in examples]

        # 1. 编码当前帧
        qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(
            images=batch_images,
            instructions=instructions
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            qwenvl_outputs = self.qwen_vl_interface(
                **qwen_inputs,
                output_hidden_states=True,
                return_dict=True,
            )
            current_hidden = qwenvl_outputs.hidden_states[-1]  # [B, L, H]

        # 2. 编码历史帧
        history_context = self._encode_history(
            history_images,
            history_relative_poses,
            instructions
        )  # [B, H]

        # 3. 融合当前和历史
        # 将history_context作为额外的token添加到序列中
        history_context_expanded = history_context.unsqueeze(1)  # [B, 1, H]
        fused_hidden = torch.cat([current_hidden, history_context_expanded], dim=1)  # [B, L+1, H]

        # 4. Action Model预测
        with torch.autocast("cuda", dtype=torch.float32):
            actions = torch.tensor(
                np.array(actions), device=fused_hidden.device, dtype=fused_hidden.dtype
            )
            actions_target = actions[:, -(self.future_action_window_size+1):, :]

            repeated_diffusion_steps = (
                self.config.trainer.get("repeated_diffusion_steps", 4)
                if self.config and self.config.trainer else 4
            )
            actions_target_repeated = actions_target.repeat(repeated_diffusion_steps, 1, 1)
            fused_hidden_repeated = fused_hidden.repeat(repeated_diffusion_steps, 1, 1)

            state_repeated = None
            if state is not None:
                state = torch.tensor(
                    np.array(state), device=fused_hidden.device, dtype=fused_hidden.dtype
                )
                state_repeated = state.repeat(repeated_diffusion_steps, 1, 1)

            action_loss = self.action_model(
                fused_hidden_repeated,
                actions_target_repeated,
                state_repeated
            )

        return {"action_loss": action_loss}

    @torch.inference_mode()
    def predict_action(self, examples: List[dict], **kwargs) -> Dict:
        """Inference with memory context"""
        if type(examples) is not list:
            examples = [examples]

        batch_images = [example["image"] for example in examples]
        instructions = [example["lang"] for example in examples]
        state = [example["state"] for example in examples] if "state" in examples[0] else None

        history_images = [example.get("history_images", []) for example in examples]
        history_relative_poses = [example.get("history_relative_poses", np.array([])) for example in examples]

        # 编码当前帧
        qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(
            images=batch_images,
            instructions=instructions
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            qwenvl_outputs = self.qwen_vl_interface(
                **qwen_inputs,
                output_hidden_states=True,
                return_dict=True,
            )
            current_hidden = qwenvl_outputs.hidden_states[-1]

        # 编码历史帧
        history_context = self._encode_history(
            history_images,
            history_relative_poses,
            instructions
        )

        # 融合
        history_context_expanded = history_context.unsqueeze(1)
        fused_hidden = torch.cat([current_hidden, history_context_expanded], dim=1)

        # 预测
        state_tensor = torch.from_numpy(np.array(state)).to(
            fused_hidden.device, dtype=fused_hidden.dtype
        ) if state is not None else None

        with torch.autocast("cuda", dtype=torch.float32):
            pred_actions = self.action_model.predict_action(fused_hidden, state_tensor)

        normalized_actions = pred_actions.detach().cpu().numpy()
        return {"normalized_actions": normalized_actions}

# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by [Jinhui YE / HKUST University] in [2025]. 

"""
Qwen-OFT Framework

A lightweight implementation that uses an action special token to parallelly predict continuous actions
conditioned on multi-view images plus a language instruction (shares parameters with the VLM).
Inspired by OpenVLA-OFT
Key Points:
  - Qwen2.5 vision-language backbone
  - Injects an action special token into the VLM
  - Continuous action prediction via L1 regression over the action special token hidden states


Note: How to add special tokens to Qwen2.5:
  download our model checkpoint with special tokens added: https://huggingface.co/StarVLA/Qwen2.5-VL-3B-Instruct-Action
  or /starVLA/model/modules/vlm/tools/add_qwen_special_tokens/README.md （adpat a little code)
  
"""
from typing import List
from contextlib import nullcontext
from tqdm import tqdm
from typing import List, Optional, Tuple
import torch
import torch.nn as nn
import numpy as np
from PIL import Image



from starVLA.training.trainer_utils import initialize_overwatch
from starVLA.model.tools import FRAMEWORK_REGISTRY
try:
    from deployment.model_server.tools.image_tools import to_pil_preserve
except ImportError:
    # Fallback: identity function that ensures PIL Images
    def to_pil_preserve(images, **kwargs):
        if isinstance(images, (list, tuple)):
            return [to_pil_preserve(img) for img in images]
        if isinstance(images, Image.Image):
            return images
        if isinstance(images, np.ndarray):
            return Image.fromarray(images.astype(np.uint8))
        return images

logger = initialize_overwatch(__name__)

# HuggingFace Default / LLaMa-2 IGNORE_INDEX (for labels)
IGNORE_INDEX = -100


class StateHistoryEncoder(nn.Module):
    """Encode state + history_actions into a conditioning vector for OFT.

    Produces a vector of dimension ``output_dim`` (= VLM hidden size) that
    is **added** to each action-token query before the MLP regression head.
    The last linear layer is zero-initialised so the encoder has no effect
    at the start of training, ensuring stable warm-up.
    """

    def __init__(self, state_dim: int, history_window: int, output_dim: int):
        super().__init__()
        self.state_dim = state_dim
        self.history_window = history_window
        input_dim = state_dim * (1 + history_window)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.GELU(),
            nn.Linear(output_dim, output_dim),
        )
        nn.init.zeros_(self.encoder[-1].weight)
        nn.init.zeros_(self.encoder[-1].bias)

    def forward(
        self,
        state: torch.Tensor,
        history_actions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            state: [B, 1, D] or [B, D]
            history_actions: [B, K, D] or None
        Returns:
            cond: [B, output_dim]
        """
        if state.dim() == 3:
            state_flat = state.squeeze(1)  # [B, D]
        else:
            state_flat = state

        B = state_flat.shape[0]
        device, dtype = state_flat.device, state_flat.dtype

        if history_actions is not None:
            history_flat = history_actions.reshape(B, -1)  # [B, K*D]
        else:
            history_flat = torch.zeros(
                B, self.history_window * self.state_dim,
                device=device, dtype=dtype,
            )

        combined = torch.cat([state_flat, history_flat], dim=-1)  # [B, (1+K)*D]
        # Keep dtype aligned with encoder weights across CPU/GPU mixed precision paths.
        enc_dtype = self.encoder[0].weight.dtype
        if combined.dtype != enc_dtype:
            combined = combined.to(dtype=enc_dtype)
        return self.encoder(combined)  # [B, output_dim]


def _cuda_autocast(dtype):
    """Enable autocast only when CUDA is available."""
    if torch.cuda.is_available():
        return torch.autocast("cuda", dtype=dtype)
    return nullcontext()

from starVLA.model.framework.base_framework import baseframework
from starVLA.model.modules.vlm import get_vlm_model
from starVLA.model.modules.action_model.MLP_ActionHeader import get_action_model
from starVLA.model.modules.action_model.DualActionHead import DualActionHeadMLP
from starVLA.training.trainer_utils.trainer_tools import resize_images
from starVLA.utils.vla_prompt_builder import UAVPromptBuilder

@FRAMEWORK_REGISTRY.register("QwenOFT")
class Qwenvl_OFT(baseframework):
    """
    Multimodal vision-language-action model.

    Components:
      - Qwen2.5 VL interface for fused language/vision token embeddings
      - Layer-wise QFormer for multi-layer feature aggregation
      - DINO encoder for dense multi-view spatial tokens
      - DiT diffusion head for future action sequence modeling

    Focus: Predict future continuous actions conditioned on images + instruction.
    """

    def __init__(
        self,
        config: Optional[dict] = None,
        **kwargs,
    ) -> None:
        """
        Construct all submodules and cache key configuration values.

        Args:
            config: Hierarchical configuration (OmegaConf/dict) containing framework + trainer sections.
            **kwargs: Reserved for future overrides (unused).
        """
        super().__init__()
        self.config = config
        self.qwen_vl_interface = get_vlm_model(config=self.config)
        # align dims --> we should put them to config or no?
        config.framework.action_model.action_hidden_dim = self.qwen_vl_interface.model.config.hidden_size

        # Check if we should use dual action head for PWVA mode
        output_mode = config.loss.get("output_mode", "PWVA")
        self.use_dual_head = (output_mode == "PWVA")

        if self.use_dual_head:
            # Use dual action head: separate PW and VA heads
            self.action_model = DualActionHeadMLP(
                input_dim=config.framework.action_model.action_hidden_dim,
                hidden_dim=config.framework.action_model.hidden_dim,
                pw_dim=6,  # Position + Orientation
                va_dim=6,  # Velocity + Acceleration
                num_actions_chunk=config.framework.action_model.num_actions_chunk,
            )
        else:
            # Use single action head
            self.action_model = get_action_model(config=self.config)

        self.future_action_window_size = config.framework.action_model.future_action_window_size
        self.past_action_window_size = config.framework.action_model.past_action_window_size
        # 统一输出长度：优先 action_horizon，避免依赖 future+1 的旧式语义
        self.target_horizon = int(
            getattr(config.framework.action_model, "action_horizon",
                    self.past_action_window_size + 1 + self.future_action_window_size)
        )
        self.chunk_len = self.target_horizon
        # self.hidden_dim = config.framework.action_model.action_hidden_dim

        self.action_token = "🔍" # TODO also can add spacail token to Qwen, but too complex
        self.action_token_id = self.qwen_vl_interface.processor.tokenizer("🔍", add_special_tokens=False)["input_ids"][0]

        # State + History conditioning encoder
        state_dim = getattr(config.framework.action_model, 'state_dim', 0)
        model_cfg = getattr(config, 'model', None)
        history_window = getattr(model_cfg, 'history_window', 0) if model_cfg else 0
        self.history_window = history_window
        vlm_hidden = self.qwen_vl_interface.model.config.hidden_size
        if state_dim > 0:
            self.state_history_encoder = StateHistoryEncoder(
                state_dim=state_dim,
                history_window=history_window,
                output_dim=vlm_hidden,
            )
        else:
            self.state_history_encoder = None
        self.prompt_builder = UAVPromptBuilder(config)

    def forward(
        self,
        examples: List[dict] = None,
        **kwargs,
    ) -> Tuple:
        """
        训练前向：直接回归未来动作（无扩散）。

        Flow:
          1. Build QwenVL inputs (images + instruction tokens)
          2. Extract hidden states from configured layer range
          7. Predict action and compute L1 loss

        Args:
            examples: List[dict], each dict requires:
                - image: List[PIL.Image] (multi-view)
                - lang: str instruction
                - action: np.ndarray or list shaped [T, action_dim]
            **kwargs: Reserved.

        Returns:
            dict:
                action_loss (torch.Tensor): Scalar diffusion noise prediction loss.
        """
        batch_images = [example["image"] for example in examples]  #  [B，[PLT]]
        prompt_pack = self.prompt_builder.build_batch_prompts(examples)
        instructions = prompt_pack["instructions"]  # [B, str]
        system_prompts = prompt_pack["system_prompts"]  # [B, str] | None
        actions = [example["action"] for example in examples]  # label [B， len, 7]

        # state + history_actions (V2 dataloader 提供)
        state = [example["state"] for example in examples] if "state" in examples[0] else None
        history_actions = [example["history_actions"] for example in examples] if "history_actions" in examples[0] else None

        # step 0: add special action token to instruction
        action_tokens = self.action_token* self.chunk_len #can't add " " between two tokens, otherwise will be tokenized to multiple tokens
        prompt_suffix = f" Please predict the next {self.chunk_len} robot actions: <action>{action_tokens}<action>."
        instructions = [instruction + prompt_suffix for instruction in instructions]

        # Step 1: QWenVL input format
        qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(
            images=batch_images,
            instructions=instructions,
            system_prompts=system_prompts,
        )
        with _cuda_autocast(torch.bfloat16):
            qwenvl_outputs = self.qwen_vl_interface(
                **qwen_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            # last_hidden_state: [B, seq_len, H]
            last_hidden = qwenvl_outputs.hidden_states[-1]   # [B, L, H]

        # Step 4: Action Expert Forward and Loss
        with _cuda_autocast(torch.bfloat16):
            # 提取动作 token embedding 作为动作预测查询
            input_ids = qwen_inputs.get("input_ids", None)
            action_queries = self._gather_action_token_embeddings(last_hidden, input_ids, action_token_id=self.action_token_id)  # [B, chunk_len, H]

            # State + History additive conditioning
            if self.state_history_encoder is not None and state is not None:
                enc_dtype = self.state_history_encoder.encoder[0].weight.dtype
                state_t = torch.tensor(
                    np.array(state), device=action_queries.device, dtype=enc_dtype,
                )
                history_t = None
                if history_actions is not None:
                    history_t = torch.tensor(
                        np.array(history_actions), device=action_queries.device, dtype=enc_dtype,
                    )
                cond = self.state_history_encoder(state_t, history_t)  # [B, H]
                cond = cond.to(dtype=action_queries.dtype)
                action_queries = action_queries + cond.unsqueeze(1)    # broadcast → [B, chunk_len, H]

            head_dtype = next(self.action_model.parameters()).dtype
            if action_queries.dtype != head_dtype:
                action_queries = action_queries.to(dtype=head_dtype)
            pred_output = self.action_model.predict_action(action_queries)  # (B, chunk_len, action_dim) or dict

            # Handle dual head output format
            if self.use_dual_head and isinstance(pred_output, dict):
                pred_pw = pred_output['pw']    # [B, chunk_len, 6]
                pred_va = pred_output['va']    # [B, chunk_len, 6]
                pred_actions = pred_output['combined']  # [B, chunk_len, 12]
            else:
                pred_actions = pred_output     # [B, chunk_len, action_dim]

            # 标签对齐：取最后 H 段，H=action_horizon
            actions = torch.tensor(
                np.array(actions), device=pred_actions.device, dtype=pred_actions.dtype
            )  # [B, T_full, action_dim]
            if actions.shape[1] < self.target_horizon:
                raise ValueError(
                    f"actions length {actions.shape[1]} < target_horizon {self.target_horizon}; "
                    "please align dataset horizon with model action_horizon."
                )
            actions_target = actions[:, -self.target_horizon:, :]  # [B, H, D]

            # action_mask 支持 (V2 尾部 padding)
            action_mask = kwargs.get('action_mask', None)
            action_mask_cropped = None
            if action_mask is not None:
                action_mask_cropped = action_mask[:, -actions_target.shape[1]:]
                action_mask_cropped = action_mask_cropped.to(pred_actions.device)  # [B, chunk_len]

            # Common weighted-L1 reducer: scale-invariant to global weight scaling.
            def _weighted_l1(
                pred_x: torch.Tensor,
                target_x: torch.Tensor,
                dim_weights: torch.Tensor,
                mask_2d: Optional[torch.Tensor],
            ) -> torch.Tensor:
                abs_err = torch.abs(pred_x - target_x)
                weighted_err = abs_err * dim_weights.view(1, 1, -1)
                dim_weight_sum = dim_weights.sum()
                if mask_2d is not None:
                    mask_3d = mask_2d.unsqueeze(-1).to(weighted_err.dtype)
                    return (weighted_err * mask_3d).sum() / (mask_3d.sum() * dim_weight_sum + 1e-8)
                return weighted_err.sum() / (
                    weighted_err.shape[0] * weighted_err.shape[1] * dim_weight_sum + 1e-8
                )

            # 计算损失
            if self.use_dual_head:
                pw_weight = self.config.loss.get("dual_head_pw_weight", 4.0)
                va_weight = self.config.loss.get("dual_head_va_weight", 1.0)
                target_pw = actions_target[:, :, :6]
                target_va = actions_target[:, :, 6:]
                w_pos = float(self.config.loss.get("w_pos", 1.0))
                w_att = float(self.config.loss.get("w_att", 0.5))
                w_vel = float(self.config.loss.get("w_vel", 0.5))
                w_acc = float(self.config.loss.get("w_acc", 0.3))
                pw_dim_weights = torch.tensor(
                    [w_pos, w_pos, w_pos, w_att, w_att, w_att],
                    device=pred_actions.device,
                    dtype=pred_actions.dtype,
                )
                va_dim_weights = torch.tensor(
                    [w_vel, w_vel, w_vel, w_acc, w_acc, w_acc],
                    device=pred_actions.device,
                    dtype=pred_actions.dtype,
                )
                loss_pw = _weighted_l1(pred_pw, target_pw, pw_dim_weights, action_mask_cropped)
                loss_va = _weighted_l1(pred_va, target_va, va_dim_weights, action_mask_cropped)
                dual_weight_sum = pw_weight + va_weight
                action_loss = (pw_weight * loss_pw + va_weight * loss_va) / (dual_weight_sum + 1e-8)
            else:
                dim_weights = torch.ones(
                    pred_actions.shape[-1],
                    device=pred_actions.device,
                    dtype=pred_actions.dtype,
                )
                if pred_actions.shape[-1] >= 6:
                    w_pos = float(self.config.loss.get("w_pos", 1.0))
                    w_att = float(self.config.loss.get("w_att", 0.5))
                    dim_weights[:3] = w_pos
                    dim_weights[3:6] = w_att
                action_loss = _weighted_l1(pred_actions, actions_target, dim_weights, action_mask_cropped)

        # 返回 pred_actions 以支持辅助损失 (endpoint/smoothness/physics)
        result = {"action_loss": action_loss, "pred_actions": pred_actions, "actions_target": actions_target}
        if self.use_dual_head:
            result["pw_loss"] = loss_pw
            result["va_loss"] = loss_va
            result["diag_dual_weight_sum"] = float(dual_weight_sum)
        if action_mask_cropped is not None:
            result["action_mask_cropped"] = action_mask_cropped
            result["mask_valid_ratio"] = action_mask_cropped.float().mean()
        return result

    @torch.inference_mode()
    def predict_action(
        self,
        examples: List[dict] = None,
        **kwargs: str,
    ) -> np.ndarray:
        """
        推理：单次前向直接回归未来动作（无扩散采样）。

        Steps:
          1. Resize images to training resolution (if specified)
          2. Encode with QwenVL (hidden states retained)
          6. Return normalized action trajectory

        Returns:
            dict:
                normalized_actions (np.ndarray): Shape [B, T, action_dim], diffusion-sampled normalized actions.
        """
        
        batch_images = [to_pil_preserve(example["image"]) for example in examples]  #  [B，[PLT]]
        prompt_pack = self.prompt_builder.build_batch_prompts(examples)
        instructions = prompt_pack["instructions"]  # [B, str]
        system_prompts = prompt_pack["system_prompts"]  # [B, str] | None

        # state + history_actions (推理时由 eval 端提供)
        state = [example["state"] for example in examples] if "state" in examples[0] else None
        history_actions = [example["history_actions"] for example in examples] if "history_actions" in examples[0] else None

        train_obs_image_size = getattr(self.config.datasets.vla_data, "image_size", None)
        if train_obs_image_size:
            batch_images = resize_images(batch_images, target_size=train_obs_image_size)

        # step 0: add special action token to instruction
        action_tokens = self.action_token* self.chunk_len #can't add " " between two tokens, otherwise will be tokenized to multiple tokens
        prompt_suffix = f" Please predict the next {self.chunk_len} robot actions: <action>{action_tokens}<action>."
        instructions = [instruction + prompt_suffix for instruction in instructions]

        # Step 1: QWenVL input format
        qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(
            images=batch_images,
            instructions=instructions,
            system_prompts=system_prompts,
        )
        with _cuda_autocast(torch.bfloat16):
            qwenvl_outputs = self.qwen_vl_interface(
                **qwen_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            last_hidden = qwenvl_outputs.hidden_states[-1]   # [B, L, H]

        # Step 4: Action Expert Forward
        with _cuda_autocast(torch.bfloat16):
            input_ids = qwen_inputs.get("input_ids", None)
            action_queries = self._gather_action_token_embeddings(last_hidden, input_ids, action_token_id=self.action_token_id)  # [B, chunk_len, H]

            # State + History additive conditioning
            if self.state_history_encoder is not None and state is not None:
                enc_dtype = self.state_history_encoder.encoder[0].weight.dtype
                state_t = torch.tensor(
                    np.array(state), device=action_queries.device, dtype=enc_dtype,
                ) if not isinstance(state[0], torch.Tensor) else torch.stack(state).to(action_queries.device, dtype=enc_dtype)
                history_t = None
                if history_actions is not None:
                    history_t = torch.tensor(
                        np.array(history_actions), device=action_queries.device, dtype=enc_dtype,
                    ) if not isinstance(history_actions[0], torch.Tensor) else torch.stack(history_actions).to(action_queries.device, dtype=enc_dtype)
                cond = self.state_history_encoder(state_t, history_t)  # [B, H]
                cond = cond.to(dtype=action_queries.dtype)
                action_queries = action_queries + cond.unsqueeze(1)

            head_dtype = next(self.action_model.parameters()).dtype
            if action_queries.dtype != head_dtype:
                action_queries = action_queries.to(dtype=head_dtype)
            pred_output = self.action_model.predict_action(action_queries)

            if self.use_dual_head and isinstance(pred_output, dict):
                pred_actions = pred_output['combined']  # [B, chunk_len, 12]
            else:
                pred_actions = pred_output  # [B, chunk_len, action_dim]

        normalized_actions = pred_actions.detach().cpu().numpy()
        return {"normalized_actions": normalized_actions}

    def _gather_action_token_embeddings(
        self,
        last_hidden: torch.Tensor,   # [B, L, H]
        input_ids: torch.Tensor,     # [B, L]
        action_token_id=None,        # 可为 int 或 List[int]
    ) -> torch.Tensor:
        """
        向量化批量提取动作 token embedding:
          - 不再逐样本 for 循环
          - 取每个样本里最靠后的 chunk_len 个动作占位 token
        Args:
            last_hidden: [B, L, H]
            input_ids:   [B, L]
            action_token_id: int 或 List[int]
        Returns:
            action_queries: [B, chunk_len, H]
        """
        if action_token_id is None:
            raise ValueError("action_token_id 不能为空")

        device = input_ids.device
        B, L, H = last_hidden.shape

        # 支持多 id（如多个变体）
        if isinstance(action_token_id, (list, tuple, set)):
            id_list = torch.tensor(list(action_token_id), device=device, dtype=input_ids.dtype)
            # torch.isin 需要 PyTorch >=1.10
            mask = torch.isin(input_ids, id_list)
        else:
            mask = (input_ids == action_token_id)  # [B, L]

        counts = mask.sum(dim=1)  # [B]
        if (counts < self.chunk_len).any():
            insufficient = (counts < self.chunk_len).nonzero(as_tuple=False).flatten().tolist()
            raise RuntimeError(
                f"以下样本动作 token 数量不足 {self.chunk_len}: {insufficient} | counts={counts.tolist()}"
            )

        # 位置索引
        idx = torch.arange(L, device=device).unsqueeze(0).expand(B, L)  # [B, L]
        masked_pos = torch.where(mask, idx, torch.full_like(idx, -1))   # 非动作位置置 -1

        # 取最后 chunk_len 个（索引大的在序列靠后）
        # 注意: 已确保数量足够，不会出现 -1 被错误选中的问题
        topk_pos = masked_pos.topk(k=self.chunk_len, dim=-1).values     # [B, chunk_len] 未排序
        # 时间顺序排序
        selected_pos = topk_pos.sort(dim=-1).values                     # [B, chunk_len]

        # Gather
        expanded_index = selected_pos.unsqueeze(-1).expand(-1, -1, H)   # [B, chunk_len, H]
        action_queries = last_hidden.gather(dim=1, index=expanded_index)  # [B, chunk_len, H]
        return action_queries


if __name__ == "__main__":
    from omegaconf import OmegaConf
    import debugpy
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_yaml", type=str, default="./starVLA/config/training/starvla_cotrain_oxe.yaml", help="Path to YAML config")
    args, clipargs = parser.parse_known_args()

    debugpy.listen(("0.0.0.0", 10092))
    print("🔍 Rank 0 waiting for debugger attach on port 10092...")
    debugpy.wait_for_client()

    cfg = OmegaConf.load(args.config_yaml)
    cfg.framework.action_model.action_hidden_dim = 2048

    cfg.framework.qwenvl.base_vlm = "./playground/Pretrained_models/Florence-2-large"
    

    # try get model
    model = Qwenvl_OFT(cfg)
    print(model)

    # fake sample 
    image = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
    # Create a sample
    sample = {
        "action": np.random.uniform(-1, 1, size=(16, 7)).astype(np.float16), # action_chunk, action_dim
        "image": [image], # two views
        "lang": "This is a fake instruction for testing.",
        # "state" : np.random.uniform(-1, 1, size=(1, 7)).astype(np.float16), # chunk, state_dim
    }

    sample2 = {
        "action": np.random.uniform(-1, 1, size=(16, 7)).astype(np.float16), # action_chunk, action_dim
        "image": [image], # two views
        "lang": "For testing.",
        # "state" : np.random.uniform(-1, 1, size=(1, 7)).astype(np.float16), # chunk, state_dim
    }

    batch  = [sample, sample2]  # batch size 2
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    forward_output = model(batch)
    action_loss = forward_output['action_loss']
    print(f"Action Loss: {action_loss.item()}")

    # test predict action
    predict_output = model.predict_action(batch_images=[batch[0]["image"]], instructions=[batch[0]["lang"]])
    normalized_actions = predict_output['normalized_actions']
    print(f"Unnormalized Action: {normalized_actions}")


    # try forward model
    # can be fake sample， but here get from dataloader for simpler
    from starVLA.dataloader.lerobot_datasets import get_vla_dataset, collate_fn

    vla_dataset_cfg = cfg.datasets.vla_data
    dataset = get_vla_dataset(data_cfg=vla_dataset_cfg)

    from torch.utils.data import DataLoader

    train_dataloader = DataLoader(
        dataset,
        batch_size=2,
        num_workers=1,  # For Debug
        collate_fn=collate_fn,
    )
    # zhe
    for batch in tqdm(train_dataloader, desc="Processing Batches"):
        batch
        break

    # try get model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model(batch)
    pass
    action = model.predict_action(batch)

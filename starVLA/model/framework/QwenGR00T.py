# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by [Junqiu YU / Fudan University] in [2025]. 
# Design and Merged by [Jinhui YE / HKUST University] in [2025].
"""
Qwen-GR00T Framework / Qwen-GR00T 框架
A lightweight implementation that Qwen-VL + Flow-matching head to directly predict continuous actions.
Flow-matching header is copyright from GR00T N1.5.

核心VLA模型框架: 将Qwen2.5-VL视觉语言模型与Flow-Matching(DiT扩散)动作头相结合,
实现从图像+自然语言指令到连续动作序列的端到端预测。

数据流概览 / Data Flow Overview:
  forward() 训练流程:
    图像+指令 --> QwenVL编码 --> 隐藏状态 [B, L, H]
    --> 重复扩增(repeated_diffusion_steps) --> [B*R, L, H]
    动作标签裁剪 --> [B, chunk_len, action_dim] --> 重复 --> [B*R, chunk_len, action_dim]
    --> FlowMatchingActionHead --> action_loss (标量)

  predict_action() 推理流程:
    图像+指令 --> QwenVL编码 --> 隐藏状态 [B, L, H]
    --> FlowMatchingActionHead.predict_action --> pred_actions [B, chunk_len, action_dim]
    --> numpy 输出
"""
import sys
from pathlib import Path

# Add workspace root to Python path if not already there
_workspace_root = Path(__file__).parent.parent.parent.parent
if str(_workspace_root) not in sys.path:
    sys.path.insert(0, str(_workspace_root))

from typing import List
from tqdm import tqdm
from typing import List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image



from starVLA.training.trainer_utils import initialize_overwatch
from deployment.model_server.tools.image_tools import to_pil_preserve

logger = initialize_overwatch(__name__)

# HuggingFace Default / LLaMa-2 IGNORE_INDEX (for labels)
IGNORE_INDEX = -100

from starVLA.model.framework.base_framework import baseframework
from starVLA.model.modules.vlm import get_vlm_model
from starVLA.model.modules.action_model.GR00T_ActionHeader import get_action_model, FlowmatchingActionHead
from starVLA.model.modules.action_model.DualActionHead import DualActionHeadFlowMatching
from starVLA.training.trainer_utils.trainer_tools import resize_images
from starVLA.model.tools import FRAMEWORK_REGISTRY
from starVLA.utils.vla_prompt_builder import UAVPromptBuilder


@FRAMEWORK_REGISTRY.register("QwenGR00T")
class Qwen_GR00T(baseframework):
    """
    Multimodal vision-language-action model.
    多模态视觉-语言-动作模型。

    Components / 组件:
      - Qwen2.5 VL interface for fused language/vision token embeddings
        Qwen2.5 VL接口: 融合语言/视觉token嵌入
      - Layer-wise QFormer for multi-layer feature aggregation
        层级QFormer: 多层特征聚合
      - DINO encoder for dense multi-view spatial tokens
        DINO编码器: 稠密多视角空间token
      - DiT diffusion head for future action sequence modeling
        DiT扩散头: 未来动作序列建模(Flow-Matching)

    Focus: Predict future continuous actions conditioned on images + instruction.
    核心目标: 基于图像+自然语言指令, 预测未来连续动作序列。

    关键张量形状 / Key Tensor Shapes:
      - 图像输入 batch_images: [B, [PIL Images]] — B个样本, 每个包含一组PIL图像
      - 文本指令 instructions: [B, str] — B个文本指令字符串
      - 动作标签 actions: [B, T_full, action_dim] — B个完整动作序列
      - 当前状态 state: [B, 1, state_dim] — B个当前状态向量
      - VLM隐藏状态 last_hidden: [B, L, H] — L=序列长度(图像token+文本token), H=隐藏维度(如1536)
      - 裁剪后动作 actions_target: [B, chunk_len, action_dim] — chunk_len = past_window + 1 + future_window
      - 扩散重复后 actions_target_repeated: [B*R, chunk_len, action_dim] — R=repeated_diffusion_steps
      - 扩散重复后 last_hidden_repeated: [B*R, L, H]
      - 输出 action_loss: 标量(scalar) — 训练时的Flow-Matching损失
      - 输出 normalized_actions: [B, chunk_len, action_dim] — 推理时的预测动作序列(numpy)
    """

    def __init__(
        self,
        config: Optional[dict] = None,
        **kwargs,
    ) -> None:
        """
        Construct all submodules and cache key configuration values.
        构建所有子模块并缓存关键配置值。

        Args:
            config: Hierarchical configuration (OmegaConf/dict) containing framework + trainer sections.
                    层级配置(OmegaConf/dict), 包含framework和trainer等配置段。
            **kwargs: Reserved for future overrides (unused).
                      保留参数, 供未来扩展使用(当前未使用)。
        """
        super().__init__()
        self.config = config

        # --- 子模块1: QwenVL视觉语言模型 ---
        # 负责将图像和文本指令编码为融合的token嵌入
        # 输出隐藏维度 H = qwen_vl_interface.model.config.hidden_size (例如1536)
        self.qwen_vl_interface = get_vlm_model(config=self.config)

        # 对齐维度: 将DiT扩散模型的交叉注意力维度设置为QwenVL的隐藏层维度H
        # 确保FlowMatching动作头能正确接收VLM的隐藏状态作为条件输入
        # align dims --> we should put them to config or no?
        # Only set cross_attention_dim if diffusion_model_cfg exists
        if hasattr(self.config.framework.action_model, 'diffusion_model_cfg'):
            self.config.framework.action_model.diffusion_model_cfg.cross_attention_dim = self.qwen_vl_interface.model.config.hidden_size

        # --- 子模块2: FlowMatching动作头(DiT扩散模型) ---
        # 基于Flow-Matching的动作预测头, 接收VLM隐藏状态作为条件,
        # 通过扩散过程生成连续动作序列 [B, chunk_len, action_dim]

        # Check if we should use dual action head for PWVA mode
        output_mode = config.loss.get("output_mode", "PWVA")
        self.use_dual_head = (output_mode == "PWVA")

        if self.use_dual_head:
            # Use dual action head: separate PW and VA heads
            self.action_model = DualActionHeadFlowMatching(
                config=self.config,
                pw_dim=6,  # Position + Orientation
                va_dim=6,  # Velocity + Acceleration
            )
        else:
            # Use single action head
            self.action_model: FlowmatchingActionHead = get_action_model(config=self.config)

        # --- 动作窗口配置 ---
        # future_action_window_size: 未来动作窗口大小(预测未来多少步)
        self.future_action_window_size = config.framework.action_model.future_action_window_size
        # past_action_window_size: 过去动作窗口大小(包含多少历史步)
        self.past_action_window_size = config.framework.action_model.past_action_window_size
        # 统一训练/推理目标长度：优先使用 action_horizon，避免旧式 future+1 语义歧义
        self.target_horizon = int(
            getattr(config.framework.action_model, "action_horizon",
                    self.past_action_window_size + 1 + self.future_action_window_size)
        )
        self.chunk_len = self.target_horizon
        self.prompt_builder = UAVPromptBuilder(config)
        

    def forward(
        self,
        examples: List[dict] = None,
        **kwargs,
    ) -> Tuple:
        """
        训练前向传播: 图像+指令 -> VLM编码 -> 扩散训练 -> action_loss
        Training forward pass: images + instructions -> VLM encoding -> diffusion training -> action_loss

        数据流与张量形状变换 / Data flow and tensor shape transformations:
          输入解包:
            batch_images:  [B, [PIL Images]] — B个样本, 每个样本包含若干PIL图像(可多视角)
            instructions:  [B, str]          — B个自然语言指令字符串
            actions:       [B, T_full, action_dim] — B个完整轨迹动作序列(T_full为原始序列长度)
            state:         [B, 1, state_dim] — B个当前状态向量(可选, 若样本中无"state"键则为None)

          Step 1 — QwenVL编码:
            qwen_inputs: tokenizer处理后的输入(input_ids, attention_mask, pixel_values等)
            qwenvl_outputs.hidden_states[-1] -> last_hidden: [B, L, H]
              其中 L = 序列长度(包含图像token + 文本token, 由tokenizer自动计算)
              其中 H = QwenVL隐藏层维度(如Qwen2.5-VL-3B为2048, 7B为3584)

          Step 2 — 动作目标裁剪:
            从完整动作序列的末尾裁剪出chunk_len步作为训练目标
            actions: [B, T_full, action_dim] -> actions_target: [B, chunk_len, action_dim]
              其中 chunk_len = future_action_window_size + 1 (例如15+1=16)

          Step 3 — 重复扩增(用于扩散训练):
            为提高Flow-Matching训练效率, 将同一批样本沿batch维度重复R次
            (每次重复使用不同的随机噪声时间步, 相当于对同一条件做R次扩散采样)
            actions_target:  [B, chunk_len, action_dim]  -> [B*R, chunk_len, action_dim]
            last_hidden:     [B, L, H]                   -> [B*R, L, H]
            state (如有):    [B, 1, state_dim]            -> [B*R, 1, state_dim]
              其中 R = repeated_diffusion_steps (默认4)

          Step 4 — FlowMatching动作头计算损失:
            action_model(last_hidden_repeated, actions_target_repeated, state_repeated)
            -> action_loss: 标量(scalar), Flow-Matching的速度场回归损失

        Args:
            examples: 样本列表, 每个样本为dict, 包含"image", "lang", "action", 可选"state"键
            **kwargs: 保留参数

        Returns:
            dict: {"action_loss": action_loss} — action_loss为标量张量
        """
        # ========== 输入解包 / Unpack inputs ==========
        # batch_images: Python列表, 长度B, 每个元素是一组PIL图像(可能是单视角或多视角)
        batch_images = [example["image"] for example in examples]  #  [B，[PLT]]
        prompt_pack = self.prompt_builder.build_batch_prompts(examples)
        instructions = prompt_pack["instructions"]  # [B, str]
        system_prompts = prompt_pack["system_prompts"]  # [B, str] | None
        # actions: Python列表, 长度B, 每个元素是numpy数组 [T_full, action_dim]
        # T_full是完整轨迹长度(如16或更长), action_dim是动作维度(如7=xyz+rpy+gripper, 或9=PVA)
        actions = [example["action"] for example in examples]  # label [B， len, 7]

        # state: 可选的当前状态, Python列表, 长度B, 每个元素是numpy数组 [1, state_dim]
        # 若样本中不包含"state"键, 则state为None
        state = [example["state"] for example in examples] if "state" in examples[0] else None  # [B, 1, state_dim]

        # history_actions: 可选的历史动作, [B, K, action_dim], K=history_window
        history_actions = [example["history_actions"] for example in examples] if "history_actions" in examples[0] else None

        # ========== Step 1: QwenVL视觉语言编码 / VLM Encoding ==========
        qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(
            images=batch_images,
            instructions=instructions,
            system_prompts=system_prompts,
        )

        with torch.autocast("cuda", dtype=torch.bfloat16):
            qwenvl_outputs = self.qwen_vl_interface(
                **qwen_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            # 提取最后一层hidden state
            last_hidden = qwenvl_outputs.hidden_states[-1]  # [B, L, H]

        # ========== Step 2-4: 动作目标裁剪 + 重复扩增 + Flow-Matching损失计算 ==========
        # 切换到float32精度进行动作头的计算, 确保扩散过程的数值稳定性
        with torch.autocast("cuda", dtype=torch.float32):
            # --- Step 2: 动作标签转换与裁剪 ---
            # 将Python列表的numpy数组转换为PyTorch张量, 并移到与VLM输出相同的设备上
            # actions: list of [T_full, action_dim] -> tensor [B, T_full, action_dim]
            actions = torch.tensor(
                np.array(actions), device=last_hidden.device, dtype=last_hidden.dtype
            )  # [B, T_full, action_dim]
            # 明确使用 action_horizon 作为未来监督长度（例如 16 步）。
            if actions.shape[1] < self.target_horizon:
                raise ValueError(
                    f"actions length {actions.shape[1]} < target_horizon {self.target_horizon}; "
                    "please align dataset horizon with model action_horizon."
                )
            actions_target = actions[:, -self.target_horizon:, :]  # [B, H, D], H=target_horizon

            # --- Step 3: 重复扩增(用于提高扩散训练效率) ---
            # repeated_diffusion_steps (R): 每个样本在一次前向中重复R次扩散训练
            # 每次重复会采样不同的随机噪声时间步t, 相当于同一个VLM条件下做R次独立的扩散训练
            # 这样做可以在不增加VLM前向计算量的情况下, 增加扩散头的训练次数
            repeated_diffusion_steps = (
                self.config.trainer.get("repeated_diffusion_steps", 4) if self.config and self.config.trainer else 4
            )
            # 沿batch维度(dim=0)重复R次:
            # actions_target: [B, chunk_len, action_dim] -> [B*R, chunk_len, action_dim]
            # 例如: B=2, R=4 -> [8, chunk_len, action_dim]
            actions_target_repeated = actions_target.repeat(repeated_diffusion_steps, 1, 1)
            # last_hidden: [B, L, H] -> [B*R, L, H]
            # 例如: B=2, R=4 -> [8, L, H]
            last_hidden_repeated = last_hidden.repeat(repeated_diffusion_steps, 1, 1)

            # state同样需要重复(如果存在的话)
            state_repeated = None
            if state is not None:
                state = torch.tensor(
                    np.array(state), device=last_hidden.device, dtype=last_hidden.dtype
                )  # [B, 1, state_dim]
                # 将 history_actions 拼接到 state 形成多 token 条件: [B,1,D]+[B,K,D]→[B,K+1,D]
                if history_actions is not None:
                    history = torch.tensor(
                        np.array(history_actions), device=last_hidden.device, dtype=last_hidden.dtype
                    )  # [B, K, action_dim]
                    state = torch.cat([state, history], dim=1)  # [B, K+1, D]
                state_repeated = state.repeat(repeated_diffusion_steps, 1, 1)

            # action_mask: [B, H] → crop + repeat → [B*R, chunk_len]
            action_mask = kwargs.get('action_mask', None)
            action_mask_repeated = None
            if action_mask is not None:
                if isinstance(action_mask, torch.Tensor):
                    action_mask = action_mask.to(last_hidden.device)
                else:
                    action_mask = torch.tensor(action_mask, device=last_hidden.device, dtype=torch.float32)
                action_mask = action_mask[:, -actions_target.shape[1]:]
                action_mask_repeated = action_mask.repeat(repeated_diffusion_steps, 1)

            # --- Step 4: FlowMatching动作头前向计算 ---
            # 从配置构建分量权重: PWVA 12D → [(0:3, w_pos), (3:6, w_att), (6:9, w_vel), (9:12, w_acc)]
            component_weights = None
            if self.config and hasattr(self.config, 'loss'):
                loss_cfg = self.config.loss
                action_dim = self.config.framework.action_model.action_dim
                if action_dim >= 12:
                    component_weights = [
                        ((0, 3), getattr(loss_cfg, 'w_pos', 1.0)),
                        ((3, 6), getattr(loss_cfg, 'w_att', 0.5)),
                        ((6, 9), getattr(loss_cfg, 'w_vel', 0.5)),
                        ((9, 12), getattr(loss_cfg, 'w_acc', 0.3)),
                    ]
                elif action_dim >= 9:
                    component_weights = [
                        ((0, 3), getattr(loss_cfg, 'w_pos', 1.0)),
                        ((3, 6), getattr(loss_cfg, 'w_vel', 0.5)),
                        ((6, 9), getattr(loss_cfg, 'w_acc', 0.3)),
                    ]
                elif action_dim >= 6:
                    component_weights = [
                        ((0, 3), getattr(loss_cfg, 'w_pos', 1.0)),
                        ((3, 6), getattr(loss_cfg, 'w_att', 0.5)),
                    ]

            action_output = self.action_model(
                last_hidden_repeated, actions_target_repeated, state_repeated,
                action_mask=action_mask_repeated,
                component_weights=component_weights,
            )

            if isinstance(action_output, dict):
                # Keep granular flow-matching losses for richer logging (jsonl/wandb).
                result = dict(action_output)
                if "action_loss" not in result:
                    if "total_loss" in result:
                        result["action_loss"] = result["total_loss"]
                    else:
                        result["action_loss"] = torch.tensor(
                            0.0, device=last_hidden.device, dtype=last_hidden.dtype
                        )
                if action_mask_repeated is not None and "mask_valid_ratio" not in result:
                    result["mask_valid_ratio"] = action_mask_repeated.float().mean()
                return result

            action_loss = action_output

        return {"action_loss": action_loss}

    @torch.inference_mode()
    def predict_action(
        self,
        examples: List[dict],
        **kwargs: str,
    ) -> np.ndarray:
        """
        推理时的动作预测: 图像+指令 -> VLM编码 -> 扩散采样 -> 预测动作序列
        Inference action prediction: images + instructions -> VLM encoding -> diffusion sampling -> predicted actions

        数据流与张量形状变换 / Data flow and tensor shape transformations:
          输入解包:
            examples: 单个dict或dict列表, 每个包含"image", "lang", 可选"state"
            batch_images:  [B, [PIL Images]] — B个样本的图像(经to_pil_preserve确保为PIL格式)
            instructions:  [B, str]          — B个自然语言指令
            state:         [B, 1, state_dim] — B个当前状态(可选)

          Step 1 — 图像预处理:
            若配置了train_obs_image_size, 则将图像resize到训练时的分辨率
            确保推理时的图像尺寸与训练时一致

          Step 2 — QwenVL编码:
            qwen_inputs -> qwenvl_outputs.hidden_states[-1] -> last_hidden: [B, L, H]
              L = 序列长度(图像token + 文本token)
              H = 隐藏层维度(如1536/2048/3584, 取决于模型规模)

          Step 3 — 状态转换:
            state: list of numpy [1, state_dim] -> tensor [B, 1, state_dim] (移到GPU)
            若无state则保持None

          Step 4 — FlowMatching动作头推理(扩散采样):
            action_model.predict_action(last_hidden, state)
            内部过程: 从纯噪声 x_0 ~ N(0,1) 出发, 通过ODE求解器(如Euler)
            沿时间步 t: 0->1 逐步去噪, 最终得到预测动作序列
            -> pred_actions: [B, chunk_len, action_dim]

          Step 5 — 输出转换:
            pred_actions: [B, chunk_len, action_dim] (GPU tensor)
            -> detach + cpu + numpy
            -> normalized_actions: [B, chunk_len, action_dim] (numpy数组)

        Args:
            examples: 单个样本dict或样本dict列表, 每个包含:
                      "image": PIL图像或可转换为PIL的图像
                      "lang": 自然语言指令字符串
                      "state": (可选) numpy数组 [1, state_dim]
            **kwargs: 保留参数

        Returns:
            dict: {"normalized_actions": numpy数组, 形状 [B, chunk_len, action_dim]}
                  归一化的预测动作序列, 需要后续反归一化才能用于实际控制

        Steps:
          1. Resize images to training resolution (if specified)
          2. Encode with QwenVL (hidden states retained)
          6. Return normalized action trajectory
        """
        # 兼容单样本输入: 若传入单个dict, 包装为列表
        if type(examples) is not list:
            examples = [examples]

        # ========== 输入解包 / Unpack inputs ==========
        # batch_images: [B, [PIL Images]] — 使用to_pil_preserve确保各种图像格式(tensor/numpy/PIL)统一转为PIL
        batch_images = [to_pil_preserve(example["image"]) for example in examples]  #  [B，[PLT]]
        prompt_pack = self.prompt_builder.build_batch_prompts(examples)
        instructions = prompt_pack["instructions"]  # [B, str]
        system_prompts = prompt_pack["system_prompts"]  # [B, str] | None

        # state: [B, 1, state_dim] 或 None — 当前状态向量(可选)
        state = [example["state"] for example in examples] if "state" in examples[0] else None  # [B, 1, state_dim]

        # history_actions: [B, K, action_dim] 或 None — 历史动作(可选)
        history_actions = [example["history_actions"] for example in examples] if "history_actions" in examples[0] else None

        # ========== Step 1: 图像尺寸对齐 / Image size alignment ==========
        # 推理时需要将图像resize到与训练时相同的分辨率, 避免尺寸不匹配导致的性能下降
        train_obs_image_size = getattr(self.config.datasets.vla_data, "image_size", None)
        if train_obs_image_size:
            batch_images = resize_images(batch_images, target_size=train_obs_image_size)

        # ========== Step 2: QwenVL视觉语言编码 / VLM Encoding ==========
        # 构造QwenVL输入(tokenize文本 + 预处理图像)
        qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(
            images=batch_images,
            instructions=instructions,
            system_prompts=system_prompts,
        )
        # 使用bfloat16混合精度进行VLM前向, 节省显存(推理时同样适用)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            qwenvl_outputs = self.qwen_vl_interface(
                **qwen_inputs,
                output_attentions=False,
                output_hidden_states=True,  # 需要获取隐藏状态
                return_dict=True,
            )

            # 取最后一层隐藏状态, 包含图像和文本的融合表征
            # last_hidden: [B, L, H]
            #   B = batch size
            #   L = 序列长度(图像token数 + 文本token数)
            #   H = 隐藏维度(如Qwen2.5-VL-3B为2048)
            last_hidden = qwenvl_outputs.hidden_states[-1]   # [B, L, H]

        # ========== Step 3: 状态张量转换 / State tensor conversion ==========
        # 将numpy状态转换为PyTorch张量, 移到与VLM输出相同的设备和数据类型
        # state: list of numpy [1, state_dim] or list of tensors -> tensor [B, 1, state_dim]
        if state is not None:
            # Handle both list of tensors (from model_inference.py) and list of numpy arrays
            if isinstance(state, list):
                # Check if elements are tensors or numpy arrays
                if len(state) > 0 and isinstance(state[0], torch.Tensor):
                    # List of CUDA tensors - stack them
                    state = torch.stack(state).to(last_hidden.device, dtype=last_hidden.dtype)
                else:
                    # List of numpy arrays - convert to tensor
                    state = torch.from_numpy(np.array(state)).to(last_hidden.device, dtype=last_hidden.dtype)
            elif isinstance(state, torch.Tensor):
                # Already a tensor - just move to device
                state = state.to(last_hidden.device, dtype=last_hidden.dtype)
            else:
                # Single numpy array - convert to tensor
                state = torch.from_numpy(np.array(state)).to(last_hidden.device, dtype=last_hidden.dtype)
        else:
            state = None

        # 将 history_actions 拼接到 state: [B,1,D]+[B,K,D] → [B,K+1,D]
        if state is not None and history_actions is not None:
            if isinstance(history_actions, list):
                if len(history_actions) > 0 and isinstance(history_actions[0], torch.Tensor):
                    history = torch.stack(history_actions).to(state.device, dtype=state.dtype)
                else:
                    history = torch.from_numpy(np.array(history_actions)).to(state.device, dtype=state.dtype)
            elif isinstance(history_actions, torch.Tensor):
                history = history_actions.to(state.device, dtype=state.dtype)
            else:
                history = torch.from_numpy(np.array(history_actions)).to(state.device, dtype=state.dtype)
            state = torch.cat([state, history], dim=1)  # [B, K+1, D]

        # ========== Step 4: FlowMatching动作头推理(扩散采样) / Diffusion sampling ==========
        # 切换到float32精度, 确保扩散采样过程的数值稳定性
        with torch.autocast("cuda", dtype=torch.float32):
            # 调用动作模型的推理接口(与训练时的forward不同)
            # 内部执行扩散采样过程:
            #   1. 初始化纯噪声: x_0 ~ N(0, I), 形状 [B, chunk_len, action_dim]
            #   2. 通过ODE求解器(Euler/RK4)从 t=0 积分到 t=1:
            #      for t in linspace(0, 1, num_steps):
            #        v = DiT(x_t, t, last_hidden, state)  # 预测速度场
            #        x_{t+dt} = x_t + v * dt              # Euler步进
            #   3. x_1 即为预测的动作序列
            # pred_actions: [B, chunk_len, action_dim]
            #   chunk_len = past_window + 1 + future_window (例如16)
            #   action_dim = 动作维度(如7=xyz+rpy+gripper, 或9=PVA)
            #   或 dict (dual head mode): {'pw', 'va', 'combined'}
            pred_output = self.action_model.predict_action(last_hidden, state)

            # Handle dual head output format
            if self.use_dual_head and isinstance(pred_output, dict):
                # Dual head mode: use combined output
                pred_actions = pred_output['combined']  # [B, chunk_len, 12]
            else:
                # Single head mode: pred_output is already the actions tensor
                pred_actions = pred_output  # [B, chunk_len, action_dim]

        # ========== Step 5: 输出转换 / Output conversion ==========
        # 将GPU上的张量转换为CPU上的numpy数组, 供下游控制器使用
        # detach(): 切断梯度计算图(虽然在inference_mode下已无梯度, 但保持良好习惯)
        # cpu(): 从GPU移到CPU
        # numpy(): 转换为numpy数组
        # normalized_actions: [B, chunk_len, action_dim] (numpy数组)
        # 注意: 输出是归一化空间中的动作, 需要后续通过反归一化(denormalize)转换为实际物理量
        normalized_actions = pred_actions.detach().cpu().numpy()
        return {"normalized_actions": normalized_actions}



if __name__ == "__main__":
    from omegaconf import OmegaConf
    import debugpy
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_yaml", type=str, default="./examples/Robotwin/train_files/starvla_cotrain_robotwin.yaml", help="Path to YAML config")
    args, clipargs = parser.parse_known_args()

    debugpy.listen(("0.0.0.0", 10092))
    print("🔍 Rank 0 waiting for debugger attach on port 10092...")
    debugpy.wait_for_client()
    args.config_yaml = "examples/MultiRobot/train_files/starvla_cotrain_multiRobot.yaml"
    cfg = OmegaConf.load(args.config_yaml)
    # try get model
    # cfg.framework.action_model.action_hidden_dim = 2048

    # cfg.framework.qwenvl.base_vlm = "./playground/Pretrained_models/Florence-2-large"
    

    model: Qwen_GR00T = Qwen_GR00T(cfg)
    print(model)



    # fake sample 
    image = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
    # Create a sample
    sample = {
        "action": np.random.uniform(-1, 1, size=(16, 7)).astype(np.float16), # action_chunk, action_dim
        "image": [image], # three views
        "lang": "Put all the toys in the child's room - the three board games (two on the bed and one on the table), the two jigsaw puzzles on the table, and the tennis ball on the table - inside the toy box on the table in the child's room.",
        # "state" : np.random.uniform(-1, 1, size=(1, 7)).astype(np.float16), # chunk, state_dim
    }
    sample2 = {
        "action": np.random.uniform(-1, 1, size=(16, 7)).astype(np.float16), # action_chunk, action_dim
        "image": [image], # three views
        "lang": "Put all the toys in the child's room - the three board games (two on the bed and one on the table), the two jigsaw puzzles on the table, and the tennis ball on the table - inside the toy box on the table in the child's room.",
        # "state" : np.random.uniform(-1, 1, size=(1, 7)).astype(np.float16), # chunk, state_dim
    }

    batch  = [sample, sample2]  # batch size 2
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    forward_output = model(batch)
    action_loss = forward_output['action_loss']
    print(f"Action Loss: {action_loss.item()}")

    # test predict action
    predict_output = model.predict_action(examples=[sample]) #, state=[batch[0]["state"]]
    normalized_actions = predict_output['normalized_actions']
    print(f"Unnormalized Action: {normalized_actions}")

    # # Advance: try forward model with dataloader
    # # can be fake sample， but here get from dataloader for simpler
    vla_dataset_cfg = cfg.datasets.vla_data
    from torch.utils.data import DataLoader
    from starVLA.dataloader.lerobot_datasets import get_vla_dataset, collate_fn
    cfg.datasets.vla_data.include_state = "False"
    dataset = get_vla_dataset(data_cfg=vla_dataset_cfg)

    train_dataloader = DataLoader(
        dataset,
        batch_size=2,
        num_workers=1,  # For Debug
        collate_fn=collate_fn,
    )
    # forward model with dataloader
    for batch in tqdm(train_dataloader, desc="Processing Batches"):
        # try get model
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        model(batch)
        # break

    action = model.predict_action(examples=batch)
    print("Finished")

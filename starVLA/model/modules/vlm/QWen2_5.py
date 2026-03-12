# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by [Jinhui YE / HKUST University] in [2025].

"""
Qwen2.5-VL 视觉语言模型接口封装

Lightweight wrapper around Qwen2.5-VL (Qwen2_5_VLForConditionalGeneration).

本模块封装了 Qwen2.5-VL 多模态大模型, 提供统一的前向推理和输入构建接口。
作为 VLA 框架 (如 Qwen_GR00T) 的视觉语言理解骨干网络。

主要功能 / Main Features:
    - _QWen_VL_Interface: 封装 Qwen2.5-VL 模型加载、前向推理、生成
    - build_qwenvl_inputs(): 将 PIL 图像 + 文本指令构建为模型输入
    - forward(): 前向传播, 输出 hidden_states 供下游 ActionHead 使用

数据流 / Data Flow:
    images: [B, [PIL Images]] + instructions: [B, str]
      → build_qwenvl_inputs() → BatchFeature {input_ids, attention_mask, pixel_values}
      → forward() → CausalLMOutputWithPast (含 hidden_states [B, T, H])
      → 下游 ActionHead (FlowMatching/MLP) 使用 hidden_states 生成动作
"""

# CRITICAL: Set HF_HUB_OFFLINE=1 BEFORE any transformers imports to prevent network access
# This prevents tokenizer's _patch_mistral_regex from calling model_info() which requires network
import os
os.environ['HF_HUB_OFFLINE'] = '1'

import torch
import transformers
from typing import Optional, List
import copy
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from transformers.modeling_outputs import CausalLMOutputWithPast
from typing import Dict, Optional, List
from torch.nn.utils.rnn import pad_sequence
from transformers import BatchFeature

from qwen_vl_utils import process_vision_info


from accelerate.logging import get_logger

logger = get_logger(__name__)

IGNORE_INDEX = -100          # 标签中需要忽略的 token 索引 (不计入损失)
IMAGE_TOKEN_INDEX = 151655   # Qwen 词表中 <image> 特殊 token 的 ID
VIDEO_TOKEN_INDEX = 151656   # Qwen 词表中 <video> 特殊 token 的 ID
DEFAULT_IMAGE_TOKEN = "<image>"
DEFAULT_VIDEO_TOKEN = "<video>"

_ACTION_TOKEN_MIN = 151665 # 动作 token 的最小 ID (用于 OFT 模式的 action tokenization)
_ACTION_TOKEN_MAX = 153712 # 动作 token 的最大 ID, 仅适用于 fast_tokenizer, 详见 starVLA/model/modules/vlm/tools/add_qwen_special_tokens/README.md


import torch.nn as nn


def _ensure_torch_compiler_api() -> None:
    """
    Backward-compat for older torch versions (<2.3) that don't expose
    torch.compiler.is_compiling, required by recent transformers image processors.
    """
    if not hasattr(torch, "compiler"):
        class _CompilerCompat:
            @staticmethod
            def is_compiling() -> bool:
                return False
        torch.compiler = _CompilerCompat()  # type: ignore[attr-defined]
    elif not hasattr(torch.compiler, "is_compiling"):
        torch.compiler.is_compiling = staticmethod(lambda: False)  # type: ignore[attr-defined]


class _QWen_VL_Interface(nn.Module):
    """
    This exists because of the diversity of VLMs, so we encapsulate the changes here.
    Lightweight wrapper around Qwen2.5-VL (Qwen2_5_VLForConditionalGeneration).

    Purpose:
        - Unify interface with other VLM backends (CausalLM-like usage).
        - Centralize preprocessing (tokenization + multimodal packing).
        - Provide consistent forward / generate signatures.

    Notes:
        - Keeps original model behavior; does not modify internal architecture.
        - Mixed precision handled via torch.autocast in forward / generate.
        - Adaptation layer can be extended for future multi-modal routing if needed.
    """

    def __init__(self, config: Optional[dict] = None, **kwargs):
        """
        初始化 Qwen2.5-VL 接口封装。加载预训练模型和处理器。

        Initialize the Qwen2.5-VL wrapper.

        初始化流程 / Init Flow:
            1. 从配置中读取模型 ID (如 "Qwen/Qwen2.5-VL-3B-Instruct") 和注意力实现方式
            2. 调用 from_pretrained 加载预训练 Qwen2.5-VL 权重 (自动选择 bfloat16)
            3. 加载 AutoProcessor (分词器 + 视觉处理器), 设置左填充 (left padding)
            4. 设置 hidden_size 和 model_type 属性以兼容 PEFT/LoRA

        Parameters:
            config: 全局配置对象, 需包含 config.framework.qwenvl.base_vlm (模型路径)
            **kwargs: 保留参数, 用于未来扩展

        设置的属性 / Attributes Set:
            self.model: Qwen2_5_VLForConditionalGeneration — 预训练视觉语言模型
            self.processor: AutoProcessor — 分词器 + 图像处理器
            self.config: 模型配置 (指向 model.config, 用于 PEFT 兼容)
            self.training_config: 训练配置 (原始 config 引用)
        """
        super().__init__()

        # 从配置中读取 VLM 模型参数
        qwenvl_config = config.framework.get("qwenvl", {})
        model_id = qwenvl_config.get("base_vlm", "Qwen/Qwen2.5-VL-3B-Instruct")  # 预训练模型路径
        attn_impl = qwenvl_config.get("attn_implementation", "sdpa")  # 注意力实现: sdpa/flash_attention_2

        # 加载预训练 Qwen2.5-VL 模型 (torch_dtype="auto" 自动选择 bfloat16)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id,
            attn_implementation=attn_impl,
            torch_dtype="auto",
            local_files_only=True,  # Use local cache only, no network access
        )
        # 加载处理器 (分词器 + 视觉预处理), 设置左填充以兼容 KV cache 对齐
        # NOTE: Use Qwen2VLProcessor directly instead of AutoProcessor to avoid processor_config.json issue
        # NOTE: HF_HUB_OFFLINE=1 is set at module level to prevent tokenizer network access
        from transformers import Qwen2VLProcessor
        processor = Qwen2VLProcessor.from_pretrained(model_id, local_files_only=True)
        processor.tokenizer.padding_side = "left"  # 左填充: 生成时 KV cache 对齐所必需

        self.model = model
        # 将 hidden_size 从嵌套的 text_config 提升到顶层, 方便下游 ActionHead 读取
        self.model.config.hidden_size = self.model.config.text_config.hidden_size
        # 添加 model_type 属性以确保 PEFT/LoRA 兼容性
        if not hasattr(self.model.config, 'model_type'):
            self.model.config.model_type = "qwen2_vl"
        self.processor = processor
        # 训练配置和模型配置分开存储 — self.config 指向模型配置以兼容 PEFT
        self.training_config = config       # 完整训练配置 (含数据集、损失等设置)
        self.config = self.model.config     # 模型配置 (PEFT 需要通过 self.config 访问)
        _ensure_torch_compiler_api()

        self._ACTION_TOKEN_MIN = _ACTION_TOKEN_MIN  # 动作 token ID 范围下界
        self._ACTION_TOKEN_MAX = _ACTION_TOKEN_MAX  # 动作 token ID 范围上界

    def prepare_inputs_for_generation(self, *args, **kwargs):
        """Forward prepare_inputs_for_generation to the underlying model for PEFT compatibility."""
        return self.model.prepare_inputs_for_generation(*args, **kwargs)

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        image_grid_thw: Optional[torch.FloatTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = False,
        output_hidden_states: Optional[bool] = True,
        return_dict: Optional[bool] = True,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        """
        前向传播 — 委托给底层 Qwen2.5-VL 骨干网络。

        Forward pass delegating to underlying Qwen2.5-VL backbone.

        张量形状 / Tensor Shapes:
            input_ids:       [B, T] — token 序列 (B=batch, T=序列长度)
            attention_mask:  [B, T] — 注意力掩码, 1=参与注意力, 0=被遮蔽
            pixel_values:    视觉特征 (模型特定格式, 经过 processor 预处理)
            labels:          [B, T] — 语言模型训练标签, -100 位置不计入损失
            image_grid_thw:  [N, 3] — 图像分块元数据 (temporal/height/width)
            inputs_embeds:   [B, T, D] — 替代 input_ids 的嵌入输入

        输出 / Output:
            CausalLMOutputWithPast, 包含:
                - logits: [B, T, V] — 词表上的 logit 分布 (V=词表大小)
                - hidden_states: tuple of [B, T, H] — 每层的隐藏状态
                  (output_hidden_states=True 时可用, H=hidden_size)
                - past_key_values: KV cache (用于增量解码)

        注意:
            - 使用 bfloat16 混合精度自动转换
            - output_hidden_states 默认为 True, 下游 ActionHead 需要 hidden_states
            - hidden_states[-1] 即最后一层的输出, 形状 [B, T, H]
        """

        # 使用 bfloat16 混合精度进行前向传播
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = self.model(
                input_ids=input_ids,           # token ID 序列 [B, T]
                attention_mask=attention_mask,  # 注意力掩码 [B, T]
                pixel_values=pixel_values,      # 视觉特征 (preprocessed)
                image_grid_thw=image_grid_thw,  # 图像分块信息
                labels=labels,                  # 语言模型标签 [B, T]
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,  # 必须为 True 以获取 hidden_states
                return_dict=return_dict,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                **kwargs,
            )

        return outputs

    def generate(
        self,
        **kwargs,
    ):
        """
        High-level generation interface (auto-regressive decoding), optionally vision-conditioned.

        Args:
            **kwargs: fully follow raw model.generate() signature.
        Returns:
            GenerateOutput | Model-dependent generation return.
        """
        with torch.autocast("cuda", dtype=torch.float16):
            generation_output = self.model.generate(
                **kwargs,
            )
        return generation_output

    def build_qwenvl_inputs(self, images, instructions, solutions=None, system_prompts=None, **kwargs):
        """
        Construct and tokenize multimodal chat-style inputs for Qwen2.5-VL (batched).

        Overview:
            For each sample i:
                - Takes a list of PIL images: images[i] = [img_0, img_1, ...]
                - Takes a matching instruction string instructions[i]
                - Optionally formats instruction with a chain-of-thought template (CoT_prompt) if present in config.
                - Builds a single-turn chat message containing:
                      [{"role": "user", "content": [
                          {"type": "image", "image": <PIL.Image>}, ...,
                          {"type": "text", "text": <final_prompt>}
                      ]}]
                - Applies processor.apply_chat_template(..., add_generation_prompt=True)
                - Extracts vision inputs via process_vision_info
                - Calls processor(...) to produce a BatchFeature with token + vision tensors.

        Parameters:
            images (List[List[PIL.Image.Image]]):
                Length B. Each element is a (possibly empty) list of PIL images associated with that instruction.
                Supports multi-image inputs (ordered). For video-as-frames, upstream code should decide packaging.
            instructions (List[str]):
                Length B textual prompts or task instructions.
            **kwargs:
                Reserved for future extensions (e.g., system prompts, style controls, additional metadata).

        Config Dependencies:
            self.config.datasets.vla_data.get("CoT_prompt", str):
                If present, each instruction string is injected into the template by replacing "{instruction}".

        Returns:
            BatchFeature (HF):
                Typical keys (moved to self.model.device):
                    input_ids: LongTensor [B, T]
                    attention_mask: LongTensor/Bool [B, T]
                    pixel_values / image_grid / video specifics (model-dependent)
                    (Possibly) token_type_ids or other processor outputs
                The structure aligns with what Qwen2_5_VLForConditionalGeneration.forward expects.

        Shapes / Notes:
            - Sequence length T varies by number of images (special tokens) + prompt length.
            - pixel_values may have internal batching distinct from B if images are flattened; underlying model maps them.
            - The association between images and textual placeholders is preserved by processor ordering.

        Edge Cases:
            - Empty image list per sample is allowed (pure text prompt).
            - Mismatched lengths of images and instructions raise AssertionError.
            - CoT prompt replacement is naive string replace; ensure template contains "{instruction}" placeholder.

        Performance:
            - This path aims for faster inference vs. more granular per-turn assembly.
            - Minor tokenization differences (e.g., whitespace) can affect highly overfitted benchmarks.

        Does Not:
            - Perform augmentation.
            - Cache processed pixel tensors.
            - Handle streaming input.

        """

        # 构建多模态聊天消息: 每个样本一条消息
        messages = []
        assert len(images) == len(instructions), "Images and instructions must have the same length"
        if system_prompts is not None and len(system_prompts) != len(instructions):
            raise ValueError("system_prompts must have the same length as instructions")

        for idx, (imgs, instruction) in enumerate(zip(images, instructions)):
            # 将每张 PIL 图像包装为 {"type": "image", "image": PIL.Image} 格式
            # 如果图像是Tensor，转换回PIL Image
            pil_imgs = []
            for img in imgs:
                if isinstance(img, torch.Tensor):
                    # 转换Tensor到PIL Image
                    import torchvision.transforms.functional as TF
                    pil_imgs.append(TF.to_pil_image(img))
                else:
                    pil_imgs.append(img)
            content = [{"type": "image", "image": img} for img in pil_imgs]

            # 若配置中定义了 CoT (链式思考) 提示模板, 将指令嵌入模板
            if "CoT_prompt" in self.training_config.datasets.vla_data:
                CoT_prompt = self.training_config.datasets.vla_data.get("CoT_prompt", "")
                prompt = CoT_prompt.replace("{instruction}", instruction)
            else:
                prompt = instruction

            # 添加文本提示到消息内容
            content.append({"type": "text", "text": prompt})
            msg = []
            if system_prompts is not None and system_prompts[idx]:
                msg.append({"role": "system", "content": [{"type": "text", "text": str(system_prompts[idx])}]})
            msg.append({"role": "user", "content": content})

            # 若提供了 solutions (OFT 模式), 添加 assistant 回复
            if solutions is not None:
                solution = solutions[len(messages)]
                msg.append({"role": "assistant", "content": [{"type": "text", "text": solution}]})
            messages.append(msg)

        # 应用 chat_template 将消息转换为文本格式 → 分词
        # 流程: JSON messages → chat_template → texts → tokenizer → input_ids
        texts = [self.processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in messages]

        # 从消息中提取视觉输入 (PIL 图像列表)
        image_inputs, video_inputs = process_vision_info(messages)
        # 统一分词 + 视觉处理 → BatchFeature {input_ids: [B, T], attention_mask: [B, T], pixel_values: ...}
        batch_input = self.processor(text=texts, images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt")


        # 若提供了 solutions (OFT 模式), 需要构建标签并遮蔽非动作 token
        if solutions is not None:
            action_token_min = _ACTION_TOKEN_MIN  # 动作 token ID 下界
            action_token_max = _ACTION_TOKEN_MAX  # 动作 token ID 上界
            labels = batch_input['input_ids'].clone()  # 复制 input_ids 作为标签 [B, T]
            # 逐序列查找第一个动作 token, 将其之前的所有 token 标记为 IGNORE_INDEX (-100)
            for i in range(labels.size(0)):
                seq = labels[i]  # 单条序列 [T]
                # 创建动作 token 范围内的掩码
                mask_seq = (seq >= action_token_min) & (seq <= action_token_max)
                nonzero_indices = torch.nonzero(mask_seq, as_tuple=False)
                if nonzero_indices.numel() > 0:
                    first_action_index = nonzero_indices[0].item()
                    # 遮蔽第一个动作 token 之前的所有 token (系统提示、用户输入等)
                    seq[:first_action_index] = IGNORE_INDEX
                else:
                    # 未找到动作 token, 遮蔽整个序列 (不计入损失)
                    seq[:] = IGNORE_INDEX
                    RuntimeWarning (f"action token are on in yout tokenizer, plz see starVLA/model/modules/vlm/tools/add_qwen_special_tokens/README.md.")

            # 同时遮蔽 pad token, 不计入损失
            labels[labels == self.processor.tokenizer.pad_token_id] = -100
            batch_input['labels'] = labels  # 添加标签到 BatchFeature

        # 将所有张量移至模型所在设备 (GPU)
        return batch_input.to(self.model.device)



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
    
    model_id = "./playground/Pretrained_models/Qwen2.5-VL-3B-Instruct"
    cfg.framework.qwenvl.base_vlm = model_id

    model = _QWen_VL_Interface(config=cfg)
    pass

# Copyright 2026 UAV-VLA Amur@BUAA-ColaLAB
# LoRA Integration for Parameter-Efficient Fine-Tuning

"""
LoRA 工具库 — 参数高效微调 (PEFT) 集成

LoRA (Low-Rank Adaptation) utilities for UAV-VLA training.

核心思想 / Core Idea:
    LoRA 通过在预训练权重矩阵旁注入低秩分解矩阵 (A, B) 来实现参数高效微调。
    对于权重矩阵 W ∈ R^{d×k}, LoRA 添加 ΔW = B @ A, 其中 B ∈ R^{d×r}, A ∈ R^{r×k}。
    实际缩放: ΔW_scaled = (alpha / r) * B @ A
    可训练参数量: 2 * d * r (远小于 d * k)

模块功能 / Provides:
    - LoRATrainingConfig: LoRA 超参数配置 (rank, alpha, target_modules 等)
    - apply_lora_to_model(): 将 LoRA 适配器注入 VLM 骨干网络
    - print_trainable_parameters(): 统计可训练参数占比
    - save/load_lora_weights(): LoRA 权重的保存与加载
    - freeze_non_lora_parameters(): 冻结非 LoRA 参数
"""

import torch
import torch.nn as nn
import ast
from typing import Dict, List, Optional, Union, Tuple
from dataclasses import dataclass, field
import logging
from collections.abc import Sequence

logger = logging.getLogger(__name__)

# Check if PEFT is available
try:
    from peft import (
        LoraConfig,
        get_peft_model,
        PeftModel,
        TaskType,
        prepare_model_for_kbit_training,
    )
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False
    logger.warning("PEFT not installed. LoRA training will not be available. "
                   "Install with: pip install peft")


@dataclass
class LoRATrainingConfig:
    """
    LoRA 训练配置。

    LoRA 通过低秩矩阵分解实现参数高效微调, 大幅减少可训练参数量。
    Configuration for LoRA training.
    """
    # LoRA 超参数 / LoRA hyperparameters
    lora_r: int = 16                    # 低秩矩阵的秩 (rank), 控制可训练参数量; r 越大表达能力越强但参数越多
    lora_alpha: int = 32                # 缩放因子, 实际缩放 = alpha/r; 通常设为 2*r
    lora_dropout: float = 0.05          # LoRA 层的 Dropout 率, 防止过拟合

    # Qwen 架构中需要插入 LoRA 的目标模块 / Target modules for Qwen architecture
    target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",  # 注意力层: Query/Key/Value/Output 投影
        "gate_proj", "up_proj", "down_proj",      # MLP 层: 门控/上投影/下投影
    ])

    # 需要完整训练 (不使用 LoRA) 的模块 — 这些模块参数全部可训练
    modules_to_save: List[str] = field(default_factory=lambda: [
        "action_model",      # 动作头始终完整训练 (FlowMatching/MLP ActionHead)
        "projector",         # 投影层始终完整训练 (QFormer 等)
    ])

    # 训练模式选择 / Training mode
    use_lora: bool = True               # 是否启用 LoRA (False = SFT 全参数微调)
    use_8bit: bool = False              # 是否使用 8-bit 量化 (减少显存占用)
    use_4bit: bool = False              # 是否使用 4-bit 量化 (QLoRA)

    # 梯度检查点 — 用时间换显存 / Gradient checkpointing
    gradient_checkpointing: bool = True

    # 偏置训练策略 / Bias training
    bias: str = "none"                  # "none": 不训练偏置; "all": 训练所有偏置; "lora_only": 仅训练 LoRA 层偏置


def get_lora_config(config: LoRATrainingConfig) -> "LoraConfig":
    """
    从 LoRATrainingConfig 创建 PEFT LoraConfig 对象。

    Create PEFT LoraConfig from our configuration.

    Args:
        config: LoRATrainingConfig 实例, 包含 rank/alpha/target_modules 等

    Returns:
        peft.LoraConfig 实例, 可直接传给 get_peft_model()
    """
    if not PEFT_AVAILABLE:
        raise RuntimeError("PEFT is not installed. Install with: pip install peft")

    return LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=config.target_modules,
        modules_to_save=config.modules_to_save,
        bias=config.bias,
        task_type=TaskType.CAUSAL_LM,
    )


def apply_lora_to_model(
    model: nn.Module,
    lora_config: LoRATrainingConfig,
    verbose: bool = True,
) -> nn.Module:
    """
    将 LoRA 适配器注入模型。

    Apply LoRA adapters to model.

    流程 / Flow:
        1. 检查是否启用 LoRA (use_lora=False 时直接返回原模型, 即 SFT 模式)
        2. 若启用量化 (8bit/4bit), 先调用 prepare_model_for_kbit_training 准备量化训练
        3. 从 LoRATrainingConfig 创建 PEFT LoraConfig
        4. 找到 VLM 组件 → 应用 LoRA 适配器 → 替换回模型
           - 优先对 VLM 骨干 (qwen_vl_interface) 单独应用 LoRA
           - 若找不到 VLM 组件, 则对整个模型应用 LoRA
        5. (可选) 打印可训练参数统计

    Args:
        model: 待注入 LoRA 的模型 (如 Qwen_GR00T)
        lora_config: LoRA 配置 (rank, alpha, target_modules 等)
        verbose: 是否打印参数统计信息

    Returns:
        注入 LoRA 适配器后的模型 — VLM 部分仅低秩矩阵可训练,
        action_model/projector 保持完整训练
    """
    if not PEFT_AVAILABLE:
        raise RuntimeError("PEFT is not installed. Install with: pip install peft")

    if not lora_config.use_lora:
        # LoRA 未启用, 使用 SFT 全参数微调模式
        logger.info("LoRA disabled, using full fine-tuning (SFT)")
        return model

    # 量化训练准备: 将模型转换为 8-bit 或 4-bit 量化格式 (QLoRA)
    if lora_config.use_8bit or lora_config.use_4bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=lora_config.gradient_checkpointing
        )

    # 从配置创建 PEFT LoraConfig 对象
    peft_config = get_lora_config(lora_config)

    # 优先对 VLM 骨干网络单独应用 LoRA (而非整个模型)
    # 这样 action_model 和 projector 保持完整训练
    vlm_component = _find_vlm_component(model)

    if vlm_component is not None:
        # 找到 VLM 组件 (如 qwen_vl_interface) → 注入 LoRA → 替换回模型
        peft_vlm = get_peft_model(vlm_component, peft_config)
        _replace_vlm_component(model, peft_vlm)
        logger.info(f"Applied LoRA to VLM component")
    else:
        # 未找到独立 VLM 组件, 对整个模型应用 LoRA
        model = get_peft_model(model, peft_config)
        logger.info(f"Applied LoRA to entire model")

    if verbose:
        print_trainable_parameters(model)

    return model


def _find_vlm_component(model: nn.Module) -> Optional[nn.Module]:
    """
    在模型中查找 VLM (视觉语言模型) 组件。

    按优先级依次检查: qwen_vl_interface → vlm → language_model → model
    找到后验证其是否包含 transformer 层结构。
    """
    # Try common attribute names
    for attr in ["qwen_vl_interface", "vlm", "language_model", "model"]:
        if hasattr(model, attr):
            component = getattr(model, attr)
            if component is not None and isinstance(component, nn.Module):
                # Check if it looks like a VLM (has transformer layers)
                if hasattr(component, "model") or hasattr(component, "transformer"):
                    return component
    return None


def _replace_vlm_component(model: nn.Module, peft_vlm: nn.Module):
    """
    将模型中的 VLM 组件替换为注入 LoRA 后的 PEFT 版本。

    Replace the VLM component with the PEFT version.
    """
    for attr in ["qwen_vl_interface", "vlm", "language_model", "model"]:
        if hasattr(model, attr):
            component = getattr(model, attr)
            if component is not None:
                setattr(model, attr, peft_vlm)
                return
    raise ValueError("Could not find VLM component to replace")


def print_trainable_parameters(model: nn.Module) -> Tuple[int, int, float]:
    """
    统计并打印可训练参数占比。

    Print trainable parameter statistics.

    遍历模型所有参数, 统计 requires_grad=True 的参数数量。
    LoRA 模式下通常可训练参数仅占总参数的 1-5%。

    Args:
        model: 待分析的模型

    Returns:
        (trainable_params, total_params, percentage) — 可训练参数数/总参数数/百分比
    """
    trainable_params = 0   # 可训练参数总数
    all_params = 0         # 模型总参数数

    for name, param in model.named_parameters():
        all_params += param.numel()          # 统计总参数量
        if param.requires_grad:
            trainable_params += param.numel()  # 统计可训练参数量

    # 计算可训练参数占比
    percentage = 100 * trainable_params / all_params if all_params > 0 else 0

    logger.info(
        f"Trainable params: {trainable_params:,} || "
        f"All params: {all_params:,} || "
        f"Trainable%: {percentage:.4f}%"
    )

    return trainable_params, all_params, percentage


def freeze_non_lora_parameters(model: nn.Module, modules_to_train: List[str] = None):
    """
    冻结所有非 LoRA 参数, 仅保留 LoRA 层和指定模块可训练。

    Freeze all parameters except LoRA layers and specified modules.

    Args:
        model: 待冻结的模型
        modules_to_train: 需要保持可训练的模块名列表 (默认: action_model, projector, lora_)
    """
    if modules_to_train is None:
        modules_to_train = ["action_model", "projector", "lora_"]

    for name, param in model.named_parameters():
        should_train = False
        for module_name in modules_to_train:
            if module_name in name:
                should_train = True
                break

        param.requires_grad = should_train

    logger.info(f"Froze non-LoRA parameters. Trainable modules: {modules_to_train}")


def save_lora_weights(
    model: nn.Module,
    save_path: str,
    save_full_model: bool = False,
):
    """
    Save LoRA weights (and optionally the full model).

    Args:
        model: The model with LoRA adapters
        save_path: Path to save weights
        save_full_model: If True, also save merged full model
    """
    import os
    os.makedirs(save_path, exist_ok=True)

    # Check if model has PEFT
    if hasattr(model, "save_pretrained"):
        # Save LoRA adapters
        model.save_pretrained(save_path)
        logger.info(f"Saved LoRA adapters to {save_path}")
    else:
        # Save full state dict
        torch.save(model.state_dict(), os.path.join(save_path, "pytorch_model.pt"))
        logger.info(f"Saved full model to {save_path}")

    if save_full_model and hasattr(model, "merge_and_unload"):
        # Merge LoRA weights and save
        merged_model = model.merge_and_unload()
        merged_path = os.path.join(save_path, "merged")
        os.makedirs(merged_path, exist_ok=True)
        torch.save(merged_model.state_dict(), os.path.join(merged_path, "pytorch_model.pt"))
        logger.info(f"Saved merged model to {merged_path}")


def load_lora_weights(
    model: nn.Module,
    lora_path: str,
) -> nn.Module:
    """
    Load LoRA weights into model.

    Args:
        model: Base model
        lora_path: Path to LoRA weights

    Returns:
        Model with LoRA weights loaded
    """
    if not PEFT_AVAILABLE:
        raise RuntimeError("PEFT is not installed")

    # Load PEFT model
    model = PeftModel.from_pretrained(model, lora_path)
    logger.info(f"Loaded LoRA weights from {lora_path}")

    return model


def create_lora_config_from_dict(config_dict: Dict) -> LoRATrainingConfig:
    """
    Create LoRATrainingConfig from a dictionary (e.g., from Hydra/YAML).

    Args:
        config_dict: Dictionary with configuration values

    Returns:
        LoRATrainingConfig instance
    """
    def _normalize_str_list(value, default: List[str]) -> List[str]:
        """Normalize list-like/serialized list fields to List[str]."""
        out: List[str] = []

        def _push(v):
            if v is None:
                return
            # AccessTrackedConfig list wrapper (used by wrap_config)
            if hasattr(v, "_is_list_config") and callable(getattr(v, "_is_list_config")):
                try:
                    if v._is_list_config():
                        for item in v:
                            _push(item)
                        return
                except Exception:
                    pass
            if isinstance(v, set):
                for item in sorted(v, key=lambda x: str(x)):
                    _push(item)
                return
            if isinstance(v, Sequence) and not isinstance(v, (str, bytes)):
                for item in v:
                    _push(item)
                return
            if isinstance(v, str):
                s = v.strip()
                if not s:
                    return
                # Some config paths serialize YAML lists as escaped newlines:
                # "- q_proj\\n- k_proj\\n..."
                if "\\n" in s and "\n" not in s:
                    s = s.replace("\\n", "\n")
                # YAML list style: "- q_proj\n- k_proj"
                if "\n" in s or s.startswith("- "):
                    for ln in s.splitlines():
                        ln = ln.strip()
                        if not ln:
                            continue
                        if ln.startswith("-"):
                            ln = ln[1:].strip()
                        _push(ln)
                    return
                # Python literal style from historical saves:
                # "{'q_proj', 'k_proj'}" / "['q_proj', 'k_proj']"
                if (s[0], s[-1]) in {("{", "}"), ("[", "]"), ("(", ")")}:
                    try:
                        parsed = ast.literal_eval(s)
                    except Exception:
                        parsed = None
                    if isinstance(parsed, (set, list, tuple)):
                        _push(parsed)
                        return
                out.append(s.strip("\"'"))
                return
            txt = str(v).strip()
            if txt:
                out.append(txt)

        _push(value)
        deduped = list(dict.fromkeys(out))
        return deduped if deduped else list(default)

    default_targets = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ]
    default_modules_to_save = ["action_model", "projector"]

    return LoRATrainingConfig(
        lora_r=config_dict.get("lora_r", 16),
        lora_alpha=config_dict.get("lora_alpha", 32),
        lora_dropout=config_dict.get("lora_dropout", 0.05),
        target_modules=_normalize_str_list(config_dict.get("target_modules"), default_targets),
        modules_to_save=_normalize_str_list(config_dict.get("modules_to_save"), default_modules_to_save),
        use_lora=config_dict.get("use_lora", True),
        use_8bit=config_dict.get("use_8bit", False),
        use_4bit=config_dict.get("use_4bit", False),
        gradient_checkpointing=config_dict.get("gradient_checkpointing", True),
        bias=config_dict.get("bias", "none"),
    )


# Training mode enum
class TrainingMode:
    LORA = "lora"
    SFT = "sft"

    @classmethod
    def from_string(cls, mode: str) -> str:
        mode = mode.lower()
        if mode in ["lora", "peft"]:
            return cls.LORA
        elif mode in ["sft", "full", "finetune"]:
            return cls.SFT
        else:
            raise ValueError(f"Unknown training mode: {mode}. Use 'lora' or 'sft'")

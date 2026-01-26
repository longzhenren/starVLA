# Copyright 2026 UAV-VLA Embodied AI Laboratory
# LoRA Integration for Parameter-Efficient Fine-Tuning

"""
LoRA (Low-Rank Adaptation) utilities for UAV-VLA training.

Provides:
- LoRA configuration for Qwen VL models
- Parameter-efficient fine-tuning setup
- LoRA weight merging and saving utilities
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Union, Tuple
from dataclasses import dataclass, field
import logging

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
    """Configuration for LoRA training."""
    # LoRA hyperparameters
    lora_r: int = 16                    # LoRA rank
    lora_alpha: int = 32                # LoRA alpha (scaling factor)
    lora_dropout: float = 0.05          # Dropout for LoRA layers

    # Target modules for Qwen architecture
    target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",  # Attention
        "gate_proj", "up_proj", "down_proj",      # MLP
    ])

    # Modules to exclude from LoRA
    modules_to_save: List[str] = field(default_factory=lambda: [
        "action_model",      # Always train action head fully
        "projector",         # Train projector fully
    ])

    # Training mode
    use_lora: bool = True               # Enable LoRA (False = SFT)
    use_8bit: bool = False              # Use 8-bit quantization
    use_4bit: bool = False              # Use 4-bit quantization

    # Gradient checkpointing
    gradient_checkpointing: bool = True

    # Bias training
    bias: str = "none"                  # "none", "all", "lora_only"


def get_lora_config(config: LoRATrainingConfig) -> "LoraConfig":
    """
    Create PEFT LoraConfig from our configuration.

    Args:
        config: LoRATrainingConfig instance

    Returns:
        peft.LoraConfig instance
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
    Apply LoRA adapters to model.

    Args:
        model: The model to apply LoRA to
        lora_config: LoRA configuration
        verbose: Print parameter statistics

    Returns:
        Model with LoRA adapters applied
    """
    if not PEFT_AVAILABLE:
        raise RuntimeError("PEFT is not installed. Install with: pip install peft")

    if not lora_config.use_lora:
        logger.info("LoRA disabled, using full fine-tuning (SFT)")
        return model

    # Prepare for quantized training if needed
    if lora_config.use_8bit or lora_config.use_4bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=lora_config.gradient_checkpointing
        )

    # Create LoRA config
    peft_config = get_lora_config(lora_config)

    # Apply LoRA to the VLM backbone only
    # We need to find the VLM component in the model
    vlm_component = _find_vlm_component(model)

    if vlm_component is not None:
        # Apply LoRA to VLM
        peft_vlm = get_peft_model(vlm_component, peft_config)
        _replace_vlm_component(model, peft_vlm)
        logger.info(f"Applied LoRA to VLM component")
    else:
        # Apply LoRA to entire model
        model = get_peft_model(model, peft_config)
        logger.info(f"Applied LoRA to entire model")

    if verbose:
        print_trainable_parameters(model)

    return model


def _find_vlm_component(model: nn.Module) -> Optional[nn.Module]:
    """Find the VLM component in the model."""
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
    """Replace the VLM component with the PEFT version."""
    for attr in ["qwen_vl_interface", "vlm", "language_model", "model"]:
        if hasattr(model, attr):
            component = getattr(model, attr)
            if component is not None:
                setattr(model, attr, peft_vlm)
                return
    raise ValueError("Could not find VLM component to replace")


def print_trainable_parameters(model: nn.Module) -> Tuple[int, int, float]:
    """
    Print trainable parameter statistics.

    Args:
        model: The model to analyze

    Returns:
        Tuple of (trainable_params, total_params, percentage)
    """
    trainable_params = 0
    all_params = 0

    for name, param in model.named_parameters():
        all_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()

    percentage = 100 * trainable_params / all_params if all_params > 0 else 0

    logger.info(
        f"Trainable params: {trainable_params:,} || "
        f"All params: {all_params:,} || "
        f"Trainable%: {percentage:.4f}%"
    )

    return trainable_params, all_params, percentage


def freeze_non_lora_parameters(model: nn.Module, modules_to_train: List[str] = None):
    """
    Freeze all parameters except LoRA layers and specified modules.

    Args:
        model: The model
        modules_to_train: List of module names to keep trainable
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
    return LoRATrainingConfig(
        lora_r=config_dict.get("lora_r", 16),
        lora_alpha=config_dict.get("lora_alpha", 32),
        lora_dropout=config_dict.get("lora_dropout", 0.05),
        target_modules=config_dict.get("target_modules", [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]),
        modules_to_save=config_dict.get("modules_to_save", [
            "action_model", "projector",
        ]),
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

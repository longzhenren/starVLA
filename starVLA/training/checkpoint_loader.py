#!/usr/bin/env python3
# Copyright 2026 UAV-VLA Embodied AI Laboratory
# Checkpoint Loading Utilities for Pretrained Models

"""
Load pretrained checkpoints from HuggingFace for fine-tuning.

Supported models:
- StarVLA/Qwen3VL-GR00T-Bridge-RT-1
- StarVLA/Qwen3VL-OFT-Bridge-RT-1
"""

import os
import logging
from pathlib import Path
from typing import Optional, Dict, Any, Union

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def load_pretrained_checkpoint(
    model: nn.Module,
    checkpoint_path: str,
    strict: bool = False,
    device: Optional[str] = None,
) -> nn.Module:
    """
    Load pretrained weights into model.
    
    Args:
        model: The model to load weights into
        checkpoint_path: Path to checkpoint (local or HuggingFace ID)
        strict: Whether to strictly enforce that the keys match
        device: Device to load to
        
    Returns:
        Model with loaded weights
    """
    logger.info(f"Loading pretrained checkpoint: {checkpoint_path}")
    
    # Check if HuggingFace model ID
    if "/" in checkpoint_path and not os.path.exists(checkpoint_path):
        checkpoint_path = download_from_huggingface(checkpoint_path)
    
    # Find checkpoint file
    if os.path.isdir(checkpoint_path):
        # Look for common checkpoint filenames
        possible_files = [
            "pytorch_model.bin",
            "model.safetensors",
            "pytorch_model.pt",
            "checkpoint.pt",
        ]
        for fname in possible_files:
            fpath = os.path.join(checkpoint_path, fname)
            if os.path.exists(fpath):
                checkpoint_path = fpath
                break
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    # Load state dict
    logger.info(f"Loading from: {checkpoint_path}")
    
    if checkpoint_path.endswith(".safetensors"):
        from safetensors.torch import load_file
        state_dict = load_file(checkpoint_path)
    else:
        state_dict = torch.load(checkpoint_path, map_location="cpu")
    
    # Handle nested state dicts
    if "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    elif "model" in state_dict:
        state_dict = state_dict["model"]
    
    # Load into model
    missing, unexpected = model.load_state_dict(state_dict, strict=strict)
    
    if missing:
        logger.warning(f"Missing keys: {len(missing)}")
        if len(missing) < 20:
            for k in missing:
                logger.warning(f"  - {k}")
    
    if unexpected:
        logger.warning(f"Unexpected keys: {len(unexpected)}")
        if len(unexpected) < 20:
            for k in unexpected:
                logger.warning(f"  - {k}")
    
    logger.info("Checkpoint loaded successfully!")
    
    return model


def download_from_huggingface(
    model_id: str,
    cache_dir: Optional[str] = None,
) -> str:
    """
    Download model from HuggingFace Hub.
    
    Args:
        model_id: HuggingFace model ID (e.g., "StarVLA/Qwen3VL-GR00T-Bridge-RT-1")
        cache_dir: Optional cache directory
        
    Returns:
        Local path to downloaded model
    """
    try:
        from huggingface_hub import snapshot_download, hf_hub_download
    except ImportError:
        raise ImportError("Please install huggingface_hub: pip install huggingface_hub")
    
    logger.info(f"Downloading from HuggingFace: {model_id}")
    
    # Download entire repo
    local_path = snapshot_download(
        repo_id=model_id,
        cache_dir=cache_dir,
        local_dir_use_symlinks=False,
    )
    
    logger.info(f"Downloaded to: {local_path}")
    
    return local_path


def get_pretrained_config(model_id: str) -> Dict[str, Any]:
    """
    Get recommended fine-tuning config for pretrained model.
    
    Args:
        model_id: Model identifier
        
    Returns:
        Configuration dictionary
    """
    # Default configs for known pretrained models
    PRETRAINED_CONFIGS = {
        "StarVLA/Qwen3VL-GR00T-Bridge-RT-1": {
            "framework": {
                "name": "QwenGR00T",
                "qwenvl": {
                    "base_vlm": "Qwen/Qwen3-VL-4B-Instruct",
                    "vlm_type": "qwen3",
                    "vl_hidden_dim": 3584,
                },
                "action_model": {
                    "action_model_type": "FlowMatching",
                    "hidden_dim": 3584,
                },
            },
            "trainer": {
                "learning_rate": {
                    "base": 5e-05,
                    "qwen_vl_interface": 1e-05,
                    "action_model": 1e-04,
                },
            },
        },
        "StarVLA/Qwen3VL-OFT-Bridge-RT-1": {
            "framework": {
                "name": "QwenOFT",
                "qwenvl": {
                    "base_vlm": "Qwen/Qwen3-VL-4B-Instruct",
                    "vlm_type": "qwen3",
                    "vl_hidden_dim": 3584,
                },
                "action_model": {
                    "action_model_type": "MLP",
                    "hidden_dim": 3584,
                },
            },
            "trainer": {
                "learning_rate": {
                    "base": 5e-05,
                    "qwen_vl_interface": 1e-05,
                    "action_model": 1e-04,
                },
            },
        },
    }
    
    return PRETRAINED_CONFIGS.get(model_id, {})


def adapt_action_dim(
    model: nn.Module,
    new_action_dim: int,
    old_action_dim: int = 7,  # Default for robotic manipulation
) -> nn.Module:
    """
    Adapt action head for different action dimensions.
    
    For UAV control:
    - P: 3 (position)
    - PV: 6 (position + velocity)
    - PVA: 9 (position + velocity + acceleration)
    
    Args:
        model: Model with action head
        new_action_dim: New action dimension
        old_action_dim: Original action dimension
        
    Returns:
        Model with adapted action head
    """
    if new_action_dim == old_action_dim:
        logger.info(f"Action dim unchanged: {new_action_dim}")
        return model
    
    logger.info(f"Adapting action dim: {old_action_dim} -> {new_action_dim}")
    
    # Find and replace action output layer
    if hasattr(model, "action_model"):
        action_model = model.action_model
        
        # GR00T style (FlowMatching)
        if hasattr(action_model, "output_proj"):
            old_layer = action_model.output_proj
            if hasattr(old_layer, "in_features"):
                in_features = old_layer.in_features
                action_model.output_proj = nn.Linear(in_features, new_action_dim)
                logger.info(f"Replaced output_proj: {in_features} -> {new_action_dim}")
        
        # OFT style (MLP)
        if hasattr(action_model, "action_head"):
            old_head = action_model.action_head
            if isinstance(old_head, nn.Linear):
                in_features = old_head.in_features
                action_model.action_head = nn.Linear(in_features, new_action_dim)
                logger.info(f"Replaced action_head: {in_features} -> {new_action_dim}")
            elif isinstance(old_head, nn.Sequential):
                # Find last linear layer
                for i, layer in reversed(list(enumerate(old_head))):
                    if isinstance(layer, nn.Linear):
                        in_features = layer.in_features
                        old_head[i] = nn.Linear(in_features, new_action_dim)
                        logger.info(f"Replaced final layer in action_head: {in_features} -> {new_action_dim}")
                        break
    
    return model


# Alias for backward compatibility
load_checkpoint = load_pretrained_checkpoint

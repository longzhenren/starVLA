"""
OpenVLA.py

Simplified OpenVLA Framework adapter for UAV-VLA training pipeline.
Uses OpenVLA as a vision-language feature extractor with a simple MLP action head.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Any
import numpy as np
import sys
import os

# Add OpenVLA path to Python path
openvla_path = "/root/openvla"
if openvla_path not in sys.path:
    sys.path.insert(0, openvla_path)

from transformers import AutoProcessor
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig

from .base_framework import baseframework


class SimpleMLPActionHead(nn.Module):
    """Simple MLP action head for continuous action prediction."""

    def __init__(self, input_dim: int, hidden_dim: int, action_dim: int, action_horizon: int):
        super().__init__()
        self.action_dim = action_dim
        self.action_horizon = action_horizon

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, action_horizon * action_dim)
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: [B, hidden_dim] vision-language features
        Returns:
            actions: [B, action_horizon, action_dim]
        """
        batch_size = features.shape[0]
        flat_actions = self.mlp(features)  # [B, H*D]
        actions = flat_actions.reshape(batch_size, self.action_horizon, self.action_dim)
        return actions


class OpenVLA_Framework(baseframework):
    """
    Simplified OpenVLA Framework for UAV Navigation.

    Uses OpenVLA (Prismatic VLM) as a frozen feature extractor,
    with a trainable MLP head for continuous action prediction.
    This approach:
    - Leverages OpenVLA's pretrained vision-language understanding
    - Maintains compatibility with UAV-VLA's continuous action space
    - Uses standard regression losses (Huber, MSE, etc.)
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__()  # baseframework expects no args, uses default PretrainedConfig()

        self.config = config
        # Get model_name from framework config
        if hasattr(config, 'framework'):
            self.model_name = config.framework.get("model_name", "openvla/openvla-7b")
        else:
            self.model_name = config.get("model_name", "openvla/openvla-7b")

        self.action_dim = config.get("action_dim", 12) if not hasattr(config, 'framework') else config.framework.get("action_dim", 12)
        self.action_horizon = config.get("action_horizon", 16) if not hasattr(config, 'framework') else config.framework.get("action_horizon", 16)
        self.freeze_backbone = config.get("freeze_backbone", True) if not hasattr(config, 'framework') else config.framework.get("freeze_backbone", True)

        print(f"Loading OpenVLA model from: {self.model_name}")

        # Load OpenVLA processor
        self.processor = AutoProcessor.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            local_files_only=True  # Use local files only
        )

        # Load OpenVLA model (as feature extractor)
        # Use OpenVLA's native class instead of AutoModel
        self.vla_backbone = OpenVLAForActionPrediction.from_pretrained(
            self.model_name,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            local_files_only=True  # Use local files only
        )

        # Freeze backbone if specified
        if self.freeze_backbone:
            for param in self.vla_backbone.parameters():
                param.requires_grad = False
            print("OpenVLA backbone frozen (feature extractor mode)")

        # Get hidden dimension from language model
        self.hidden_dim = self.vla_backbone.language_model.config.hidden_size

        # Create trainable action head
        self.action_head = SimpleMLPActionHead(
            input_dim=self.hidden_dim,
            hidden_dim=512,
            action_dim=self.action_dim,
            action_horizon=self.action_horizon
        )

        print(f"OpenVLA Framework initialized:")
        print(f"  - Model: {self.model_name}")
        print(f"  - Hidden dim: {self.hidden_dim}")
        print(f"  - Action dim: {self.action_dim}")
        print(f"  - Action horizon: {self.action_horizon}")
        print(f"  - Backbone frozen: {self.freeze_backbone}")

    def forward(
        self,
        examples: List[Dict] = None,
        input_ids=None,
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for training/inference.

        Args:
            examples: List of dicts, each with 'image', 'lang', 'action' (optional), 'state' (optional)

        Returns:
            Dictionary with 'pred_actions' and optionally 'loss'
        """
        # PeftModelForCausalLM passes batch as input_ids kwarg
        if examples is None and input_ids is not None:
            examples = input_ids

        # Unpack batch from standard trainer format
        batch_images = [ex["image"] if isinstance(ex["image"], list) else [ex["image"]] for ex in examples]
        instructions = [ex["lang"] for ex in examples]
        actions = None
        if "action" in examples[0]:
            actions_list = [ex["action"] for ex in examples]
            device = next(self.action_head.parameters()).device
            actions = torch.tensor(
                np.array(actions_list),
                device=device,
                dtype=torch.float32,
            )

        batch_size = len(batch_images)
        device = next(self.action_head.parameters()).device

        # Extract features from OpenVLA backbone
        features_list = []

        for i in range(batch_size):
            # Get single sample
            images = batch_images[i]
            instruction = instructions[i]

            # Use first image
            image = images[0] if isinstance(images, list) else images

            # Build prompt (following OpenVLA's format)
            prompt = f"What action should the robot take to {instruction.lower()}?"

            # Process inputs
            inputs = self.processor(prompt, image).to(device)

            # Forward through VLA backbone (full pipeline: vision + projector + language)
            with torch.set_grad_enabled(not self.freeze_backbone):
                # Use the full VLA forward pass to get hidden states
                outputs = self.vla_backbone(
                    input_ids=inputs["input_ids"],
                    pixel_values=inputs["pixel_values"],
                    attention_mask=inputs.get("attention_mask"),
                    output_hidden_states=True,
                    return_dict=True
                )

                # Use last hidden state, take the last token's representation
                last_hidden = outputs.hidden_states[-1]  # [1, seq_len, hidden_dim]
                feature = last_hidden[0, -1, :]  # [hidden_dim]
                features_list.append(feature)

        # Stack features
        features = torch.stack(features_list)  # [B, hidden_dim]

        # Predict actions through MLP head
        pred_actions = self.action_head(features)  # [B, H, action_dim]

        result = {"pred_actions": pred_actions}

        # Compute loss if ground truth actions provided
        if actions is not None:
            # Use Huber loss (robust to outliers)
            loss = nn.functional.huber_loss(pred_actions, actions, reduction='mean')
            result["loss"] = loss

        return result

    def predict_action(
        self,
        examples: List[Dict],
        **kwargs
    ) -> Dict[str, Any]:
        """Inference action prediction (for evaluation)."""
        if isinstance(examples, dict):
            examples = [examples]

        with torch.no_grad():
            result = self.forward(examples)

        pred_actions = result["pred_actions"].detach().cpu().numpy()
        return {"normalized_actions": pred_actions}

    def get_trainable_parameters(self):
        """Return trainable parameters (only action head if backbone is frozen)."""
        if self.freeze_backbone:
            return self.action_head.parameters()
        else:
            return self.parameters()

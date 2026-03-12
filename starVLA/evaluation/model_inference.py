# Copyright 2026 UAV-VLA Amur@BUAA-ColaLAB
# Model Inference Interface for Evaluation

"""
Model Inference Interface
=========================

Provides a unified interface for loading trained models and performing inference.

Usage:
    from starVLA.evaluation import ModelInference

    # Load model from checkpoint
    model_inf = ModelInference(
        checkpoint_path="outputs/exp6_1_qwen3_2b_oft_pwva_50k/checkpoint-10000",
        config_path="/tmp/phase6_configs/exp6_1_qwen3_2b_oft_pwva_50k.yaml",
        device="cuda:0"
    )

    # Perform inference
    predicted_actions = model_inf.predict(
        image=pil_image,
        instruction="Move forward 5 meters",
        state=current_state  # Optional
    )
"""

import torch
import numpy as np
from PIL import Image
from typing import Optional, Dict, List, Union
from pathlib import Path
from omegaconf import OmegaConf
import logging

from starVLA.model.framework import build_framework

logger = logging.getLogger(__name__)


class ModelInference:
    """Model inference interface for evaluation."""

    def __init__(
        self,
        checkpoint_path: str,
        config_path: Optional[str] = None,
        device: str = "cuda:0",
    ):
        """
        Initialize model inference.

        Args:
            checkpoint_path: Path to model checkpoint directory
            config_path: Path to config YAML file (optional, will try to load from checkpoint)
            device: Device to run inference on
        """
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        # Load config (支持统一配置和已解析的 checkpoint config)
        config_file = config_path or str(self.checkpoint_path / "config.yaml")
        try:
            from starVLA.config.config_loader import load_config
            self.config = load_config(str(config_file))
        except ImportError:
            if Path(config_file).exists():
                self.config = OmegaConf.load(config_file)
            else:
                raise ValueError(f"Config file not found at {config_file}")

        # Build model
        logger.info(f"Building model from config...")
        self.model = self._build_model()

        # Load checkpoint
        logger.info(f"Loading checkpoint from {checkpoint_path}...")
        self._load_checkpoint()

        # Set to eval mode
        self.model.eval()
        self.model.to(self.device)

        logger.info(f"Model loaded successfully on {self.device}")

    def _build_model(self):
        """Build model from config."""
        return build_framework(self.config)

    def _load_checkpoint(self):
        """Load model weights from checkpoint."""
        # Find checkpoint file
        ckpt_files = list(self.checkpoint_path.glob("*.pt")) + \
                     list(self.checkpoint_path.glob("*.pth")) + \
                     list(self.checkpoint_path.glob("pytorch_model.bin"))

        if not ckpt_files:
            raise ValueError(f"No checkpoint file found in {self.checkpoint_path}")

        ckpt_file = ckpt_files[0]
        logger.info(f"Loading weights from {ckpt_file}")

        # Load checkpoint
        checkpoint = torch.load(ckpt_file, map_location=self.device)

        # Extract model state dict
        if "model" in checkpoint:
            state_dict = checkpoint["model"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint

        # Load state dict
        self.model.load_state_dict(state_dict, strict=False)

    @torch.no_grad()
    def predict(
        self,
        image: Union[Image.Image, List[Image.Image]],
        instruction: str,
        state: Optional[np.ndarray] = None,
        history_actions: Optional[np.ndarray] = None,
        return_numpy: bool = True,
    ) -> Union[np.ndarray, torch.Tensor]:
        """
        Perform inference on a single sample.

        Args:
            image: PIL Image or list of PIL Images
            instruction: Text instruction
            state: Current state (optional) [1, state_dim]
            history_actions: Past K normalised actions (optional) [K, action_dim]
            return_numpy: If True, return numpy array; otherwise return torch tensor

        Returns:
            Predicted actions [horizon, action_dim]
        """
        if not isinstance(image, list):
            image = [image]

        batch = [{
            "image": image,
            "lang": instruction,
        }]

        if state is not None:
            batch[0]["state"] = torch.from_numpy(state).float().to(self.device)

        if history_actions is not None:
            batch[0]["history_actions"] = history_actions  # numpy [K, D]

        # Forward pass
        if hasattr(self.model, 'predict_action'):
            outputs = self.model.predict_action(batch)
            if isinstance(outputs, dict):
                pred_actions = outputs.get("normalized_actions", outputs.get("pred_actions", outputs))
            else:
                pred_actions = outputs
        else:
            outputs = self.model(batch)
            if isinstance(outputs, dict):
                pred_actions = outputs["pred_actions"]
            else:
                pred_actions = outputs

        if return_numpy:
            if isinstance(pred_actions, np.ndarray):
                pass
            else:
                pred_actions = pred_actions.cpu().numpy()

        if pred_actions.shape[0] == 1:
            pred_actions = pred_actions.squeeze(0)

        if return_numpy and isinstance(pred_actions, torch.Tensor):
            pred_actions = pred_actions.cpu().numpy()

        return pred_actions

    @torch.no_grad()
    def predict_batch(
        self,
        images: List[Union[Image.Image, List[Image.Image]]],
        instructions: List[str],
        states: Optional[List[np.ndarray]] = None,
        history_actions_list: Optional[List[np.ndarray]] = None,
        return_numpy: bool = True,
    ) -> Union[np.ndarray, torch.Tensor]:
        """
        Perform inference on a batch of samples.

        Args:
            images: List of PIL Images or list of lists of PIL Images
            instructions: List of text instructions
            states: List of current states (optional) each [1, state_dim]
            history_actions_list: List of history actions (optional) each [K, action_dim]
            return_numpy: If True, return numpy array; otherwise return torch tensor

        Returns:
            Predicted actions [B, horizon, action_dim]
        """
        batch = []
        for i, (img, instr) in enumerate(zip(images, instructions)):
            if not isinstance(img, list):
                img = [img]

            sample = {
                "image": img,
                "lang": instr,
            }

            if states is not None:
                sample["state"] = torch.from_numpy(states[i]).float().to(self.device)

            if history_actions_list is not None:
                sample["history_actions"] = history_actions_list[i]

            batch.append(sample)

        if hasattr(self.model, 'predict_action'):
            outputs = self.model.predict_action(batch)
            if isinstance(outputs, dict):
                pred_actions = outputs.get("normalized_actions", outputs.get("pred_actions", outputs))
            else:
                pred_actions = outputs
        else:
            outputs = self.model(batch)
            if isinstance(outputs, dict):
                pred_actions = outputs["pred_actions"]
            else:
                pred_actions = outputs

        if return_numpy:
            if isinstance(pred_actions, np.ndarray):
                pass
            else:
                pred_actions = pred_actions.cpu().numpy()

        return pred_actions

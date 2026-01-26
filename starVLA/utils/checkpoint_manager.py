# Copyright 2026 UAV-VLA Embodied AI Laboratory
# Checkpoint Manager with Best Model Selection

"""
Checkpoint management utilities for UAV-VLA training.

Provides:
- Best checkpoint selection based on metrics
- Checkpoint cleanup
- Training state management
"""

import json
import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import logging
import torch

logger = logging.getLogger(__name__)


class CheckpointManager:
    """
    Manages training checkpoints with best model selection.

    Features:
    - Track best model based on primary metric
    - Keep top-k checkpoints
    - Save/load training state
    """

    def __init__(
        self,
        checkpoint_dir: str,
        primary_metric: str = "ndtw_mean",
        primary_metric_mode: str = "max",
        keep_top_k: int = 3,
        save_optimizer: bool = False,
    ):
        """
        Initialize checkpoint manager.

        Args:
            checkpoint_dir: Directory to save checkpoints
            primary_metric: Metric for best model selection
            primary_metric_mode: 'max' or 'min'
            keep_top_k: Number of top checkpoints to keep
            save_optimizer: Save optimizer state
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.primary_metric = primary_metric
        self.primary_metric_mode = primary_metric_mode
        self.keep_top_k = keep_top_k
        self.save_optimizer = save_optimizer

        # State tracking
        self.best_metric = None
        self.best_step = None
        self.checkpoint_history: List[Dict] = []

        # Load existing state if available
        self._load_state()

    def _load_state(self):
        """Load checkpoint manager state from disk."""
        state_path = self.checkpoint_dir / "manager_state.json"
        if state_path.exists():
            with open(state_path, "r") as f:
                state = json.load(f)
                self.best_metric = state.get("best_metric")
                self.best_step = state.get("best_step")
                self.checkpoint_history = state.get("checkpoint_history", [])
            logger.info(f"Loaded checkpoint state: best={self.best_metric} at step {self.best_step}")

    def _save_state(self):
        """Save checkpoint manager state to disk."""
        state_path = self.checkpoint_dir / "manager_state.json"
        state = {
            "best_metric": self.best_metric,
            "best_step": self.best_step,
            "primary_metric": self.primary_metric,
            "primary_metric_mode": self.primary_metric_mode,
            "checkpoint_history": self.checkpoint_history,
        }
        with open(state_path, "w") as f:
            json.dump(state, f, indent=2)

    def is_better(self, current_value: float) -> bool:
        """
        Check if current metric is better than best.

        Args:
            current_value: Current metric value

        Returns:
            True if current is better
        """
        if self.best_metric is None:
            return True

        if self.primary_metric_mode == "max":
            return current_value > self.best_metric
        else:
            return current_value < self.best_metric

    def save_checkpoint(
        self,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer],
        step: int,
        metrics: Dict[str, float],
        accelerator=None,
    ) -> Tuple[str, bool]:
        """
        Save checkpoint and update best model if needed.

        Args:
            model: Model to save
            optimizer: Optional optimizer
            step: Current training step
            metrics: Evaluation metrics
            accelerator: Optional accelerator for distributed training

        Returns:
            Tuple of (checkpoint_path, is_best)
        """
        # Get metric value
        metric_value = metrics.get(self.primary_metric)
        if metric_value is None:
            metric_value = metrics.get(f"eval/{self.primary_metric}")

        is_best = self.is_better(metric_value) if metric_value is not None else False

        # Create checkpoint path
        ckpt_name = f"step_{step}"
        ckpt_path = self.checkpoint_dir / ckpt_name

        # Get model state dict
        if accelerator is not None:
            state_dict = accelerator.get_state_dict(model)
        else:
            state_dict = model.state_dict()

        # Save checkpoint
        ckpt_path.mkdir(exist_ok=True)
        torch.save(state_dict, ckpt_path / "pytorch_model.pt")

        # Save optimizer if requested
        if self.save_optimizer and optimizer is not None:
            torch.save(optimizer.state_dict(), ckpt_path / "optimizer.pt")

        # Save metadata
        metadata = {
            "step": step,
            "metrics": metrics,
            "is_best": is_best,
        }
        with open(ckpt_path / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

        # Add to history
        self.checkpoint_history.append({
            "step": step,
            "path": str(ckpt_path),
            "metric_value": metric_value,
            "is_best": is_best,
        })

        # Update best if needed
        if is_best and metric_value is not None:
            self.best_metric = metric_value
            self.best_step = step
            self._save_best_checkpoint(ckpt_path)
            logger.info(f"New best model! {self.primary_metric}={metric_value:.4f} at step {step}")

        # Cleanup old checkpoints
        self._cleanup_old_checkpoints()

        # Save manager state
        self._save_state()

        logger.info(f"Saved checkpoint: {ckpt_path}")
        return str(ckpt_path), is_best

    def _save_best_checkpoint(self, source_path: Path):
        """Copy checkpoint to best_model directory."""
        best_path = self.checkpoint_dir / "best_model"

        # Remove old best if exists
        if best_path.exists():
            shutil.rmtree(best_path)

        # Copy new best
        shutil.copytree(source_path, best_path)

        # Update best info
        with open(best_path / "best_info.json", "w") as f:
            json.dump({
                "step": self.best_step,
                "metric": self.primary_metric,
                "value": self.best_metric,
            }, f, indent=2)

    def _cleanup_old_checkpoints(self):
        """Remove old checkpoints, keeping top-k."""
        if len(self.checkpoint_history) <= self.keep_top_k:
            return

        # Sort by metric (best first)
        if self.primary_metric_mode == "max":
            sorted_history = sorted(
                self.checkpoint_history,
                key=lambda x: x.get("metric_value") or float("-inf"),
                reverse=True,
            )
        else:
            sorted_history = sorted(
                self.checkpoint_history,
                key=lambda x: x.get("metric_value") or float("inf"),
            )

        # Keep top-k and best
        to_keep = set()
        for entry in sorted_history[:self.keep_top_k]:
            to_keep.add(entry["path"])

        # Always keep best_model
        to_keep.add(str(self.checkpoint_dir / "best_model"))

        # Remove old checkpoints
        for entry in self.checkpoint_history:
            if entry["path"] not in to_keep:
                ckpt_path = Path(entry["path"])
                if ckpt_path.exists() and ckpt_path.name != "best_model":
                    shutil.rmtree(ckpt_path)
                    logger.info(f"Removed old checkpoint: {ckpt_path}")

        # Update history
        self.checkpoint_history = [
            e for e in self.checkpoint_history if e["path"] in to_keep
        ]

    def load_best_checkpoint(self, model: torch.nn.Module) -> Tuple[torch.nn.Module, int]:
        """
        Load best checkpoint into model.

        Args:
            model: Model to load weights into

        Returns:
            Tuple of (model, step)
        """
        best_path = self.checkpoint_dir / "best_model" / "pytorch_model.pt"

        if not best_path.exists():
            logger.warning("No best checkpoint found")
            return model, 0

        state_dict = torch.load(best_path, map_location="cpu")
        model.load_state_dict(state_dict, strict=False)

        logger.info(f"Loaded best checkpoint from step {self.best_step}")
        return model, self.best_step

    def load_latest_checkpoint(self, model: torch.nn.Module) -> Tuple[torch.nn.Module, int]:
        """
        Load latest checkpoint into model.

        Args:
            model: Model to load weights into

        Returns:
            Tuple of (model, step)
        """
        if not self.checkpoint_history:
            logger.warning("No checkpoints found")
            return model, 0

        latest = max(self.checkpoint_history, key=lambda x: x["step"])
        ckpt_path = Path(latest["path"]) / "pytorch_model.pt"

        if not ckpt_path.exists():
            logger.warning(f"Checkpoint not found: {ckpt_path}")
            return model, 0

        state_dict = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(state_dict, strict=False)

        logger.info(f"Loaded latest checkpoint from step {latest['step']}")
        return model, latest["step"]

    def get_best_info(self) -> Dict:
        """Get information about best checkpoint."""
        return {
            "step": self.best_step,
            "metric": self.primary_metric,
            "value": self.best_metric,
            "path": str(self.checkpoint_dir / "best_model"),
        }


def find_latest_checkpoint(checkpoint_dir: str) -> Optional[Tuple[str, int]]:
    """
    Find the latest checkpoint in a directory.

    Args:
        checkpoint_dir: Directory to search

    Returns:
        Tuple of (checkpoint_path, step) or None
    """
    checkpoint_dir = Path(checkpoint_dir)

    if not checkpoint_dir.exists():
        return None

    # Look for step_* directories
    checkpoints = []
    for path in checkpoint_dir.iterdir():
        if path.is_dir() and path.name.startswith("step_"):
            try:
                step = int(path.name.split("_")[1])
                checkpoints.append((str(path), step))
            except ValueError:
                continue

    if not checkpoints:
        return None

    # Return latest
    return max(checkpoints, key=lambda x: x[1])

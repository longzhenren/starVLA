# Copyright 2026 UAV-VLA Embodied AI Laboratory
# UAV-VLA Trainer with LoRA support and modular loss/metrics

"""
UAV-VLA Trainer: Specialized trainer for UAV trajectory prediction.

Features:
- LoRA (default) and SFT training modes
- Modular LossManager with physics-consistent losses
- Trajectory metrics (DTW, NDTW, ATE, FDE)
- Best checkpoint based on NDTW
- WandB integration
"""

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

import torch
import torch.distributed as dist
import wandb
from accelerate import Accelerator, DeepSpeedPlugin
from accelerate.logging import get_logger
from accelerate.utils import set_seed
from omegaconf import OmegaConf
from tqdm import tqdm
from transformers import get_scheduler

# Local imports
from starVLA.model.framework import build_framework
from starVLA.training.trainer_utils.trainer_tools import (
    TrainerUtils,
    build_param_lr_groups,
    normalize_dotlist_args,
)
from starVLA.training.trainer_utils.config_tracker import wrap_config, AccessTrackedConfig
from starVLA.training.lora_utils import (
    LoRATrainingConfig,
    apply_lora_to_model,
    create_lora_config_from_dict,
    print_trainable_parameters,
    save_lora_weights,
    TrainingMode,
    PEFT_AVAILABLE,
)
from starVLA.losses import create_loss_manager, LossConfig
from starVLA.metrics import TrajectoryMetrics, compute_trajectory_metrics
from starVLA.dataloader.uav import (
    UAVTrajectoryDataset,
    UAVDatasetConfig,
    build_uav_dataloader,
    get_uav_dataset,
)

logger = get_logger(__name__)

# Initialize accelerator
deepspeed_plugin = DeepSpeedPlugin()
accelerator = Accelerator(deepspeed_plugin=deepspeed_plugin)

os.environ["TOKENIZERS_PARALLELISM"] = "false"


class UAVVLATrainer(TrainerUtils):
    """
    UAV-VLA Trainer with LoRA support and modular loss/metrics.

    Supports:
    - LoRA (default) and SFT training modes
    - Modular LossManager with configurable losses
    - Trajectory metrics (DTW, NDTW, ATE, FDE)
    - Best checkpoint selection based on primary metric
    """

    def __init__(
        self,
        cfg,
        model: torch.nn.Module,
        train_dataloader,
        val_dataloader,
        optimizer,
        lr_scheduler,
        accelerator: Accelerator,
    ):
        self.config = cfg
        self.model = model
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.accelerator = accelerator

        # Training state
        self.completed_steps = 0
        self.best_metric = None
        self.best_step = 0

        # Initialize loss manager
        self._init_loss_manager()

        # Initialize metrics
        self._init_metrics()

        # Calculate batch size
        self.total_batch_size = self._calculate_total_batch_size()

    def _init_loss_manager(self):
        """Initialize modular loss manager."""
        loss_cfg = self.config.get("loss", {})

        self.loss_manager = create_loss_manager(
            output_mode=loss_cfg.get("output_mode", "PVA"),
            dt=loss_cfg.get("dt", 0.2),
            loss_config=dict(loss_cfg),
        )

        logger.info(f"Initialized LossManager: {self.loss_manager}")

    def _init_metrics(self):
        """Initialize trajectory metrics."""
        metrics_cfg = self.config.get("metrics", {})

        self.trajectory_metrics = TrajectoryMetrics(
            output_mode=self.config.datasets.vla_data.get("output_mode", "PVA"),
            ndtw_threshold=metrics_cfg.get("ndtw_threshold", 3.0),
        )

        # Primary metric for best checkpoint
        self.primary_metric = metrics_cfg.get("primary_metric", "ndtw_mean")
        self.primary_metric_mode = metrics_cfg.get("primary_metric_mode", "max")

        logger.info(f"Primary metric: {self.primary_metric} (mode: {self.primary_metric_mode})")

    def _calculate_total_batch_size(self) -> int:
        """Calculate global batch size."""
        return (
            self.config.datasets.vla_data.per_device_batch_size
            * self.accelerator.num_processes
            * self.config.trainer.gradient_accumulation_steps
        )

    def prepare_training(self):
        """Prepare for training."""
        rank = dist.get_rank() if dist.is_initialized() else 0
        seed = self.config.get("seed", 42) + rank
        set_seed(seed)

        # Initialize checkpointing
        self._init_checkpointing()

        # Apply LoRA if enabled
        self._apply_training_mode()

        # Freeze specified modules
        self._apply_freeze_modules()

        # Print trainable parameters
        print_trainable_parameters(self.model)

        # Setup distributed training
        self.model, self.optimizer, self.train_dataloader = self.setup_distributed_training(
            self.accelerator,
            self.model,
            self.optimizer,
            self.train_dataloader,
        )

        if self.val_dataloader is not None:
            self.val_dataloader = self.accelerator.prepare(self.val_dataloader)

        # Initialize WandB
        self._init_wandb()

    def _apply_training_mode(self):
        """Apply LoRA or SFT training mode."""
        training_mode = self.config.get("training_mode", "lora")
        mode = TrainingMode.from_string(training_mode)

        if mode == TrainingMode.LORA:
            if not PEFT_AVAILABLE:
                logger.warning("PEFT not available, falling back to SFT")
                return

            lora_cfg = self.config.get("lora", {})
            lora_config = create_lora_config_from_dict(dict(lora_cfg))

            self.model = apply_lora_to_model(
                self.model,
                lora_config,
                verbose=True,
            )
            logger.info("Applied LoRA adapters to model")
        else:
            logger.info("Using SFT (full fine-tuning) mode")

    def _apply_freeze_modules(self):
        """Freeze specified modules."""
        freeze_modules = self.config.trainer.get("freeze_modules", "")

        if freeze_modules:
            self.model = self.freeze_backbones(
                self.model,
                freeze_modules=freeze_modules,
            )

    def _init_checkpointing(self):
        """Initialize checkpoint directory."""
        self.checkpoint_dir = os.path.join(self.config.output_dir, "checkpoints")
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        # Handle resume
        pretrained_checkpoint = self.config.trainer.get("pretrained_checkpoint", None)
        is_resume = self.config.trainer.get("is_resume", False)

        if is_resume:
            resume_path, self.completed_steps = self._get_latest_checkpoint(self.checkpoint_dir)
            if resume_path:
                self.model = self.load_pretrained_backbones(self.model, resume_path)
                logger.info(f"Resumed from {resume_path} at step {self.completed_steps}")
        elif pretrained_checkpoint:
            self.model = self.load_pretrained_backbones(self.model, pretrained_checkpoint)
            logger.info(f"Loaded pretrained checkpoint: {pretrained_checkpoint}")

    def _init_wandb(self):
        """Initialize Weights & Biases."""
        if self.accelerator.is_main_process:
            wandb.init(
                name=self.config.run_id,
                dir=os.path.join(self.config.output_dir, "wandb"),
                project=self.config.wandb_project,
                entity=self.config.get("wandb_entity", None),
                group="uav-vla-train",
                config=OmegaConf.to_container(self.config, resolve=True),
            )

    def train(self):
        """Execute training loop."""
        self._log_training_config()

        # Create data iterator
        train_iter = iter(self.train_dataloader)
        epoch_count = 0

        # Progress bar
        progress_bar = tqdm(
            range(self.config.trainer.max_train_steps),
            disable=not self.accelerator.is_local_main_process,
            desc="Training",
        )
        progress_bar.update(self.completed_steps)

        # Training loop
        while self.completed_steps < self.config.trainer.max_train_steps:
            # Get batch
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter, epoch_count = TrainerUtils._reset_dataloader(
                    self.train_dataloader, epoch_count
                )
                batch = next(train_iter)

            # Training step
            t_start = time.perf_counter()
            step_metrics = self._train_step(batch)
            t_end = time.perf_counter()

            # Update progress
            if self.accelerator.sync_gradients:
                progress_bar.update(1)
                self.completed_steps += 1

            step_metrics["train_time"] = t_end - t_start

            # Evaluation
            if self.completed_steps % self.config.trainer.eval_interval == 0:
                eval_metrics = self._evaluate()
                step_metrics.update(eval_metrics)

                # Check for best model
                self._update_best_checkpoint(eval_metrics)

            # Logging
            self._log_metrics(step_metrics)

            # Save checkpoint
            if self.completed_steps % self.config.trainer.save_interval == 0:
                self._save_checkpoint()

        # Finalize
        self._finalize_training()

    def _train_step(self, batch: List[Dict]) -> Dict[str, float]:
        """Execute single training step."""
        with self.accelerator.accumulate(self.model):
            self.optimizer.zero_grad()

            # Forward pass
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output_dict = self.model.forward(batch)

                # Get predictions and targets
                pred_actions = output_dict.get("pred_actions")  # [B, H, D]
                target_actions = torch.stack([
                    torch.tensor(ex["action"], device=pred_actions.device)
                    for ex in batch
                ])  # [B, H, D]

                # Compute losses using LossManager
                loss_dict = self.loss_manager(pred_actions, target_actions)
                total_loss = loss_dict["total_loss"]

            # Backward pass
            self.accelerator.backward(total_loss)

            # Gradient clipping
            if self.config.trainer.gradient_clipping:
                self.accelerator.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.trainer.gradient_clipping,
                )

            # Optimizer step
            self.optimizer.step()
            self.lr_scheduler.step()

        # Convert losses to metrics
        metrics = {f"train/{k}": v.item() if torch.is_tensor(v) else v
                   for k, v in loss_dict.items()}

        return metrics

    def _evaluate(self) -> Dict[str, float]:
        """Evaluate model on validation set."""
        if self.val_dataloader is None:
            return {}

        self.model.eval()
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for batch in self.val_dataloader:
                # Predict
                output_dict = self.model.predict_action(
                    examples=batch,
                    use_ddim=True,
                    num_ddim_steps=20,
                )

                pred_actions = output_dict.get("normalized_actions")
                target_actions = np.array([ex["action"] for ex in batch])

                all_preds.append(pred_actions)
                all_targets.append(target_actions)

        self.model.train()

        # Concatenate all predictions
        if all_preds:
            all_preds = np.concatenate(all_preds, axis=0)
            all_targets = np.concatenate(all_targets, axis=0)

            # Compute trajectory metrics
            metrics = self.trajectory_metrics.compute(all_preds, all_targets)

            # Prefix with eval/
            return {f"eval/{k}": v for k, v in metrics.items()}

        return {}

    def _update_best_checkpoint(self, eval_metrics: Dict[str, float]):
        """Update best checkpoint based on primary metric."""
        metric_key = f"eval/{self.primary_metric}"
        if metric_key not in eval_metrics:
            return

        current_value = eval_metrics[metric_key]
        is_better = False

        if self.best_metric is None:
            is_better = True
        elif self.primary_metric_mode == "max":
            is_better = current_value > self.best_metric
        else:
            is_better = current_value < self.best_metric

        if is_better:
            self.best_metric = current_value
            self.best_step = self.completed_steps

            # Save best checkpoint
            if self.accelerator.is_main_process:
                best_path = os.path.join(self.checkpoint_dir, "best_model")
                os.makedirs(best_path, exist_ok=True)

                state_dict = self.accelerator.get_state_dict(self.model)
                torch.save(state_dict, os.path.join(best_path, "pytorch_model.pt"))

                # Save metadata
                with open(os.path.join(best_path, "best_info.json"), "w") as f:
                    json.dump({
                        "step": self.best_step,
                        "metric": self.primary_metric,
                        "value": self.best_metric,
                    }, f, indent=2)

                logger.info(f"New best model! {self.primary_metric}={self.best_metric:.4f} at step {self.best_step}")

    def _log_metrics(self, metrics: Dict[str, float]):
        """Log metrics to WandB."""
        if self.completed_steps % self.config.trainer.logging_frequency != 0:
            return

        if not self.accelerator.is_main_process:
            return

        # Add learning rate
        metrics["learning_rate"] = self.lr_scheduler.get_last_lr()[0]
        metrics["step"] = self.completed_steps

        # Log to WandB
        wandb.log(metrics, step=self.completed_steps)

        # Console log
        loss_str = ", ".join([f"{k}={v:.4f}" for k, v in metrics.items()
                              if "loss" in k.lower()])
        logger.info(f"Step {self.completed_steps}: {loss_str}")

    def _save_checkpoint(self):
        """Save training checkpoint."""
        if not self.accelerator.is_main_process:
            return

        checkpoint_path = os.path.join(
            self.checkpoint_dir,
            f"steps_{self.completed_steps}_pytorch_model.pt"
        )

        state_dict = self.accelerator.get_state_dict(self.model)
        torch.save(state_dict, checkpoint_path)

        logger.info(f"Saved checkpoint: {checkpoint_path}")

        self.accelerator.wait_for_everyone()

    def _log_training_config(self):
        """Log training configuration."""
        if not self.accelerator.is_main_process:
            return

        logger.info("=" * 60)
        logger.info("UAV-VLA Training Configuration")
        logger.info("=" * 60)
        logger.info(f"  Training mode: {self.config.get('training_mode', 'lora')}")
        logger.info(f"  Max steps: {self.config.trainer.max_train_steps}")
        logger.info(f"  Batch size (per device): {self.config.datasets.vla_data.per_device_batch_size}")
        logger.info(f"  Total batch size: {self.total_batch_size}")
        logger.info(f"  Input mode: {self.config.datasets.vla_data.get('input_mode', 'PVA')}")
        logger.info(f"  Output mode: {self.config.datasets.vla_data.get('output_mode', 'PVA')}")
        logger.info(f"  Horizon: {self.config.datasets.vla_data.get('horizon', 10)}")
        logger.info(f"  Loss manager: {self.loss_manager}")
        logger.info(f"  Primary metric: {self.primary_metric}")
        logger.info("=" * 60)

    def _finalize_training(self):
        """Finalize training."""
        if self.accelerator.is_main_process:
            # Save final model
            final_path = os.path.join(self.config.output_dir, "final_model")
            os.makedirs(final_path, exist_ok=True)

            state_dict = self.accelerator.get_state_dict(self.model)
            torch.save(state_dict, os.path.join(final_path, "pytorch_model.pt"))

            # Save training summary
            summary = {
                "total_steps": self.completed_steps,
                "best_step": self.best_step,
                "best_metric": self.best_metric,
                "primary_metric": self.primary_metric,
            }
            with open(os.path.join(self.config.output_dir, "training_summary.json"), "w") as f:
                json.dump(summary, f, indent=2)

            logger.info(f"Training complete! Best {self.primary_metric}={self.best_metric:.4f} at step {self.best_step}")

            wandb.finish()

        self.accelerator.wait_for_everyone()


def setup_directories(cfg) -> Path:
    """Create output directory."""
    cfg.output_dir = os.path.join(cfg.run_root_dir, cfg.run_id)
    output_dir = Path(cfg.output_dir)

    if not dist.is_initialized() or dist.get_rank() == 0:
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(output_dir / "checkpoints", exist_ok=True)

    return output_dir


def build_model(cfg) -> torch.nn.Module:
    """Build model framework."""
    logger.info(f"Building model: {cfg.framework.name}")
    model = build_framework(cfg)
    return model


def prepare_data(cfg, accelerator) -> Tuple:
    """Prepare training and validation data."""
    data_cfg = dict(cfg.datasets.vla_data)

    # Build train dataloader
    train_dataset = get_uav_dataset(data_cfg, mode="train")
    train_dataloader = build_uav_dataloader(
        data_cfg,
        mode="train",
        batch_size=cfg.datasets.vla_data.per_device_batch_size,
        num_workers=cfg.datasets.vla_data.get("num_workers", 4),
    )

    # Build val dataloader
    val_dataset = get_uav_dataset(data_cfg, mode="val")
    val_dataloader = build_uav_dataloader(
        data_cfg,
        mode="val",
        batch_size=cfg.datasets.vla_data.per_device_batch_size,
        num_workers=cfg.datasets.vla_data.get("num_workers", 4),
        shuffle=False,
    )

    logger.info(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

    return train_dataloader, val_dataloader


def setup_optimizer_and_scheduler(model, cfg) -> Tuple:
    """Setup optimizer and learning rate scheduler."""
    param_groups = build_param_lr_groups(model=model, cfg=cfg)

    optimizer = torch.optim.AdamW(
        param_groups,
        lr=cfg.trainer.learning_rate.base,
        betas=tuple(cfg.trainer.optimizer.betas),
        weight_decay=cfg.trainer.optimizer.get("weight_decay", 1e-4),
        eps=cfg.trainer.optimizer.get("eps", 1e-8),
    )

    lr_scheduler = get_scheduler(
        name=cfg.trainer.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=cfg.trainer.num_warmup_steps,
        num_training_steps=cfg.trainer.max_train_steps,
        scheduler_specific_kwargs=dict(cfg.trainer.get("scheduler_specific_kwargs", {})),
    )

    return optimizer, lr_scheduler


def main(cfg) -> None:
    """Main training entry point."""
    logger.info("UAV-VLA Training :: Starting")

    # Wrap config for access tracking
    cfg = wrap_config(cfg)

    # Setup directories
    output_dir = setup_directories(cfg)

    # Build model
    model = build_model(cfg)

    # Prepare data
    train_dataloader, val_dataloader = prepare_data(cfg, accelerator)

    # Setup optimizer and scheduler
    optimizer, lr_scheduler = setup_optimizer_and_scheduler(model, cfg)

    # Create trainer
    trainer = UAVVLATrainer(
        cfg=cfg,
        model=model,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        accelerator=accelerator,
    )

    # Prepare and train
    trainer.prepare_training()
    trainer.train()

    logger.info("Training complete!")

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="UAV-VLA Training")
    parser.add_argument(
        "--config_yaml",
        type=str,
        default="starVLA/config/training/uav_vla.yaml",
        help="Path to YAML config",
    )
    args, extra_args = parser.parse_known_args()

    # Load config
    cfg = OmegaConf.load(args.config_yaml)

    # Merge CLI overrides
    if extra_args:
        dotlist = normalize_dotlist_args(extra_args)
        cli_cfg = OmegaConf.from_dotlist(dotlist)
        cfg = OmegaConf.merge(cfg, cli_cfg)

    # Debug mode
    if cfg.get("is_debug", False) and dist.is_initialized() and dist.get_rank() == 0:
        import debugpy
        debugpy.listen(("0.0.0.0", 10092))
        print("Waiting for debugger...")
        debugpy.wait_for_client()

    main(cfg)

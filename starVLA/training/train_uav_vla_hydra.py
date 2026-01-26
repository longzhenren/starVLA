#!/usr/bin/env python3
# Copyright 2026 UAV-VLA Embodied AI Laboratory
# Hydra-based UAV-VLA Training Entry Point

"""
UAV-VLA Training with Hydra Configuration.

Usage:
    # Default training (GR00T + PVA + LoRA)
    python -m starVLA.training.train_uav_vla_hydra

    # Custom configuration
    python -m starVLA.training.train_uav_vla_hydra model=oft data=uav_pv lora=disabled

    # Multirun sweep
    python -m starVLA.training.train_uav_vla_hydra --multirun model=gr00t,oft data=uav_pv,uav_pva

    # Override specific values
    python -m starVLA.training.train_uav_vla_hydra trainer.max_train_steps=10000 seed=123
"""

import os
import sys
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import hydra
from omegaconf import DictConfig, OmegaConf
import torch

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def setup_environment():
    """Setup environment variables."""
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["HYDRA_FULL_ERROR"] = "1"


def validate_config(cfg: DictConfig) -> None:
    """Validate configuration consistency."""
    # Check action_dim matches output_mode
    mode_dims = {"P": 3, "PV": 6, "PVA": 9}
    expected_dim = mode_dims.get(cfg.datasets.vla_data.output_mode, 9)
    
    if cfg.data.include_yaw:
        expected_dim += 1
    
    actual_dim = cfg.framework.action_model.action_dim
    if actual_dim != expected_dim:
        logger.warning(
            f"action_dim mismatch: config has {actual_dim}, "
            f"but output_mode {cfg.datasets.vla_data.output_mode} expects {expected_dim}"
        )


def print_config_summary(cfg: DictConfig) -> None:
    """Print configuration summary."""
    logger.info("=" * 60)
    logger.info("UAV-VLA Training Configuration")
    logger.info("=" * 60)
    logger.info(f"Run ID: {cfg.run_id}")
    logger.info(f"Model: {cfg.framework.name}")
    logger.info(f"Data Mode: {cfg.datasets.vla_data.input_mode} -> {cfg.datasets.vla_data.output_mode}")
    logger.info(f"LoRA: {cfg.lora.use_lora} (r={cfg.lora.lora_r})")
    logger.info(f"Loss: base={cfg.loss_config.enable_base}, physics={cfg.loss_config.enable_physics}")
    logger.info(f"Seed: {cfg.seed}")
    logger.info(f"Output: {cfg.run_root_dir}/{cfg.run_id}")
    logger.info("=" * 60)


@hydra.main(
    version_base=None,
    config_path="../config",
    config_name="uav_vla_hydra"
)
def main(cfg: DictConfig) -> Optional[float]:
    """
    Main training entry point with Hydra.
    
    Args:
        cfg: Hydra configuration
        
    Returns:
        Best metric value (for hyperparameter optimization)
    """
    setup_environment()
    
    # Print resolved config if debug
    if cfg.is_debug:
        logger.info("Resolved configuration:")
        logger.info(OmegaConf.to_yaml(cfg))
    
    # Validate and summarize
    validate_config(cfg)
    print_config_summary(cfg)
    
    # Convert to dict for trainer compatibility
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    
    # Import training components
    from starVLA.training.lora_utils import (
        create_lora_config_from_dict,
        apply_lora_to_model,
        TrainingMode,
    )
    from starVLA.model.framework import build_framework
    from starVLA.dataloader.uav import get_uav_dataset, build_uav_dataloader
    from starVLA.losses import LossManager, LossConfig
    from starVLA.metrics import TrajectoryMetrics
    
    # Setup directories
    output_dir = Path(cfg.run_root_dir) / cfg.run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = output_dir / "checkpoints"
    checkpoints_dir.mkdir(exist_ok=True)
    
    # Save config
    config_path = output_dir / "config.yaml"
    OmegaConf.save(cfg, config_path)
    logger.info(f"Saved config to {config_path}")
    
    # Set seed
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
    
    # Build model
    logger.info("Building model...")
    model = build_framework(cfg_dict)
    
    # Apply LoRA if enabled
    if cfg.lora.use_lora:
        logger.info("Applying LoRA...")
        lora_config = create_lora_config_from_dict(OmegaConf.to_container(cfg.lora))
        model = apply_lora_to_model(model, lora_config, verbose=True)
    
    # Build dataset and dataloader
    logger.info("Building dataset...")
    train_dataset, val_dataset = get_uav_dataset(
        data_root=cfg.datasets.vla_data.data_root_dir,
        input_mode=cfg.datasets.vla_data.input_mode,
        output_mode=cfg.datasets.vla_data.output_mode,
        horizon=cfg.datasets.vla_data.horizon,
        dt=cfg.datasets.vla_data.dt,
        instr_type=cfg.datasets.vla_data.instr_type,
        normalize=cfg.datasets.vla_data.normalize,
        train_ratio=cfg.datasets.vla_data.train_ratio,
    )
    
    train_dataloader = build_uav_dataloader(
        train_dataset,
        batch_size=cfg.datasets.vla_data.per_device_batch_size,
        num_workers=cfg.datasets.vla_data.num_workers,
        shuffle=True,
    )
    
    val_dataloader = build_uav_dataloader(
        val_dataset,
        batch_size=cfg.datasets.vla_data.per_device_batch_size,
        num_workers=cfg.datasets.vla_data.num_workers,
        shuffle=False,
    )
    
    # Build loss manager
    logger.info("Building loss manager...")
    loss_manager = LossManager(
        output_mode=cfg.loss_config.output_mode,
        dt=cfg.loss_config.dt,
        config=LossConfig(**OmegaConf.to_container(cfg.loss_config)),
    )
    
    # Build metrics
    metrics = TrajectoryMetrics(
        ndtw_threshold=cfg.metrics_config.ndtw_threshold,
    )
    
    # Import and run trainer
    logger.info("Starting training...")
    from starVLA.training.train_uav_vla import UAVVLATrainer
    
    trainer = UAVVLATrainer(
        cfg=cfg_dict,
        model=model,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        loss_manager=loss_manager,
        metrics=metrics,
        output_dir=output_dir,
    )
    
    # Train
    best_metric = trainer.train()
    
    logger.info(f"Training complete. Best {cfg.metrics_config.primary_metric}: {best_metric:.4f}")
    
    return best_metric


if __name__ == "__main__":
    main()

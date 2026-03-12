"""
Depth-Expert集成模块
Depth-Expert Integration Module

提供Depth-Expert与UAV-VLA训练流程的集成功能
"""

import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple
from pathlib import Path

from starVLA.model.modules.depth_expert import (
    DiTVQVAE,
    DepthExpert,
    CosineDepthLossScheduler,
    compute_depth_expert_loss,
)


class DepthExpertWrapper(nn.Module):
    """
    Depth-Expert包装器，集成到VLA训练流程

    功能:
    1. 管理预训练的DiT-based VQ-VAE (冻结)
    2. 管理可训练的Depth-Expert模块
    3. 提供统一的前向传播接口
    4. 计算深度损失
    """

    def __init__(
        self,
        vqvae_checkpoint: Optional[str] = None,
        rgb_dim: int = 2048,
        depth_dim: int = 512,
        num_depth_tokens: int = 16,
        num_codebook_entries: int = 512,
        num_layers: int = 3,
        num_heads: int = 8,
        dropout: float = 0.1,
        use_time_conditioning: bool = False,
        device: str = "cuda",
    ):
        super().__init__()
        self.device = device
        self.use_time_conditioning = use_time_conditioning

        # 初始化DiT-based VQ-VAE (如果提供checkpoint则加载，否则随机初始化)
        self.vqvae = DiTVQVAE(
            image_size=224,
            patch_size=16,
            in_channels=1,
            hidden_dim=depth_dim,
            num_layers=6,
            num_heads=8,
            num_embeddings=num_codebook_entries,
            use_time_conditioning=use_time_conditioning,
        ).to(device)

        # 加载预训练权重（如果提供）
        if vqvae_checkpoint and Path(vqvae_checkpoint).exists():
            checkpoint = torch.load(vqvae_checkpoint, map_location=device)
            self.vqvae.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded VQ-VAE checkpoint from {vqvae_checkpoint}")
        else:
            print("VQ-VAE initialized with random weights (no checkpoint provided)")

        # 冻结VQ-VAE参数
        self.vqvae.eval()
        for param in self.vqvae.parameters():
            param.requires_grad = False

        # 初始化Depth-Expert (可训练)
        self.depth_expert = DepthExpert(
            rgb_dim=rgb_dim,
            depth_dim=depth_dim,
            num_depth_tokens=num_depth_tokens,
            num_codebook_entries=num_codebook_entries,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
        ).to(device)

        print(f"Initialized Depth-Expert with {num_depth_tokens} tokens")

    def forward(
        self,
        rgb_features: torch.Tensor,
        depth_images: Optional[torch.Tensor] = None,
        timesteps: Optional[torch.Tensor] = None,
        causal_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        前向传播

        Args:
            rgb_features: VLM输出的RGB特征 [B, L, rgb_dim]
            depth_images: 深度图 [B, 1, H, W] (训练时需要)
            timesteps: 时间戳 [B] (如果use_time_conditioning=True)
            causal_mask: 因果掩码 [L, L]

        Returns:
            dict with keys:
                - depth_features: 深度特征 [B, num_depth_tokens, depth_dim]
                - depth_logits: 预测的codebook索引logits [B, num_depth_tokens, num_codebook_entries]
                - target_indices: 目标codebook索引 [B, num_depth_tokens] (训练时)
        """
        # Depth-Expert预测深度token
        depth_features, depth_logits = self.depth_expert(
            rgb_features,
            causal_mask=causal_mask,
        )

        result = {
            "depth_features": depth_features,
            "depth_logits": depth_logits,
        }

        # 训练时：使用VQ-VAE提取目标indices
        if self.training and depth_images is not None:
            with torch.no_grad():
                # 编码深度图为离散token
                z_q, vq_loss, indices = self.vqvae.encode(depth_images, timesteps)
                # 取前num_depth_tokens个token
                target_indices = indices[:, :self.depth_expert.num_depth_tokens]
                result["target_indices"] = target_indices

        return result


class DepthExpertTrainingManager:
    """
    Depth-Expert训练管理器

    功能:
    1. 管理深度损失调度器
    2. 计算深度损失
    3. 跟踪训练步数
    """

    def __init__(
        self,
        max_weight: float = 1.0,
        min_weight: float = 0.1,
        warmup_steps: int = 1000,
        total_steps: int = 10000,
    ):
        self.scheduler = CosineDepthLossScheduler(
            max_weight=max_weight,
            min_weight=min_weight,
            warmup_steps=warmup_steps,
            total_steps=total_steps,
        )
        self.current_step = 0

    def compute_loss(
        self,
        depth_logits: torch.Tensor,
        target_indices: torch.Tensor,
    ) -> Tuple[torch.Tensor, float]:
        """
        计算深度损失

        Args:
            depth_logits: 预测的logits [B, num_tokens, num_codebook_entries]
            target_indices: 目标indices [B, num_tokens]

        Returns:
            loss: 深度损失
            weight: 当前步的损失权重
        """
        weight = self.scheduler.get_weight(self.current_step)
        loss = compute_depth_expert_loss(depth_logits, target_indices, loss_weight=weight)
        return loss, weight

    def step(self):
        """更新训练步数"""
        self.current_step += 1

    def get_current_weight(self) -> float:
        """获取当前步的损失权重"""
        return self.scheduler.get_weight(self.current_step)


def create_depth_expert_wrapper(cfg, device: str = "cuda") -> Optional[DepthExpertWrapper]:
    """
    从配置创建Depth-Expert包装器

    Args:
        cfg: 训练配置
        device: 设备

    Returns:
        DepthExpertWrapper或None (如果未启用)
    """
    depth_cfg = cfg.get("depth_expert", {})

    if not depth_cfg.get("enabled", False):
        return None

    wrapper = DepthExpertWrapper(
        vqvae_checkpoint=depth_cfg.get("pretrained_encoder"),
        rgb_dim=depth_cfg.get("rgb_dim", 2048),
        depth_dim=depth_cfg.get("depth_dim", 512),
        num_depth_tokens=depth_cfg.get("num_depth_tokens", 16),
        num_codebook_entries=depth_cfg.get("num_codebook_entries", 512),
        num_layers=depth_cfg.get("num_layers", 3),
        num_heads=depth_cfg.get("num_heads", 8),
        dropout=depth_cfg.get("dropout", 0.1),
        use_time_conditioning=depth_cfg.get("use_time_conditioning", False),
        device=device,
    )

    return wrapper


def create_depth_loss_manager(cfg) -> Optional[DepthExpertTrainingManager]:
    """
    从配置创建深度损失管理器

    Args:
        cfg: 训练配置

    Returns:
        DepthExpertTrainingManager或None (如果未启用)
    """
    depth_cfg = cfg.get("depth_expert", {})

    if not depth_cfg.get("enabled", False):
        return None

    scheduler_cfg = cfg.get("depth_loss_scheduler", {})

    manager = DepthExpertTrainingManager(
        max_weight=scheduler_cfg.get("max_weight", 1.0),
        min_weight=scheduler_cfg.get("min_weight", 0.1),
        warmup_steps=scheduler_cfg.get("warmup_steps", 1000),
        total_steps=cfg.trainer.get("max_train_steps", 10000),
    )

    return manager

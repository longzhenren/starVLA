#!/usr/bin/env python3
"""
VQ-VAE预训练脚本 - 分批加载策略
每次加载2个parquet文件到内存，训练后释放
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import wandb
from PIL import Image
import numpy as np
import pandas as pd
import io
import gc

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from starVLA.model.modules.depth_expert import DiTVQVAE

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class InMemoryDepthDataset(Dataset):
    """内存中的深度图数据集"""
    def __init__(self, depth_images, image_size=224):
        self.depth_images = depth_images  # List of PIL Images or tensors
        self.image_size = image_size

    def __len__(self):
        return len(self.depth_images)

    def __getitem__(self, idx):
        depth_img = self.depth_images[idx]

        # 如果是PIL Image，转换为tensor
        if isinstance(depth_img, Image.Image):
            depth_img = depth_img.resize((self.image_size, self.image_size), Image.BILINEAR)
            depth = np.array(depth_img, dtype=np.float32) / 255.0
            depth = torch.from_numpy(depth).unsqueeze(0)  # [1, H, W]
        else:
            depth = depth_img

        return depth


def load_parquet_batch(parquet_files, batch_size=2):
    """加载一批parquet文件的深度图到内存"""
    depth_images = []

    for parquet_file in parquet_files[:batch_size]:
        try:
            logger.info(f"Loading {parquet_file.name}...")
            df = pd.read_parquet(parquet_file, columns=['depth_image'])

            for idx, row in df.iterrows():
                depth_struct = row['depth_image']
                if depth_struct is not None and 'bytes' in depth_struct:
                    depth_bytes = depth_struct['bytes']
                    depth_img = Image.open(io.BytesIO(depth_bytes)).convert('L')
                    depth_images.append(depth_img)

            logger.info(f"Loaded {len(df)} images from {parquet_file.name}")
        except Exception as e:
            logger.warning(f"Failed to load {parquet_file.name}: {e}")

    return depth_images


def train_vqvae(
    data_root: str,
    output_dir: str,
    image_size: int = 224,
    hidden_dim: int = 512,
    num_layers: int = 6,
    num_embeddings: int = 512,
    batch_size: int = 32,
    num_workers: int = 8,
    num_epochs: int = 100,
    learning_rate: float = 1e-4,
    device: str = "cuda",
    use_wandb: bool = True,
    save_interval: int = 10,
    parquet_batch_size: int = 2,  # 每次加载2个parquet文件
):
    """训练VQ-VAE - 分批加载策略"""

    # 创建输出目录
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 初始化WandB
    if use_wandb:
        wandb.init(
            project="uav-vla-vqvae",
            name="vqvae_pretrain_batch",
            config={
                "image_size": image_size,
                "hidden_dim": hidden_dim,
                "num_layers": num_layers,
                "num_embeddings": num_embeddings,
                "batch_size": batch_size,
                "num_epochs": num_epochs,
                "learning_rate": learning_rate,
                "parquet_batch_size": parquet_batch_size,
            }
        )

    # 收集所有parquet文件
    data_root = Path(data_root)
    parquet_files = sorted(data_root.glob("train-*.parquet"))
    logger.info(f"Found {len(parquet_files)} parquet files")

    # 创建模型
    model = DiTVQVAE(
        image_size=image_size,
        patch_size=16,
        in_channels=1,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_heads=8,
        mlp_ratio=4.0,
        dropout=0.1,
        num_embeddings=num_embeddings,
        commitment_cost=0.25,
        use_time_conditioning=False,
    ).to(device)

    # 优化器和调度器
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)

    # 计算总步数（估算）
    total_steps = num_epochs * len(parquet_files) // parquet_batch_size * 1000  # 估算
    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps)

    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    logger.info(f"Parquet files: {len(parquet_files)}")
    logger.info(f"Parquet batch size: {parquet_batch_size}")

    # 训练循环
    global_step = 0
    best_loss = float('inf')

    for epoch in range(num_epochs):
        model.train()
        epoch_recon_loss = 0.0
        epoch_vq_loss = 0.0
        epoch_total_loss = 0.0
        epoch_batches = 0

        # 分批处理parquet文件
        for file_idx in range(0, len(parquet_files), parquet_batch_size):
            batch_files = parquet_files[file_idx:file_idx + parquet_batch_size]

            logger.info(f"Epoch {epoch+1}/{num_epochs} - Processing files {file_idx+1}-{file_idx+len(batch_files)}/{len(parquet_files)}")

            # 加载这批parquet文件到内存
            depth_images = load_parquet_batch(batch_files, parquet_batch_size)

            if len(depth_images) == 0:
                logger.warning(f"No images loaded from files {file_idx+1}-{file_idx+len(batch_files)}")
                continue

            logger.info(f"Loaded {len(depth_images)} images into memory")

            # 创建临时数据集和数据加载器
            temp_dataset = InMemoryDepthDataset(depth_images, image_size)
            temp_dataloader = DataLoader(
                temp_dataset,
                batch_size=batch_size,
                shuffle=True,
                num_workers=num_workers,
                pin_memory=True,
            )

            # 训练这批数据
            pbar = tqdm(temp_dataloader, desc=f"Epoch {epoch+1} Files {file_idx+1}-{file_idx+len(batch_files)}")
            for batch_idx, depth in enumerate(pbar):
                depth = depth.to(device)  # [B, 1, H, W]

                # 前向传播
                outputs = model(depth, timesteps=None)
                reconstructed = outputs["reconstructed"]
                vq_loss = outputs["vq_loss"]

                # 计算重建损失
                recon_loss = F.mse_loss(reconstructed, depth)

                # 总损失
                total_loss = recon_loss + vq_loss

                # 反向传播
                optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

                # 累积损失
                epoch_recon_loss += recon_loss.item()
                epoch_vq_loss += vq_loss.item()
                epoch_total_loss += total_loss.item()
                epoch_batches += 1

                # 更新进度条
                pbar.set_postfix({
                    'recon': f'{recon_loss.item():.4f}',
                    'vq': f'{vq_loss.item():.4f}',
                    'total': f'{total_loss.item():.4f}',
                })

                # 记录到WandB
                if use_wandb and global_step % 10 == 0:
                    wandb.log({
                        "train/recon_loss": recon_loss.item(),
                        "train/vq_loss": vq_loss.item(),
                        "train/total_loss": total_loss.item(),
                        "train/lr": optimizer.param_groups[0]['lr'],
                        "train/epoch": epoch,
                    }, step=global_step)

                global_step += 1

            # 释放内存
            del depth_images, temp_dataset, temp_dataloader
            gc.collect()
            torch.cuda.empty_cache()

            logger.info(f"Memory released after processing files {file_idx+1}-{file_idx+len(batch_files)}")

        # Epoch统计
        if epoch_batches > 0:
            avg_recon_loss = epoch_recon_loss / epoch_batches
            avg_vq_loss = epoch_vq_loss / epoch_batches
            avg_total_loss = epoch_total_loss / epoch_batches

            logger.info(
                f"Epoch {epoch+1}/{num_epochs} - "
                f"Recon: {avg_recon_loss:.4f}, "
                f"VQ: {avg_vq_loss:.4f}, "
                f"Total: {avg_total_loss:.4f}"
            )

            if use_wandb:
                wandb.log({
                    "epoch/recon_loss": avg_recon_loss,
                    "epoch/vq_loss": avg_vq_loss,
                    "epoch/total_loss": avg_total_loss,
                    "epoch/num": epoch,
                }, step=global_step)

            # 保存最佳模型
            if avg_total_loss < best_loss:
                best_loss = avg_total_loss
                checkpoint_path = output_dir / "best_model.pth"
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'loss': best_loss,
                }, checkpoint_path)
                logger.info(f"Saved best model to {checkpoint_path}")

        # 定期保存checkpoint
        if (epoch + 1) % save_interval == 0:
            checkpoint_path = output_dir / f"checkpoint_epoch_{epoch+1}.pth"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_total_loss if epoch_batches > 0 else float('inf'),
            }, checkpoint_path)
            logger.info(f"Saved checkpoint to {checkpoint_path}")

    logger.info("Training complete!")
    if use_wandb:
        wandb.finish()


def main():
    parser = argparse.ArgumentParser(description="Train VQ-VAE with batch loading")
    parser.add_argument("--data_root", type=str, required=True, help="Path to parquet files")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--image_size", type=int, default=224, help="Image size")
    parser.add_argument("--hidden_dim", type=int, default=512, help="Hidden dimension")
    parser.add_argument("--num_layers", type=int, default=6, help="Number of DiT layers")
    parser.add_argument("--num_embeddings", type=int, default=512, help="Codebook size")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--num_workers", type=int, default=8, help="Number of workers")
    parser.add_argument("--num_epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--save_interval", type=int, default=10, help="Save interval")
    parser.add_argument("--parquet_batch_size", type=int, default=2, help="Number of parquet files to load at once")

    args = parser.parse_args()

    train_vqvae(
        data_root=args.data_root,
        output_dir=args.output_dir,
        image_size=args.image_size,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_embeddings=args.num_embeddings,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        save_interval=args.save_interval,
        parquet_batch_size=args.parquet_batch_size,
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
VQ-VAE预训练脚本
Pre-training script for DiT-based VQ-VAE on depth images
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

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from starVLA.model.modules.depth_expert import DiTVQVAE

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DepthImageDataset(Dataset):
    """深度图数据集 - 直接从parquet按需读取"""
    def __init__(self, data_root: str, image_size: int = 224):
        self.data_root = Path(data_root)
        self.image_size = image_size

        import pandas as pd

        # 收集所有parquet文件和样本索引
        self.sample_indices = []  # [(parquet_file, row_idx), ...]

        parquet_files = sorted(self.data_root.glob("train-*.parquet"))
        logger.info(f"Found {len(parquet_files)} parquet files")

        for parquet_file in parquet_files:
            try:
                # 只读取metadata获取行数
                df = pd.read_parquet(parquet_file, columns=['task_id'])
                num_rows = len(df)

                # 记录每个样本的位置
                for row_idx in range(num_rows):
                    self.sample_indices.append((str(parquet_file), row_idx))

                logger.info(f"Indexed {num_rows} samples from {parquet_file.name}")
            except Exception as e:
                logger.warning(f"Skipped {parquet_file.name}: {e}")

        logger.info(f"Total depth images: {len(self.sample_indices)}")

        # 缓存最近读取的parquet文件
        self._cache = {}
        self._cache_size = 5  # 缓存最近5个文件

    def __len__(self):
        return len(self.sample_indices)

    def _load_parquet(self, parquet_file: str):
        """加载parquet文件到缓存"""
        import pandas as pd

        if parquet_file not in self._cache:
            # 只读取depth_image列
            df = pd.read_parquet(parquet_file, columns=['depth_image'])

            # 如果缓存满了，删除最旧的
            if len(self._cache) >= self._cache_size:
                oldest_key = next(iter(self._cache))
                del self._cache[oldest_key]

            self._cache[parquet_file] = df

        return self._cache[parquet_file]

    def __getitem__(self, idx):
        import io

        parquet_file, row_idx = self.sample_indices[idx]

        # 从缓存或加载parquet文件
        df = self._load_parquet(parquet_file)
        depth_struct = df.iloc[row_idx]['depth_image']

        if depth_struct is None or 'bytes' not in depth_struct:
            # 返回空白图像
            depth = torch.zeros(1, self.image_size, self.image_size)
            return depth

        depth_bytes = depth_struct['bytes']

        # 从bytes加载深度图
        depth_img = Image.open(io.BytesIO(depth_bytes)).convert('L')
        depth_img = depth_img.resize((self.image_size, self.image_size), Image.BILINEAR)

        # 转换为tensor并归一化到[0, 1]
        depth = np.array(depth_img, dtype=np.float32) / 255.0
        depth = torch.from_numpy(depth).unsqueeze(0)  # [1, H, W]

        return depth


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
):
    """训练VQ-VAE"""

    # 创建输出目录
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 初始化WandB
    if use_wandb:
        wandb.init(
            project="uav-vla-vqvae",
            name="vqvae_pretrain",
            config={
                "image_size": image_size,
                "hidden_dim": hidden_dim,
                "num_layers": num_layers,
                "num_embeddings": num_embeddings,
                "batch_size": batch_size,
                "num_epochs": num_epochs,
                "learning_rate": learning_rate,
            }
        )

    # 创建数据集和数据加载器
    dataset = DepthImageDataset(data_root, image_size)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )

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
        use_time_conditioning=False,  # 不使用时间条件
    ).to(device)

    # 优化器和调度器
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs * len(dataloader))

    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    logger.info(f"Training samples: {len(dataset)}")
    logger.info(f"Batch size: {batch_size}")
    logger.info(f"Steps per epoch: {len(dataloader)}")

    # 训练循环
    global_step = 0
    best_loss = float('inf')

    for epoch in range(num_epochs):
        model.train()
        epoch_recon_loss = 0.0
        epoch_vq_loss = 0.0
        epoch_total_loss = 0.0

        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}")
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

        # Epoch统计
        avg_recon_loss = epoch_recon_loss / len(dataloader)
        avg_vq_loss = epoch_vq_loss / len(dataloader)
        avg_total_loss = epoch_total_loss / len(dataloader)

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
            }, step=global_step)

        # 保存checkpoint
        if (epoch + 1) % save_interval == 0 or avg_total_loss < best_loss:
            checkpoint_path = output_dir / f"vqvae_epoch{epoch+1}.pth"
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'loss': avg_total_loss,
            }, checkpoint_path)
            logger.info(f"Saved checkpoint: {checkpoint_path}")

            if avg_total_loss < best_loss:
                best_loss = avg_total_loss
                best_path = output_dir / "vqvae_best.pth"
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'loss': best_loss,
                }, best_path)
                logger.info(f"Saved best checkpoint: {best_path} (loss: {best_loss:.4f})")

    # 保存最终模型
    final_path = output_dir / "vqvae_final.pth"
    torch.save({
        'epoch': num_epochs,
        'model_state_dict': model.state_dict(),
        'loss': avg_total_loss,
    }, final_path)
    logger.info(f"Saved final checkpoint: {final_path}")

    if use_wandb:
        wandb.finish()

    logger.info("Training completed!")


def main():
    parser = argparse.ArgumentParser(description="Train VQ-VAE on depth images")
    parser.add_argument("--data_root", type=str, required=True, help="Root directory of depth images")
    parser.add_argument("--output_dir", type=str, default="outputs/vqvae_pretrain", help="Output directory")
    parser.add_argument("--image_size", type=int, default=224, help="Image size")
    parser.add_argument("--hidden_dim", type=int, default=512, help="Hidden dimension")
    parser.add_argument("--num_layers", type=int, default=6, help="Number of transformer layers")
    parser.add_argument("--num_embeddings", type=int, default=512, help="Codebook size")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--num_workers", type=int, default=8, help="Number of data loading workers")
    parser.add_argument("--num_epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--device", type=str, default="cuda", help="Device")
    parser.add_argument("--no_wandb", action="store_true", help="Disable WandB logging")
    parser.add_argument("--save_interval", type=int, default=10, help="Save checkpoint every N epochs")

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
        device=args.device,
        use_wandb=not args.no_wandb,
        save_interval=args.save_interval,
    )


if __name__ == "__main__":
    main()

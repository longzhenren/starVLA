"""
深度信息引入训练流程
Depth Information Integration Training Pipeline

两阶段训练：
1. 预训练DiT深度编码器（自监督）
2. 主训练：集成Depth-Expert到UAV-VLA
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Dict, Optional
import json

from starVLA.model.modules.depth_expert import (
    DiTDepthEncoder,
    DepthExpert,
    CosineDepthLossScheduler,
    compute_depth_expert_loss,
)


class DepthEncoderPretrainer:
    """
    阶段1：预训练DiT深度编码器
    在全部数据集的深度图和时间步上进行自监督训练
    """
    def __init__(
        self,
        model: DiTDepthEncoder,
        data_dir: str,
        output_dir: str = "outputs/depth_encoder_pretrain",
        learning_rate: float = 1e-4,
        batch_size: int = 32,
        num_epochs: int = 10,
        device: str = "cuda",
    ):
        self.model = model.to(device)
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 优化器
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=1e-4,
        )

        # 学习率调度器
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=num_epochs,
            eta_min=1e-6,
        )

        self.batch_size = batch_size
        self.num_epochs = num_epochs

        # 加载数据集
        from starVLA.dataloader.hf_uav_dataset import HFUAVDataset, HFUAVDatasetConfig

        config = HFUAVDatasetConfig(
            data_dir=data_dir,
            split="train",
            streaming=True,
            per_device_batch_size=batch_size,
            use_depth=True,
            horizon=1,  # 只需要单帧深度图
        )
        self.dataset = HFUAVDataset(config)

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        dataloader = DataLoader(
            self.dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=4,
        )

        for batch_idx, batch in enumerate(dataloader):
            # 提取深度图和时间戳
            depth_images = batch["depth_image"].to(self.device)  # [B, 1, H, W]
            timesteps = batch["timestep"].to(self.device)  # [B]

            # 前向传播
            reconstructed, embeddings = self.model(depth_images, timesteps)

            # 计算重建损失
            loss = nn.functional.mse_loss(reconstructed, depth_images)

            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1

            if batch_idx % 100 == 0:
                print(f"Epoch {epoch}, Batch {batch_idx}, Loss: {loss.item():.4f}")

        avg_loss = total_loss / num_batches
        return {"loss": avg_loss}

    def train(self):
        """完整训练流程"""
        print("=" * 60)
        print("开始预训练DiT深度编码器")
        print("=" * 60)

        best_loss = float('inf')

        for epoch in range(self.num_epochs):
            print(f"\nEpoch {epoch + 1}/{self.num_epochs}")

            # 训练
            metrics = self.train_epoch(epoch)
            print(f"Average Loss: {metrics['loss']:.4f}")

            # 学习率调度
            self.scheduler.step()

            # 保存最佳模型
            if metrics['loss'] < best_loss:
                best_loss = metrics['loss']
                self.save_checkpoint(epoch, metrics, is_best=True)

            # 定期保存
            if (epoch + 1) % 5 == 0:
                self.save_checkpoint(epoch, metrics, is_best=False)

        print("\n" + "=" * 60)
        print("预训练完成！")
        print(f"最佳损失: {best_loss:.4f}")
        print(f"模型保存在: {self.output_dir}")
        print("=" * 60)

    def save_checkpoint(self, epoch: int, metrics: Dict, is_best: bool = False):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'metrics': metrics,
        }

        if is_best:
            path = self.output_dir / "best_model.pt"
            print(f"保存最佳模型到: {path}")
        else:
            path = self.output_dir / f"checkpoint_epoch_{epoch + 1}.pt"

        torch.save(checkpoint, path)


class DepthExpertIntegration:
    """
    阶段2：集成Depth-Expert到UAV-VLA主训练
    """
    def __init__(
        self,
        depth_encoder_checkpoint: str,
        vla_model: nn.Module,
        depth_expert: DepthExpert,
        loss_scheduler: CosineDepthLossScheduler,
        device: str = "cuda",
    ):
        self.device = device

        # 加载预训练的深度编码器（冻结参数）
        self.depth_encoder = DiTDepthEncoder().to(device)
        checkpoint = torch.load(depth_encoder_checkpoint, map_location=device)
        self.depth_encoder.load_state_dict(checkpoint['model_state_dict'])
        self.depth_encoder.eval()
        for param in self.depth_encoder.parameters():
            param.requires_grad = False

        # Depth-Expert（可训练）
        self.depth_expert = depth_expert.to(device)

        # VLA主模型
        self.vla_model = vla_model.to(device)

        # 损失调度器
        self.loss_scheduler = loss_scheduler

        self.current_step = 0

    def forward_with_depth_expert(
        self,
        batch: Dict,
        training: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        集成Depth-Expert的前向传播

        流程：
        1. VLM处理RGB图像 → rgb_features
        2. Depth-Expert从rgb_features预测depth_tokens
        3. 拼接depth_tokens到rgb_features
        4. Action Head处理增强后的特征
        """
        # 1. VLM前向传播
        rgb_images = batch["image"]
        instructions = batch["lang"]

        # 获取VLM输出（在Action Head之前）
        with torch.no_grad() if not training else torch.enable_grad():
            vlm_outputs = self.vla_model.qwen_vl_interface(
                images=rgb_images,
                instructions=instructions,
            )
            rgb_features = vlm_outputs["hidden_states"]  # [B, L, rgb_dim]

        # 2. Depth-Expert预测深度token
        depth_tokens, depth_logits = self.depth_expert(
            rgb_features,
            causal_mask=None,  # 可选：添加因果掩码
        )

        # 3. 拼接深度token到RGB特征
        # 方式1：直接拼接
        enhanced_features = torch.cat([rgb_features, depth_tokens], dim=1)

        # 方式2：加权融合（可选）
        # enhanced_features = rgb_features + self.fusion_weight * depth_tokens

        # 4. Action Head处理
        action_outputs = self.vla_model.action_model(
            vl_embs=enhanced_features,
            actions=batch["action"],
            state=batch.get("state", None),
        )

        # 5. 计算深度损失（如果在训练模式）
        depth_loss = None
        if training and "depth_image" in batch:
            # 使用预训练的深度编码器提取目标嵌入
            with torch.no_grad():
                depth_images = batch["depth_image"]
                timesteps = batch["timestep"]
                _, target_depth_embeddings = self.depth_encoder(depth_images, timesteps)
                # 取前num_depth_tokens个token
                target_depth_embeddings = target_depth_embeddings[:, :self.depth_expert.num_depth_tokens, :]

            # 计算深度损失
            depth_loss_weight = self.loss_scheduler.get_weight(self.current_step)
            depth_loss = compute_depth_expert_loss(
                depth_logits,
                target_depth_embeddings,
                loss_weight=depth_loss_weight,
            )

        return {
            "action_outputs": action_outputs,
            "depth_loss": depth_loss,
            "depth_loss_weight": depth_loss_weight if training else 0.0,
        }

    def compute_total_loss(
        self,
        outputs: Dict,
        batch: Dict,
    ) -> Dict[str, torch.Tensor]:
        """
        计算总损失 = 主任务损失 + 深度损失

        Args:
            outputs: forward_with_depth_expert的输出
            batch: 数据批次
        Returns:
            losses: 包含各项损失的字典
        """
        # 主任务损失（轨迹预测）
        action_loss = outputs["action_outputs"]["loss"]

        # 深度损失
        depth_loss = outputs["depth_loss"]

        # 总损失
        if depth_loss is not None:
            total_loss = action_loss + depth_loss
        else:
            total_loss = action_loss

        return {
            "total_loss": total_loss,
            "action_loss": action_loss,
            "depth_loss": depth_loss if depth_loss is not None else torch.tensor(0.0),
            "depth_loss_weight": outputs.get("depth_loss_weight", 0.0),
        }

    def step(self):
        """更新训练步数"""
        self.current_step += 1


def create_depth_expert_config(
    best_lr: float = 2e-4,
    best_warmup: int = 200,
) -> Dict:
    """
    创建集成Depth-Expert的训练配置

    Args:
        best_lr: Phase 1+2找到的最佳学习率
        best_warmup: Phase 1+2找到的最佳warmup步数
    Returns:
        config: 训练配置字典
    """
    config = {
        "run_id": "uav_vla_depth_expert",
        "run_root_dir": "outputs/depth_expert_training",

        # 使用最佳超参数
        "trainer": {
            "learning_rate": {
                "base": best_lr,
                "action_model": best_lr,
                "depth_expert": best_lr * 0.5,  # Depth-Expert使用较小学习率
            },
            "num_warmup_steps": best_warmup,
            "max_train_steps": 10000,
            "eval_interval": 2000,
        },

        # Depth-Expert配置
        "depth_expert": {
            "enabled": True,
            "pretrained_encoder": "outputs/depth_encoder_pretrain/best_model.pt",
            "rgb_dim": 2048,
            "depth_dim": 512,
            "num_depth_tokens": 16,
            "num_layers": 3,
        },

        # 深度损失调度
        "depth_loss_scheduler": {
            "max_weight": 1.0,
            "min_weight": 0.1,
            "warmup_steps": 1000,
            "total_steps": 10000,
        },

        # 数据配置
        "datasets": {
            "use_depth": True,
            "depth_normalization": "minmax",
        },
    }

    return config


# 使用示例
if __name__ == "__main__":
    # 阶段1：预训练DiT深度编码器
    print("阶段1：预训练DiT深度编码器")
    dit_encoder = DiTDepthEncoder(
        image_size=224,
        patch_size=16,
        hidden_dim=512,
        num_layers=6,
    )

    pretrainer = DepthEncoderPretrainer(
        model=dit_encoder,
        data_dir="/media/user/APP/parquet_files/",
        output_dir="outputs/depth_encoder_pretrain",
        learning_rate=1e-4,
        batch_size=32,
        num_epochs=10,
    )

    # pretrainer.train()  # 取消注释以运行预训练

    # 阶段2：集成Depth-Expert到主训练
    print("\n阶段2：集成Depth-Expert到主训练")

    # 创建配置
    config = create_depth_expert_config(
        best_lr=2e-4,  # 从Phase 1+2获得
        best_warmup=200,
    )

    print("配置已创建:")
    print(json.dumps(config, indent=2))

    print("\n下一步:")
    print("1. 运行DiT深度编码器预训练:")
    print("   python -m starVLA.model.modules.depth_expert_training")
    print("2. 修改train_uav_vla.py集成Depth-Expert")
    print("3. 启动主训练:")
    print("   bash scripts/train_with_depth_expert.sh")

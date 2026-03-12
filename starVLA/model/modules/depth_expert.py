"""
深度信息引入模块 - 正确版本
Depth Information Integration Module - Correct Version

架构：
1. DiT-based VQ-VAE：独立预训练的表征提取器（深度图→离散token）
2. Depth-Expert：端到端联合训练的可插拔模块（VLM后、Action Head前）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple, Dict


class SinusoidalPositionalEncoding(nn.Module):
    """时间步位置编码"""
    def __init__(self, dim: int, max_period: int = 10000):
        super().__init__()
        self.dim = dim
        self.max_period = max_period

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        """
        Args:
            timesteps: [B] 相对于开始时间的时间戳
        Returns:
            [B, dim] 位置编码
        """
        half_dim = self.dim // 2
        freqs = torch.exp(
            -math.log(self.max_period) * torch.arange(half_dim, device=timesteps.device) / half_dim
        )
        args = timesteps[:, None] * freqs[None, :]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return embedding


class VectorQuantizer(nn.Module):
    """
    Vector Quantization层 - 使用EMA更新（VQ-VAE原论文推荐）
    将连续表征量化为离散codebook

    参考: Neural Discrete Representation Learning (van den Oord et al., 2017)
    使用指数移动平均(EMA)更新codebook，比梯度更新更稳定
    """
    def __init__(
        self,
        num_embeddings: int = 512,  # codebook大小
        embedding_dim: int = 512,
        commitment_cost: float = 0.25,
        decay: float = 0.99,  # EMA衰减系数
        epsilon: float = 1e-5,  # 数值稳定性
    ):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.commitment_cost = commitment_cost
        self.decay = decay
        self.epsilon = epsilon

        # Codebook embeddings (通过EMA更新，不通过梯度)
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding.weight.data.uniform_(-1.0 / num_embeddings, 1.0 / num_embeddings)

        # EMA统计量 (使用buffer，不是参数，不会被优化器更新)
        self.register_buffer('cluster_size', torch.zeros(num_embeddings))
        self.register_buffer('embed_avg', self.embedding.weight.data.clone())

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            z: [B, N, D] 连续表征
        Returns:
            z_q: [B, N, D] 量化后的表征
            loss: VQ损失（只有commitment loss）
            indices: [B, N] codebook索引
        """
        # Flatten
        z_flattened = z.reshape(-1, self.embedding_dim)  # [B*N, D]

        # 计算距离
        distances = (
            torch.sum(z_flattened ** 2, dim=1, keepdim=True)
            + torch.sum(self.embedding.weight ** 2, dim=1)
            - 2 * torch.matmul(z_flattened, self.embedding.weight.t())
        )  # [B*N, num_embeddings]

        # 找到最近的codebook entry
        indices = torch.argmin(distances, dim=1)  # [B*N]
        encodings = F.one_hot(indices, self.num_embeddings).float()  # [B*N, num_embeddings]

        # 量化
        z_q = torch.matmul(encodings, self.embedding.weight)  # [B*N, D]
        z_q = z_q.reshape(z.shape)  # [B, N, D]

        # EMA更新codebook（只在训练模式）
        if self.training:
            with torch.no_grad():
                # 更新cluster_size: N_i = decay * N_i + (1 - decay) * n_i
                encodings_sum = encodings.sum(0)  # [num_embeddings]
                self.cluster_size.mul_(self.decay).add_(encodings_sum, alpha=1 - self.decay)

                # 更新embed_avg: m_i = decay * m_i + (1 - decay) * sum(z_e)
                embed_sum = z_flattened.t() @ encodings  # [D, num_embeddings]
                self.embed_avg.mul_(self.decay).add_(embed_sum, alpha=1 - self.decay)

                # 归一化更新embedding: e_i = m_i / N_i
                n = self.cluster_size.sum()
                cluster_size = (
                    (self.cluster_size + self.epsilon) /
                    (n + self.num_embeddings * self.epsilon) * n
                )
                embed_normalized = self.embed_avg / cluster_size.unsqueeze(0)
                self.embedding.weight.data.copy_(embed_normalized)

        # VQ损失：只有commitment loss（让encoder输出靠近codebook）
        # 不需要codebook的梯度损失，因为codebook通过EMA更新
        e_latent_loss = F.mse_loss(z_q.detach(), z)
        loss = self.commitment_cost * e_latent_loss

        # Straight-through estimator
        z_q = z + (z_q - z).detach()

        indices = indices.reshape(z.shape[0], z.shape[1])  # [B, N]

        return z_q, loss, indices

    def get_codebook_usage(self):
        """
        分析codebook使用情况，识别dead codes

        Returns:
            dict: {
                'total_codes': int,
                'used_codes': int,
                'dead_codes': int,
                'usage_rate': float,
                'cluster_sizes': tensor [num_embeddings],
                'dead_code_indices': list of int
            }
        """
        cluster_sizes = self.cluster_size.cpu().numpy()
        threshold = cluster_sizes.mean() * 0.01  # 低于平均值1%视为dead code

        used_mask = cluster_sizes > threshold
        used_codes = used_mask.sum()
        dead_codes = self.num_embeddings - used_codes
        dead_code_indices = np.where(~used_mask)[0].tolist()

        return {
            'total_codes': self.num_embeddings,
            'used_codes': int(used_codes),
            'dead_codes': int(dead_codes),
            'usage_rate': float(used_codes / self.num_embeddings),
            'cluster_sizes': self.cluster_size,
            'dead_code_indices': dead_code_indices,
            'min_usage': float(cluster_sizes.min()),
            'max_usage': float(cluster_sizes.max()),
            'mean_usage': float(cluster_sizes.mean()),
        }


class DiTBlock(nn.Module):
    """DiT Transformer Block with time conditioning"""
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.attn = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, int(hidden_dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(hidden_dim * mlp_ratio), hidden_dim),
            nn.Dropout(dropout),
        )

        # Adaptive layer norm with time conditioning
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, 6 * hidden_dim, bias=True)
        )

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, N, D]
            time_emb: [B, D]
        """
        # AdaLN modulation
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = \
            self.adaLN_modulation(time_emb).chunk(6, dim=1)

        # Attention with modulation
        x_norm = self.norm1(x)
        x_norm = x_norm * (1 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + gate_msa.unsqueeze(1) * attn_out

        # MLP with modulation
        x_norm = self.norm2(x)
        x_norm = x_norm * (1 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(x_norm)

        return x


class DiTVQVAE(nn.Module):
    """
    DiT-based VQ-VAE表征提取器
    独立预训练，用于从深度图提取离散token表征

    输入：深度图 + 时间戳（可选）
    输出：离散token索引 + 重建深度图
    """
    def __init__(
        self,
        image_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 1,  # 深度图单通道
        hidden_dim: int = 512,
        num_layers: int = 6,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        num_embeddings: int = 512,  # codebook大小
        commitment_cost: float = 0.25,
        use_time_conditioning: bool = True,  # 是否使用时间条件
    ):
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2
        self.hidden_dim = hidden_dim
        self.use_time_conditioning = use_time_conditioning

        # Encoder: Patch embedding
        self.patch_embed = nn.Conv2d(
            in_channels, hidden_dim,
            kernel_size=patch_size, stride=patch_size
        )

        # 时间步编码（可选）
        if use_time_conditioning:
            self.time_embed = SinusoidalPositionalEncoding(hidden_dim)
            self.time_mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 4),
                nn.GELU(),
                nn.Linear(hidden_dim * 4, hidden_dim),
            )
        else:
            # 使用可学习的null时间嵌入
            self.null_time_embed = nn.Parameter(torch.zeros(1, hidden_dim))

        # Position embedding
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, hidden_dim))

        # Encoder Transformer blocks
        self.encoder_blocks = nn.ModuleList([
            DiTBlock(hidden_dim, num_heads, mlp_ratio, dropout)
            for _ in range(num_layers)
        ])

        # Vector Quantizer
        self.vq = VectorQuantizer(num_embeddings, hidden_dim, commitment_cost)

        # Decoder Transformer blocks
        self.decoder_blocks = nn.ModuleList([
            DiTBlock(hidden_dim, num_heads, mlp_ratio, dropout)
            for _ in range(num_layers)
        ])

        # Decoder head
        self.norm = nn.LayerNorm(hidden_dim)
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, patch_size * patch_size * in_channels),
        )

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        if not self.use_time_conditioning:
            nn.init.normal_(self.null_time_embed, std=0.02)

    def encode(
        self,
        depth: torch.Tensor,  # [B, 1, H, W]
        timesteps: Optional[torch.Tensor] = None,  # [B] 可选
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        编码深度图为离散token

        Args:
            depth: 深度图 [B, 1, H, W]
            timesteps: 时间戳 [B]，如果use_time_conditioning=False则可为None

        Returns:
            z_q: 量化后的表征 [B, num_patches, hidden_dim]
            vq_loss: VQ损失
            indices: codebook索引 [B, num_patches]
        """
        B = depth.shape[0]

        # Patch embedding
        x = self.patch_embed(depth)  # [B, hidden_dim, H/P, W/P]
        x = x.flatten(2).transpose(1, 2)  # [B, num_patches, hidden_dim]

        # Add position embedding
        x = x + self.pos_embed

        # Time conditioning
        if self.use_time_conditioning:
            if timesteps is None:
                raise ValueError("timesteps required when use_time_conditioning=True")
            time_emb = self.time_embed(timesteps)
            time_emb = self.time_mlp(time_emb)
        else:
            # 使用可学习的null时间嵌入
            time_emb = self.null_time_embed.expand(B, -1)

        # Encoder
        for block in self.encoder_blocks:
            x = block(x, time_emb)

        # Vector Quantization
        z_q, vq_loss, indices = self.vq(x)

        return z_q, vq_loss, indices

    def decode(
        self,
        z_q: torch.Tensor,  # [B, num_patches, hidden_dim]
        timesteps: Optional[torch.Tensor] = None,  # [B] 可选
    ) -> torch.Tensor:
        """
        从量化表征重建深度图

        Args:
            z_q: 量化后的表征 [B, num_patches, hidden_dim]
            timesteps: 时间戳 [B]，如果use_time_conditioning=False则可为None

        Returns:
            reconstructed: [B, 1, H, W]
        """
        B = z_q.shape[0]

        # Time conditioning
        if self.use_time_conditioning:
            if timesteps is None:
                raise ValueError("timesteps required when use_time_conditioning=True")
            time_emb = self.time_embed(timesteps)
            time_emb = self.time_mlp(time_emb)
        else:
            # 使用可学习的null时间嵌入
            time_emb = self.null_time_embed.expand(B, -1)

        # Decoder
        x = z_q
        for block in self.decoder_blocks:
            x = block(x, time_emb)

        # Decode to image
        x = self.norm(x)
        x = self.decoder(x)  # [B, num_patches, patch_size^2]

        # Reshape to image
        x = x.reshape(B, self.image_size // self.patch_size,
                     self.image_size // self.patch_size,
                     self.patch_size, self.patch_size, 1)
        x = x.permute(0, 5, 1, 3, 2, 4).contiguous()
        reconstructed = x.reshape(B, 1, self.image_size, self.image_size)

        return reconstructed

    def forward(
        self,
        depth: torch.Tensor,
        timesteps: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        完整的前向传播：编码→量化→解码

        Args:
            depth: 深度图 [B, 1, H, W]
            timesteps: 时间戳 [B]，如果use_time_conditioning=False则可为None

        Returns:
            dict with keys:
                - reconstructed: 重建的深度图
                - z_q: 量化后的表征
                - vq_loss: VQ损失
                - indices: codebook索引
        """
        # Encode
        z_q, vq_loss, indices = self.encode(depth, timesteps)

        # Decode
        reconstructed = self.decode(z_q, timesteps)

        return {
            "reconstructed": reconstructed,
            "z_q": z_q,
            "vq_loss": vq_loss,
            "indices": indices,
        }

    def get_codebook_embeddings(self, indices: torch.Tensor) -> torch.Tensor:
        """
        从codebook索引获取嵌入

        Args:
            indices: [B, N] codebook索引
        Returns:
            embeddings: [B, N, hidden_dim]
        """
        return self.vq.embedding(indices)


class DepthExpert(nn.Module):
    """
    可插拔的Depth-Expert模块
    端到端联合训练，位于VLM后、Action Head前

    功能：
    1. 从RGB特征预测深度token（使用预训练VQ-VAE的codebook）
    2. 使用cosine衰减策略控制深度损失权重
    3. 支持因果掩码控制可见性
    """
    def __init__(
        self,
        rgb_dim: int = 2048,  # VLM输出维度
        depth_dim: int = 512,  # VQ-VAE隐藏维度
        num_depth_tokens: int = 16,  # 深度token数量
        num_codebook_entries: int = 512,  # VQ-VAE codebook大小
        num_layers: int = 3,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_depth_tokens = num_depth_tokens
        self.num_codebook_entries = num_codebook_entries

        # RGB到深度的投影
        self.rgb_proj = nn.Linear(rgb_dim, depth_dim)

        # 可学习的深度query tokens
        self.depth_queries = nn.Parameter(torch.randn(1, num_depth_tokens, depth_dim))

        # Cross-attention layers: depth queries attend to RGB features
        self.cross_attn_layers = nn.ModuleList([
            nn.MultiheadAttention(depth_dim, num_heads, dropout=dropout, batch_first=True)
            for _ in range(num_layers)
        ])

        self.norms = nn.ModuleList([
            nn.LayerNorm(depth_dim) for _ in range(num_layers)
        ])

        # 预测codebook索引的分类头
        self.depth_predictor = nn.Linear(depth_dim, num_codebook_entries)

    def forward(
        self,
        rgb_features: torch.Tensor,  # [B, L, rgb_dim] VLM输出
        causal_mask: Optional[torch.Tensor] = None,  # 因果掩码
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            rgb_features: VLM输出的RGB特征 [B, L, rgb_dim]
            causal_mask: 因果掩码控制可见性 [L, L]
        Returns:
            depth_features: 深度特征 [B, num_depth_tokens, depth_dim]
            depth_logits: 预测的codebook索引logits [B, num_depth_tokens, num_codebook_entries]
        """
        B = rgb_features.shape[0]

        # 投影RGB特征到深度空间
        rgb_proj = self.rgb_proj(rgb_features)  # [B, L, depth_dim]

        # 扩展depth queries
        depth_queries = self.depth_queries.expand(B, -1, -1)  # [B, num_depth_tokens, depth_dim]

        # Cross-attention layers
        for cross_attn, norm in zip(self.cross_attn_layers, self.norms):
            # Depth queries attend to RGB features
            attn_out, _ = cross_attn(
                depth_queries, rgb_proj, rgb_proj,
                attn_mask=causal_mask,
            )
            depth_queries = norm(depth_queries + attn_out)

        # 预测codebook索引
        depth_logits = self.depth_predictor(depth_queries)  # [B, num_depth_tokens, num_codebook_entries]

        return depth_queries, depth_logits


class CosineDepthLossScheduler:
    """
    Cosine衰减调度器
    训练初期深度损失权重高，后期逐渐降低
    """
    def __init__(
        self,
        max_weight: float = 1.0,
        min_weight: float = 0.1,
        warmup_steps: int = 1000,
        total_steps: int = 10000,
    ):
        self.max_weight = max_weight
        self.min_weight = min_weight
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps

    def get_weight(self, step: int) -> float:
        """
        计算当前步的深度损失权重

        Args:
            step: 当前训练步数
        Returns:
            weight: 深度损失权重
        """
        if step < self.warmup_steps:
            # Warmup阶段：线性增长到max_weight
            return self.max_weight * (step / self.warmup_steps)
        else:
            # Cosine衰减阶段
            progress = (step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
            progress = min(progress, 1.0)
            cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
            return self.min_weight + (self.max_weight - self.min_weight) * cosine_decay


def compute_depth_expert_loss(
    depth_logits: torch.Tensor,  # [B, num_tokens, num_codebook_entries]
    target_indices: torch.Tensor,  # [B, num_tokens] 来自VQ-VAE的codebook索引
    loss_weight: float = 1.0,
) -> torch.Tensor:
    """
    计算Depth-Expert的交叉熵损失

    Args:
        depth_logits: Depth-Expert预测的logits
        target_indices: VQ-VAE编码的目标codebook索引
        loss_weight: 损失权重（由CosineDepthLossScheduler提供）
    Returns:
        loss: 加权后的深度损失
    """
    # 交叉熵损失
    loss = F.cross_entropy(
        depth_logits.reshape(-1, depth_logits.shape[-1]),  # [B*num_tokens, num_codebook_entries]
        target_indices.reshape(-1),  # [B*num_tokens]
    )

    return loss * loss_weight


# 使用示例
if __name__ == "__main__":
    print("=" * 60)
    print("深度信息引入模块 - 正确版本")
    print("=" * 60)
    print()

    # 1. 预训练DiT-based VQ-VAE（独立训练）
    print("阶段1：预训练DiT-based VQ-VAE")
    print("-" * 60)

    vqvae = DiTVQVAE(
        image_size=224,
        patch_size=16,
        hidden_dim=512,
        num_layers=6,
        num_embeddings=512,
    )

    # 模拟输入
    depth_images = torch.randn(4, 1, 224, 224)
    timesteps = torch.tensor([0.0, 0.2, 0.4, 0.6])

    # 前向传播
    outputs = vqvae(depth_images, timesteps)
    print(f"Reconstructed depth: {outputs['reconstructed'].shape}")
    print(f"Quantized features: {outputs['z_q'].shape}")
    print(f"Codebook indices: {outputs['indices'].shape}")
    print(f"VQ loss: {outputs['vq_loss'].item():.4f}")

    # 重建损失
    recon_loss = F.mse_loss(outputs['reconstructed'], depth_images)
    total_pretrain_loss = recon_loss + outputs['vq_loss']
    print(f"Reconstruction loss: {recon_loss.item():.4f}")
    print(f"Total pretrain loss: {total_pretrain_loss.item():.4f}")
    print()

    # 2. 端到端联合训练Depth-Expert（主训练阶段）
    print("阶段2：端到端联合训练Depth-Expert")
    print("-" * 60)

    # 冻结VQ-VAE，只用于提取target indices
    vqvae.eval()
    for param in vqvae.parameters():
        param.requires_grad = False

    # 创建Depth-Expert
    depth_expert = DepthExpert(
        rgb_dim=2048,
        depth_dim=512,
        num_depth_tokens=16,
        num_codebook_entries=512,
    )

    # 模拟VLM输出
    rgb_features = torch.randn(4, 64, 2048)

    # Depth-Expert前向传播
    depth_features, depth_logits = depth_expert(rgb_features)
    print(f"Depth features: {depth_features.shape}")
    print(f"Depth logits: {depth_logits.shape}")

    # 使用VQ-VAE提取target indices
    with torch.no_grad():
        target_outputs = vqvae(depth_images, timesteps)
        target_indices = target_outputs['indices'][:, :16]  # 取前16个token
    print(f"Target indices: {target_indices.shape}")

    # 3. 计算深度损失（使用cosine调度器）
    print()
    print("阶段3：Cosine衰减调度")
    print("-" * 60)

    scheduler = CosineDepthLossScheduler(
        max_weight=1.0,
        min_weight=0.1,
        warmup_steps=1000,
        total_steps=10000,
    )

    # 模拟不同训练步的权重
    print("训练步数 -> 深度损失权重:")
    for step in [0, 500, 1000, 3000, 5000, 10000]:
        weight = scheduler.get_weight(step)
        print(f"  Step {step:5d}: {weight:.4f}")

    # 计算损失
    depth_loss = compute_depth_expert_loss(
        depth_logits,
        target_indices,
        loss_weight=scheduler.get_weight(1000)
    )
    print(f"\nDepth expert loss (step 1000): {depth_loss.item():.4f}")

    print()
    print("=" * 60)
    print("关键点总结:")
    print("=" * 60)
    print("1. DiT-based VQ-VAE: 独立预训练，提取离散token表征")
    print("2. Depth-Expert: 端到端联合训练，预测codebook索引")
    print("3. 损失函数: 交叉熵损失（预测索引 vs 目标索引）")
    print("4. Cosine衰减: 训练初期权重高，后期逐渐降低")
    print("5. 端到端训练: VLM → Depth-Expert → Action Head 联合优化")
    print("=" * 60)

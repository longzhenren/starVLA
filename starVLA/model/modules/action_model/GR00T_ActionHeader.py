# Copyright 2025 NVIDIA Corp. and affiliates. All rights reserved.
# Modified by [Junqiu YU/ Fudan University] in [2025].
# Modification: [rm and add some connect adapter to match with starVLA, e.g., "rm "].
# Action repeat is inspired by CogACT
#
# ============================================================================
# GR00T Flow-Matching Action Head (基于 GR00T N1.5 的流匹配动作头)
# ============================================================================
#
# 本模块实现了基于 Flow Matching 的动作生成头，核心思想：
#   - 训练阶段：学习从噪声到动作的"条件速度场" (conditional velocity field)
#   - 推理阶段：从纯高斯噪声出发，通过 Euler 积分逐步去噪，生成动作序列
#
# 核心组件:
#   1. ActionEncoder: 将带噪动作 + 时间步编码为特征向量
#   2. FlowmatchingActionHead: 完整的流匹配动作头（编码器 + DiT + 解码器）
#
# 张量形状约定 (Tensor Shape Convention):
#   B = batch_size (批大小)
#   T = action_horizon (动作时间步数, 即预测未来多少步)
#   D = action_dim (动作维度, 如 PVA 模式下为 9)
#   H = hidden_size (隐藏层维度)
#   E = input_embedding_dim (DiT 的输入嵌入维度)
#   L = seq_len (VLM 输出的序列长度)
#   N = num_target_vision_tokens (可学习的未来 token 数量)
# ============================================================================



from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Beta
from transformers import PretrainedConfig
from transformers.feature_extraction_utils import BatchFeature

from starVLA.model.modules.action_model.flow_matching_head.action_encoder import (
    SinusoidalPositionalEncoding,
    swish,
)

from starVLA.model.modules.action_model.flow_matching_head.cross_attention_dit import DiT

# TODO try to meger DiT Modules with follow_match_head, they are just the same arch, but diff loss, use diffusers package will be simple

# ============================================================================
# 辅助模块: 按类别索引的线性层 / MLP
# ============================================================================
# CategorySpecificLinear: 为每个 embodiment 类别维护独立的权重矩阵
#   - W: [num_categories, input_dim, hidden_dim]  每类一组权重
#   - b: [num_categories, hidden_dim]              每类一组偏置
#   - forward: 根据 cat_ids 选取对应权重，做批量矩阵乘法 (bmm)
# ============================================================================

class CategorySpecificLinear(nn.Module):
    def __init__(self, num_categories, input_dim, hidden_dim):
        super().__init__()
        self.num_categories = num_categories
        # For each category, we have separate weights and biases.
        # 每个类别拥有独立的权重和偏置（用于多 embodiment 场景）
        self.W = nn.Parameter(0.02 * torch.randn(num_categories, input_dim, hidden_dim))
        self.b = nn.Parameter(torch.zeros(num_categories, hidden_dim))

    def forward(self, x, cat_ids):
        # cat_ids: [B] — 每个样本对应的 embodiment 类别索引
        # selected_W: [B, input_dim, hidden_dim] — 按类别索引选出的权重
        selected_W = self.W[cat_ids]
        selected_b = self.b[cat_ids]
        # import ipdb; ipdb.set_trace()
        # x: [B, T, input_dim] @ selected_W: [B, input_dim, hidden_dim] → [B, T, hidden_dim]
        return torch.bmm(x, selected_W) + selected_b.unsqueeze(1)


class CategorySpecificMLP(nn.Module):
    """按类别索引的两层 MLP: input_dim → hidden_dim → output_dim (每个类别独立权重)"""
    def __init__(self, num_categories, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.num_categories = num_categories
        self.layer1 = CategorySpecificLinear(num_categories, input_dim, hidden_dim)
        self.layer2 = CategorySpecificLinear(num_categories, hidden_dim, output_dim)

    def forward(self, x, cat_ids):
        hidden = F.relu(self.layer1(x, cat_ids))
        return self.layer2(hidden, cat_ids)


# ============================================================================
# 通用两层 MLP: input_dim → hidden_dim (ReLU) → output_dim
# 用途: state_encoder, action_decoder 等均使用此结构
# ============================================================================

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        return self.layer2(F.relu(self.layer1(x)))


# ============================================================================
# ActionEncoder — 动作编码器
# ============================================================================
# 功能: 将带噪动作序列 + Flow-Matching 时间步编码为隐藏特征
#
# 网络结构:
#   layer1: Linear(action_dim → hidden_size)           动作线性投影
#   pos_encoding: SinusoidalPositionalEncoding           正弦位置编码（用于时间步）
#   layer2: Linear(2*hidden_size → hidden_size)         拼接后的融合层
#   layer3: Linear(hidden_size → hidden_size)           最终输出投影
#
# 前向传播的张量变化流程:
#   actions: [B, T, action_dim]
#     → layer1 → a_emb: [B, T, hidden_size]
#   timesteps: [B]
#     → unsqueeze+expand → [B, T]
#     → pos_encoding → tau_emb: [B, T, hidden_size]
#   concat([a_emb, tau_emb]) → [B, T, 2*hidden_size]
#     → layer2 + swish → [B, T, hidden_size]
#     → layer3 → [B, T, hidden_size]
# ============================================================================

class ActionEncoder(nn.Module):
    def __init__(self, action_dim, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.action_dim = action_dim
        # layer1: 动作投影层，将原始动作维度映射到隐藏空间
        #   [B, T, action_dim] → [B, T, hidden_size]
        self.layer1 = nn.Linear(action_dim, hidden_size)
        # layer2: 融合层，将动作嵌入和时间步嵌入拼接后降维
        #   [B, T, 2*hidden_size] → [B, T, hidden_size]
        self.layer2 = nn.Linear(2 * hidden_size, hidden_size)
        # layer3: 最终输出投影
        #   [B, T, hidden_size] → [B, T, hidden_size]
        self.layer3 = nn.Linear(hidden_size, hidden_size)
        # pos_encoding: 正弦位置编码器，用于将离散化的时间步编码为连续向量
        #   输入: [B, T] (整数时间步) → 输出: [B, T, hidden_size]
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, actions, timesteps):
        """
        动作编码器前向传播: 将带噪动作 + 时间步融合为特征向量

        actions:   shape (B, T, action_dim)  — 带噪声的动作序列 (noisy_trajectory)
        timesteps: shape (B,)               — 离散化的 Flow-Matching 时间步 (每个样本一个标量)
        returns:   shape (B, T, hidden_size) — 编码后的动作特征
        """
        B, T, _ = actions.shape

        # ---- 第1步: 时间步扩展 ----
        # timesteps: [B] → unsqueeze → [B, 1] → expand → [B, T]
        # 将每个样本的单个时间步标量复制到所有 T 个动作时间步上
        # (同一个样本内所有动作时间步共享同一个 flow-matching 时间步 tau)
        # 1) Expand each batch's single scalar time 'tau' across all T steps
        #    so that shape => (B, T)
        #    e.g. if timesteps is (B,), replicate across T
        if timesteps.dim() == 1 and timesteps.shape[0] == B:
            # shape (B,) => (B,T)
            timesteps = timesteps.unsqueeze(1).expand(-1, T)
        else:
            raise ValueError(
                "Expected `timesteps` to have shape (B,) so we can replicate across T."
            )

        # ---- 第2步: 动作线性投影 ----
        # actions: [B, T, action_dim] → layer1 → a_emb: [B, T, hidden_size]
        # 2) Standard action MLP step for shape => (B, T, w)
        a_emb = self.layer1(actions)

        # ---- 第3步: 时间步正弦位置编码 ----
        # timesteps: [B, T] → pos_encoding → tau_emb: [B, T, hidden_size]
        # 使用正弦函数将离散时间步编码为连续特征向量，使模型感知当前去噪进度
        # 3) Get the sinusoidal encoding (B, T, w)
        tau_emb = self.pos_encoding(timesteps).to(dtype=a_emb.dtype)

        # ---- 第4步: 拼接 + 融合 ----
        # concat([a_emb, tau_emb]): [B, T, hidden_size] + [B, T, hidden_size]
        #   → [B, T, 2*hidden_size]
        # layer2: [B, T, 2*hidden_size] → [B, T, hidden_size]
        # swish 激活: 平滑非线性激活函数 swish(x) = x * sigmoid(x)
        # 4) Concat along last dim => (B, T, 2w), then layer2 => (B, T, w), swish
        x = torch.cat([a_emb, tau_emb], dim=-1)
        x = swish(self.layer2(x))

        # ---- 第5步: 最终输出投影 ----
        # layer3: [B, T, hidden_size] → [B, T, hidden_size]
        # 5) Finally W3 => (B, T, w)
        x = self.layer3(x)
        return x



# ============================================================================
# MultiEmbodimentActionEncoder — 多 embodiment 动作编码器
# ============================================================================
# 与 ActionEncoder 结构相同，但使用 CategorySpecificLinear 替代 nn.Linear，
# 使得每种 embodiment (机器人类型) 拥有独立的权重矩阵。
# 适用于 GR00T N1.5 的多机器人联合训练场景。
# UAV-VLA 项目中不使用此编码器（仅单一 UAV embodiment）。
# ============================================================================

class MultiEmbodimentActionEncoder(nn.Module):
    def __init__(self, action_dim, hidden_size, num_embodiments):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_embodiments = num_embodiments

        # 三层按类别索引的线性变换，每种 embodiment 独立权重
        # W1: R^{w x d}, W2: R^{w x 2w}, W3: R^{w x w}
        self.W1 = CategorySpecificLinear(num_embodiments, action_dim, hidden_size)  # (d -> w)
        self.W2 = CategorySpecificLinear(num_embodiments, 2 * hidden_size, hidden_size)  # (2w -> w)
        self.W3 = CategorySpecificLinear(num_embodiments, hidden_size, hidden_size)  # (w -> w)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, actions, timesteps, cat_ids):
        """
        多 embodiment 动作编码器前向传播（与 ActionEncoder 流程一致，但按 cat_ids 选权重）

        actions:   shape (B, T, action_dim)  — 带噪声的动作序列
        timesteps: shape (B,)               — 离散化的 Flow-Matching 时间步
        cat_ids:   shape (B,)               — 每个样本的 embodiment 类别索引
        returns:   shape (B, T, hidden_size) — 编码后的动作特征
        """
        B, T, _ = actions.shape

        # 第1步: 时间步扩展 [B] → [B, T]（与 ActionEncoder 相同）
        # 1) Expand each batch's single scalar time 'tau' across all T steps
        #    so that shape => (B, T)
        #    e.g. if timesteps is (B,), replicate across T
        if timesteps.dim() == 1 and timesteps.shape[0] == B:
            # shape (B,) => (B,T)
            timesteps = timesteps.unsqueeze(1).expand(-1, T)
        else:
            raise ValueError(
                "Expected `timesteps` to have shape (B,) so we can replicate across T."
            )

        # 第2步: 按 embodiment 类别选权重做动作投影 [B, T, action_dim] → [B, T, hidden_size]
        # 2) Standard action MLP step for shape => (B, T, w)
        a_emb = self.W1(actions, cat_ids)

        # 第3步: 时间步正弦位置编码 [B, T] → [B, T, hidden_size]
        # 3) Get the sinusoidal encoding (B, T, w)
        tau_emb = self.pos_encoding(timesteps).to(dtype=a_emb.dtype)

        # 第4步: 拼接 + 融合 [B, T, 2*hidden_size] → swish → [B, T, hidden_size]
        # 4) Concat along last dim => (B, T, 2w), then W2 => (B, T, w), swish
        x = torch.cat([a_emb, tau_emb], dim=-1)
        x = swish(self.W2(x, cat_ids))

        # 第5步: 最终输出投影 [B, T, hidden_size] → [B, T, hidden_size]
        # 5) Finally W3 => (B, T, w)
        x = self.W3(x, cat_ids)
        return x


# ============================================================================
# FlowmatchingActionHeadConfig — 流匹配动作头的配置类
# ============================================================================
# 继承自 HuggingFace PretrainedConfig，定义了 FlowmatchingActionHead 的所有超参数。
#
# 关键参数说明:
#   action_dim:              动作维度 (UAV-VLA: P=3, PV=6, PVA=9)
#   action_horizon:          动作预测时间步数 (即预测未来多少步)
#   hidden_size:             MLP 隐藏层维度 (state_encoder/action_decoder 中间层)
#   input_embedding_dim:     DiT 输入嵌入维度 (action_encoder 输出维度)
#   num_inference_timesteps: 推理时 Euler 积分步数 (越多越精确，越慢)
#   num_timestep_buckets:    时间步离散化桶数 (连续 t∈[0,1] → 离散 {0,...,999})
#   noise_beta_alpha/beta:   训练时 Beta 分布的参数 (控制时间步 t 的采样偏好)
#   noise_s:                 Beta 分布上界截断值 (默认 0.999，避免 t=1)
#   num_target_vision_tokens: 可学习未来 token 数量 (DiT 自注意力中的额外 token)
#   add_pos_embed:           是否为动作序列添加位置嵌入
#   diffusion_model_cfg:     DiT 模型的额外配置 (会与 DiTConfig 合并)
# ============================================================================

@dataclass
class FlowmatchingActionHeadConfig(PretrainedConfig):
    """NOTE: N1.5 uses XEmbFlowmatchingPolicyHeadConfig as action head"""

    add_pos_embed: bool = field(
        default=True, metadata={"help": "Whether to add positional embedding"}
    )
    diffusion_model_cfg: dict = field(
        default=None, metadata={"help": "Diffusion model configuration."}
    )
    input_embedding_dim: int = field(
        default=1536, metadata={"help": "Input embedding channel dimension."}
    )

    hidden_size: int = field(default=1024, metadata={"help": "Input embedding dimension."})
    max_seq_len: int = field(default=1024, metadata={"help": "Maxium Sequence Length"})
    action_dim: int = field(default=None, metadata={"help": "Action dimension."})
    action_horizon: int = field(default=None, metadata={"help": "Action horizon."})
    noise_beta_alpha: float = field(default=1.5, metadata={"help": ""})
    noise_beta_beta: float = field(default=1.0, metadata={"help": ""})
    noise_s: float = field(
        default=0.999, metadata={"help": "Flow matching noise Beta distribution s."}
    )
    num_timestep_buckets: int = field(
        default=1000, metadata={"help": "Number of timestep discretization buckets."}
    )
    num_inference_timesteps: int = field(
        default=None,
        metadata={"help": "Number of inference steps for noise diffusion."},
    )
    max_num_embodiments: int = field(default=32, metadata={"help": "Number of embodiments."})
    tune_projector: bool = field(default=True, metadata={"help": "Whether to tune the projector."})
    tune_diffusion_model: bool = field(
        default=True, metadata={"help": "Whether to tune the diffusion model."}
    )
    load_pretrained_det_decode_layer_path: str = field(
        default=None, metadata={"help": "Path to pretrained detection model."}
    )
    detection_coeff: float = field(default=1.0, metadata={"help": "Detection coefficient."})

    freeze_decode_layer: bool = field(default=False)
    expand_batch: int = field(default=None)
    use_vlln: bool = field(default=True)

    vl_self_attention_cfg: dict = field(default=None)
    num_target_vision_tokens: int = field(
        default=32, metadata={"help": "Number of target vision tokens."}
    )

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for key, value in kwargs.items():
            setattr(self, key, value)




# ============================================================================
# DiTConfig — DiT (Diffusion Transformer) 预设配置映射表
# ============================================================================
# 根据 action_model_type 字符串选择对应的 DiT 架构参数:
#   - "DiT-B" (Base):   嵌入维度 768,  注意力头 12个, 每头维度 64  → 总参数较少
#   - "DiT-L" (Large):  嵌入维度 1536, 注意力头 32个, 每头维度 48  → 总参数较多
#   - "FlowMatching":   与 DiT-L 相同配置 (GR00T N1.5 默认使用此配置)
#
# 这些参数会传给 DiT 类的构造函数，决定 Transformer 的宽度和注意力头数
# input_embedding_dim = num_attention_heads * attention_head_dim
#   DiT-B: 12 * 64 = 768
#   DiT-L: 32 * 48 = 1536
# ============================================================================

DiTConfig = {
    "DiT-B": {"input_embedding_dim": 768, "attention_head_dim": 64, "num_attention_heads": 12},
    "DiT-L": {"input_embedding_dim": 1536, "attention_head_dim": 48, "num_attention_heads": 32},
    "FlowMatching": {"input_embedding_dim": 1536, "attention_head_dim": 48, "num_attention_heads": 32},
}

# ============================================================================
# FlowmatchingActionHead — 流匹配动作头 (核心模块)
# ============================================================================
# 这是整个 GR00T 动作生成的核心模块，实现了完整的 Flow Matching 流程。
#
# 架构概览:
#   VLM隐藏状态 (vl_embs)  ──────────────────────────┐
#                                                      │ (交叉注意力 cross-attention)
#   状态 (state) → state_encoder → state_features ──┐  │
#   未来 token (learnable) → future_tokens ─────────┤  │
#   带噪动作 → action_encoder → action_features ───┘  │
#              ↓ concat                                │
#          sa_embs ──────→ DiT (自注意力 + 交叉注意力) ←┘
#              ↓
#          model_output → action_decoder → pred_actions
#              ↓
#          loss = MSE(pred_actions, velocity)  [训练]
#          或 Euler 积分更新 actions            [推理]
#
# 训练流程 (forward):
#   1. 采样噪声和时间步 t ~ Beta分布
#   2. 构造带噪轨迹: noisy = (1-t)*noise + t*actions (线性插值)
#   3. 计算目标速度场: velocity = actions - noise
#   4. 编码 → DiT 推理 → 解码 → 预测速度场
#   5. 损失 = MSE(预测速度场, 目标速度场)
#
# 推理流程 (predict_action):
#   1. 从纯高斯噪声开始: actions ~ N(0, I)
#   2. 迭代 N 步 Euler 积分: actions += dt * predicted_velocity
#   3. 得到最终去噪后的动作序列
# ============================================================================

class FlowmatchingActionHead(nn.Module):
    def __init__(
        self,
        full_config,
    ):
        """
        初始化流匹配动作头的所有子模块。

        Args:
            full_config: 完整的框架配置对象，包含 framework.action_model 子配置

        子模块说明:
            state_encoder:      状态编码器 MLP, state_dim → hidden_size → embed_dim
                                将机器人当前状态编码为 DiT 可接受的嵌入向量
                                输入: [B, 1, state_dim] → 输出: [B, 1, embed_dim]

            action_encoder:     动作编码器 (ActionEncoder 类)
                                将带噪动作序列 + 时间步编码为特征
                                输入: [B, T, action_dim] + [B] → 输出: [B, T, embed_dim]

            action_decoder:     动作解码器 MLP, DiT_output_dim → hidden_size → action_dim
                                将 DiT 输出解码回动作空间
                                输入: [B, S, DiT_output_dim] → 输出: [B, S, action_dim]
                                其中 S = 1 + N + T (state + future_tokens + action)

            future_tokens:      可学习的未来 token 嵌入表 (nn.Embedding)
                                提供额外的可学习 token，增强 DiT 的表达能力
                                权重形状: [N_future, embed_dim]

            position_embedding: 位置嵌入表 (可选, nn.Embedding)
                                为动作序列中的每个时间步添加位置信息
                                权重形状: [max_seq_len, embed_dim]

            model (DiT):        Diffusion Transformer 主体
                                包含自注意力 (sa_embs 内部) 和交叉注意力 (与 vl_embs)
                                输入: hidden_states + encoder_hidden_states
                                输出: [B, S, DiT_output_dim]
        """
        super().__init__()
        # 从全局配置中提取动作模型子配置
        config = full_config.framework.action_model
        # hidden_size: MLP 中间层维度 (state_encoder 和 action_decoder 的隐藏层)
        self.hidden_size = getattr(config, 'hidden_size', config.hidden_dim)  # @JinhuiYE - fallback to hidden_dim
        self.full_config = full_config

        # ---- 构建 DiT 模型 ----
        # 1. 从 DiTConfig 查表获取基础配置 (如 "FlowMatching" → embed_dim=1536, heads=32)
        action_model_type = config.action_model_type
        action_model_cfg = DiTConfig[action_model_type]

        # 2. 合并用户自定义的 diffusion_model_cfg (用户配置优先级更高)
        diffusion_model_cfg = getattr(config, 'diffusion_model_cfg', {})
        diffusion_model_cfg = {**action_model_cfg, **diffusion_model_cfg}
        # input_embedding_dim (E): DiT 的输入嵌入维度，也是 action_encoder 的输出维度
        self.input_embedding_dim = diffusion_model_cfg["input_embedding_dim"]  # Use merged config value
        # 3. 实例化 DiT 模型 (Diffusion Transformer with cross-attention)
        self.model = DiT(**diffusion_model_cfg)
        # action_dim (D): 动作维度 (如 PW=6, PWVA=12 等)，解码器输出的动作维度
        self.action_dim = config.action_dim
        # action_horizon (T): 预测的未来动作步数 = future_action_window_size + 1
        self.action_horizon = config.future_action_window_size + 1
        # num_inference_timesteps: 推理时 Euler 积分的步数
        self.num_inference_timesteps = config.num_inference_timesteps

        # ---- 状态编码器 ----
        # state_encoder: [B, 1, state_dim] → MLP → [B, 1, embed_dim]
        # 如果 state_dim 为 0 或 None，则不创建状态编码器 (state_features 为 None)
        self.state_encoder = MLP(
            input_dim=config.state_dim,
            hidden_dim=self.hidden_size,
            output_dim=self.input_embedding_dim,
        ) if config.state_dim else None

        # ---- 动作编码器 ----
        # action_encoder: [B, T, action_dim] + [B] → ActionEncoder → [B, T, embed_dim]
        # 将带噪动作序列和 flow-matching 时间步融合编码
        self.action_encoder = ActionEncoder(
            action_dim=config.action_dim,
            hidden_size=self.input_embedding_dim,
        )
        # ---- 动作解码器 ----
        # action_decoder: [B, S, DiT_output_dim] → MLP → [B, S, action_dim]
        # 将 DiT 输出映射回动作空间 (S = 1+N+T 或 N+T，取决于是否有 state)
        self.action_decoder = MLP(
            input_dim=self.model.config.output_dim,
            hidden_dim=self.hidden_size,
            output_dim=self.action_dim,
        )
        # ---- 可学习的未来 token ----
        # future_tokens: [N_future, embed_dim] 的嵌入表
        # 这些 token 不对应任何输入，而是作为 DiT 自注意力中的额外可学习 token，
        # 增强模型对未来轨迹的表达能力 (类似于 [CLS] token 的思想)
        self.future_tokens = nn.Embedding(config.num_target_vision_tokens, self.input_embedding_dim)
        nn.init.normal_(self.future_tokens.weight, mean=0.0, std=0.02)

        # ---- 位置嵌入 (可选) ----
        # position_embedding: [max_seq_len, embed_dim]
        # 为动作序列的每个时间步添加位置信息，使模型区分不同时间步
        if config.add_pos_embed:
            self.position_embedding = nn.Embedding(config.max_seq_len, self.input_embedding_dim)
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

        # ---- Flow-Matching 噪声调度 ----
        # beta_dist: Beta(alpha, beta) 分布，用于训练时采样时间步 t
        # 通过 Beta 分布控制时间步 t 的采样偏好:
        #   alpha=1.5, beta=1.0 → 偏向采样较大的 t 值 (即更接近纯信号的状态)
        self.beta_dist = Beta(config.noise_beta_alpha, config.noise_beta_beta)
        # num_timestep_buckets: 将连续 t∈[0,1] 离散化为 {0,1,...,999} 的桶数
        self.num_timestep_buckets = config.num_timestep_buckets
        self.config = config

    def sample_time(self, batch_size, device, dtype):
        """
        从 Beta 分布采样 Flow-Matching 时间步 t∈[0,1]。

        采样过程:
          1. sample ~ Beta(alpha, beta), 截断到 [0, noise_s]
          2. t = (noise_s - sample) / noise_s  → t∈[0,1]
        这样 t=0 表示纯噪声，t=1 表示纯信号 (接近但不等于1，因为 noise_s<1)

        Returns: [B] — 每个样本一个时间步标量
        """
        sample = self.beta_dist.sample([batch_size]).to(device, dtype=dtype).clamp(max=self.config.noise_s)
        return (self.config.noise_s - sample) / self.config.noise_s

    def prepare_input(self, batch: dict) -> BatchFeature:
        return BatchFeature(data=batch)


    def forward(self, vl_embs: torch.Tensor, actions: torch.Tensor, state: torch.Tensor = None, encoder_attention_mask=None, **kwargs):
        """
        ============================================================================
        FlowmatchingActionHead 训练前向传播 (最关键的方法)
        ============================================================================

        Flow Matching 训练核心思想:
          给定真实动作 (actions) 和随机噪声 (noise)，在它们之间做线性插值得到
          "带噪轨迹" (noisy_trajectory)，然后训练模型预测从噪声到动作的"速度场"
          (velocity = actions - noise)。

        参数:
            vl_embs: [B, seq_len, feature_dim]
                VLM (视觉语言模型) 输出的隐藏状态，包含图像和指令的融合特征。
                在 DiT 中作为 encoder_hidden_states 参与交叉注意力 (cross-attention)。

            actions: [B, T_action, D_action]
                目标动作序列 (ground truth)，即未来 T 个时间步的动作。
                对于 UAV-VLA: D_action = 3 (P), 6 (PV), 或 9 (PVA)。

            state: [B, 1, state_dim] 或 None
                当前机器人状态 (可选)。编码后作为 DiT 输入序列的第一个 token。

            encoder_attention_mask: [B, seq_len] 或 None
                VLM 输出的注意力掩码，用于屏蔽 padding token。

        返回:
            loss: 标量 — MSE(预测速度场, 目标速度场) 的均值

        ======================== 详细张量变化流程 ========================

        第1阶段: 构造带噪轨迹和目标速度场
            noise:            [B, T_action, D_action]  ← 标准高斯噪声 N(0,I)
            t:                [B] → [B, 1, 1]          ← Beta 分布采样，扩展维度用于广播
            noisy_trajectory: [B, T_action, D_action]  = (1-t)*noise + t*actions  (线性插值)
                              t=0 时为纯噪声, t=1 时为纯信号
            velocity:         [B, T_action, D_action]  = actions - noise  (条件速度场，训练目标)

        第2阶段: 编码
            t_discretized:    [B]                      ← t * num_buckets, 连续时间步离散化
            action_features:  [B, T_action, embed_dim] ← action_encoder(noisy_trajectory, t_discretized)
            state_features:   [B, 1, embed_dim]        ← state_encoder(state) (如果有 state)
            future_tokens:    [B, N_future, embed_dim] ← 可学习嵌入，expand 到 batch 维度

        第3阶段: 拼接 DiT 输入
            sa_embs (有 state): [B, 1 + N_future + T_action, embed_dim]
                = cat(state_features, future_tokens, action_features) 沿序列维度拼接
            sa_embs (无 state): [B, N_future + T_action, embed_dim]
                = cat(future_tokens, action_features)

        第4阶段: DiT 推理 (Diffusion Transformer)
            DiT 输入:
              - hidden_states = sa_embs           → DiT 自注意力 (self-attention)
              - encoder_hidden_states = vl_embs   → DiT 交叉注意力 (cross-attention)
              - timestep = t_discretized          → AdaLN 时间步调制
            model_output: [B, 1+N+T, DiT_output_dim] ← DiT 输出

        第5阶段: 解码 + 计算损失
            pred:         [B, 1+N+T, action_dim]     ← action_decoder(model_output)
            pred_actions: [B, T_action, action_dim]   ← pred[:, -T_action:, :]
                          只取最后 T_action 个位置 (即动作对应的位置)
            loss:         标量                        = MSE(pred_actions, velocity)
                          = mean((pred_actions - velocity)^2)
                          这就是 Flow Matching 的核心损失: 速度场匹配
        ====================================================================
        """
        device = vl_embs.device

        # ---- 第1阶段: 构造带噪轨迹和目标速度场 ----

        # noise: [B, T_action, D_action] — 从标准正态分布采样的噪声
        # Embed noised action trajectory.
        noise = torch.randn(actions.shape, device=actions.device, dtype=actions.dtype)
        # t: [B] — 从 Beta 分布采样的 flow-matching 时间步 (0=纯噪声, 1=纯信号)
        t = self.sample_time(actions.shape[0], device=actions.device, dtype=actions.dtype)
        # t: [B] → [B, 1, 1] — 扩展维度用于与 [B, T, D] 张量广播
        t = t[:, None, None]  # shape (B,1,1) for broadcast

        # noisy_trajectory: [B, T_action, D_action]
        # 线性插值: 当 t=0 时为纯噪声 noise, 当 t=1 时为纯动作 actions
        # 这定义了从噪声到数据的"概率路径" (probability path)
        noisy_trajectory = (1 - t) * noise + t * actions
        # velocity: [B, T_action, D_action]
        # 条件速度场 (conditional velocity field) = 数据 - 噪声
        # 这是模型需要学习预测的目标 (训练的 ground truth)
        velocity = actions - noise

        # ---- 第2阶段: 编码 ----

        # t_discretized: [B] — 将连续 t∈[0,1] 离散化为整数 {0,...,num_buckets-1}
        # 用于 ActionEncoder 的正弦位置编码和 DiT 的 AdaLN 时间步调制
        # Convert (continuous) t -> discrete if needed
        t_discretized = (t[:, 0, 0] * self.num_timestep_buckets).long()
        # action_features: [B, T_action, embed_dim] — 编码后的带噪动作特征
        action_features = self.action_encoder(noisy_trajectory, t_discretized)


        # state_features: [B, 1, embed_dim] 或 None — 编码后的当前状态
        # embed state
        # state_features = self.state_encoder(state) if state is not None else None
        
        # 2026-02-27 embed state 并复用位置编码
        if state is not None:
            state_features = self.state_encoder(state)
            if state_features.shape[1] > 1 and self.config.add_pos_embed:
                state_pos_ids = torch.arange(state_features.shape[1], dtype=torch.long, device=device)
                state_features = state_features + self.position_embedding(state_pos_ids).unsqueeze(0)
        else:
            state_features = None


        # 为动作特征添加位置嵌入 (如果启用)
        # pos_ids: [T_action] → pos_embs: [1, T_action, embed_dim] (广播到 batch)
        # Maybe add position embedding.
        if self.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

        # ---- 第3阶段: 拼接 DiT 输入序列 ----

        # future_tokens: [N_future, embed_dim] → [1, N_future, embed_dim] → [B, N_future, embed_dim]
        # 可学习的未来 token，通过 expand 扩展到 batch 维度
        # state and action embedding along sequence dimension.
        future_tokens = self.future_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1)
        # sa_embs: 沿序列维度 (dim=1) 拼接所有 DiT 自注意力的输入
        #   有 state 时: [B, 1 + N_future + T_action, embed_dim]
        #     = cat(state_features[B,1,E], future_tokens[B,N,E], action_features[B,T,E])
        #   无 state 时: [B, N_future + T_action, embed_dim]
        #     = cat(future_tokens[B,N,E], action_features[B,T,E])
        sa_embs = torch.cat((state_features, future_tokens, action_features), dim=1) \
            if state_features is not None else torch.cat((future_tokens, action_features), dim=1)

        # ---- 第4阶段: DiT 推理 ----

        # DiT (Diffusion Transformer) 执行:
        #   - 自注意力 (self-attention): sa_embs 内部各 token 之间的注意力
        #     (state_token, future_tokens, action_tokens 彼此交互)
        #   - 交叉注意力 (cross-attention): sa_embs 对 vl_embs 做注意力
        #     (动作 token 关注 VLM 的视觉+语言特征，获取任务指令和视觉信息)
        #   - AdaLN (Adaptive Layer Normalization): 用 t_discretized 调制归一化参数
        #     (让模型感知当前的去噪进度)
        # model_output: [B, 1+N+T, DiT_output_dim]
        # Join VLM features with state and action embedding along sequence dimension.
        model_output = self.model(
            hidden_states=sa_embs,
            encoder_hidden_states=vl_embs,
            encoder_attention_mask=encoder_attention_mask,
            timestep=t_discretized,
            return_all_hidden_states=False,  # NOTE (YL): not using flare now
        )

        # ---- 第5阶段: 解码 + 计算损失 ----

        # pred: [B, 1+N+T, action_dim] — 将 DiT 输出解码回动作空间
        pred = self.action_decoder(model_output)
        # pred_actions: [B, T_action, action_dim] — 只取序列末尾的动作部分
        # 因为 sa_embs = [state | future_tokens | action_features]，
        # 动作特征在最后 T_action 个位置，所以用 pred[:, -T_action:, :] 切片
        pred_actions = pred[:, -actions.shape[1] :]

        # Flow Matching Loss: MSE(v_pred, v_target) with per-component weights
        action_mask = kwargs.get('action_mask', None)
        component_weights = kwargs.get('component_weights', None)

        sq_err = (pred_actions - velocity) ** 2  # [B, T, D]

        # 分量加权: 对 PWVA 12D 向量的不同物理分量施加不同权重
        # e.g. w_pos=1.0(0:3), w_att=0.5(3:6), w_vel=0.5(6:9), w_acc=0.3(9:12)
        D = sq_err.shape[-1]
        dim_weights = torch.ones(D, device=sq_err.device, dtype=sq_err.dtype)
        if component_weights is not None:
            for (start, end), weight in component_weights:
                if end <= D:
                    dim_weights[start:end] = float(weight)
        sq_err = sq_err * dim_weights.view(1, 1, -1)  # [1, 1, D] broadcast
        dim_weight_sum = dim_weights.sum()

        if action_mask is not None:
            mask = action_mask.unsqueeze(-1).to(sq_err.dtype)  # [B, T] → [B, T, 1]
            loss = (sq_err * mask).sum() / (mask.sum() * dim_weight_sum + 1e-8)
        else:
            loss = sq_err.sum() / (actions.shape[0] * actions.shape[1] * dim_weight_sum + 1e-8)
        return loss

    @torch.no_grad()
    def predict_action(self, vl_embs: torch.Tensor, state: torch.Tensor = None) -> torch.Tensor:
        """
        ============================================================================
        FlowmatchingActionHead 推理采样 — Euler 积分去噪
        ============================================================================

        推理过程: 从纯高斯噪声出发，通过多步 Euler 积分逐步去噪，生成动作序列。

        数学原理 (ODE 求解):
          Flow Matching 定义了一个常微分方程 (ODE):
            dx/dt = v_theta(x_t, t)   (v_theta 是模型学到的速度场)
          从 t=0 (纯噪声) 积分到 t=1 (纯数据):
            x_{t+dt} = x_t + dt * v_theta(x_t, t)   (Euler 方法)

        参数:
            vl_embs: [B, seq_len, feature_dim]
                VLM 输出的隐藏状态 (推理时与训练时相同)

            state: [B, 1, state_dim] 或 None
                当前机器人状态 (可选)

        返回:
            actions: [B, T_action, action_dim]
                生成的动作序列 (去噪完成后的最终结果)

        ======================== 详细张量变化流程 ========================

        初始化:
            actions: [B, T_action, action_dim] ← 纯高斯噪声 N(0,I) (对应 t=0)
            num_steps: 整数 (如 10)
            dt: 1.0 / num_steps (如 0.1) — Euler 积分步长

        每步迭代 (共 num_steps 步):
            t_cont:           标量 = step / num_steps (从 0 递增到 (N-1)/N)
            t_discretized:    标量 = int(t_cont * num_buckets) — 离散化时间步
            timesteps_tensor: [B] — 全为 t_discretized 的张量

            action_features:  [B, T_action, embed_dim] ← action_encoder(actions, timesteps_tensor)
            (+ position_embedding 如果启用)
            future_tokens:    [B, N_future, embed_dim] ← 可学习嵌入
            sa_embs:          [B, 1+N+T 或 N+T, embed_dim] ← 拼接

            model_output:     [B, S, DiT_output_dim]    ← DiT(sa_embs, vl_embs, t)
            pred:             [B, S, action_dim]         ← action_decoder(model_output)
            pred_velocity:    [B, T_action, action_dim]  ← pred[:, -T_action:, :]

            actions:          [B, T_action, action_dim]
                              += dt * pred_velocity  ← Euler 积分更新
                              (沿速度场方向前进一步)

        最终输出:
            经过 num_steps 步迭代后, actions 从纯噪声逐步演化为有意义的动作序列
        ====================================================================
        """
        # ---- 初始化: 从纯高斯噪声开始 ----
        # actions: [B, T_action, action_dim] ← N(0, I)
        # 这是 ODE 的初始条件 (t=0 时刻的纯噪声)
        # Set initial actions as the sampled noise.
        batch_size = vl_embs.shape[0]
        device = vl_embs.device
        actions = torch.randn( # yes, here make sure action_horizon align with data loader? or share from clinet?
            size=(batch_size, self.config.action_horizon, self.config.action_dim),
            dtype=vl_embs.dtype,
            device=device,
        )

        # num_steps: Euler 积分总步数 (如 10)
        # dt: 每步的时间增量 = 1/num_steps (如 0.1)
        # 总共从 t=0 积分到 t≈1
        num_steps = self.num_inference_timesteps
        dt = 1.0 / num_steps

        # state_features: [B, 1, embed_dim] 或 None
        # 状态编码只需计算一次 (推理过程中状态不变)
        # state_features = self.state_encoder(state) if state is not None else None
        
        # state_features: [B, 1, embed_dim] 或 None
        # 2026-02-27 状态编码只需计算一次并复用位置编码
        if state is not None:
            state_features = self.state_encoder(state)
            if state_features.shape[1] > 1 and self.config.add_pos_embed:
                state_pos_ids = torch.arange(state_features.shape[1], dtype=torch.long, device=device)
                state_features = state_features + self.position_embedding(state_pos_ids).unsqueeze(0)
        else:
            state_features = None

        # ---- Euler 积分循环: 逐步去噪 ----
        # 从 t=0 (纯噪声) 积分到 t≈1 (纯信号)
        # Run denoising steps.
        for t in range(num_steps):
            # t_cont: 当前连续时间步 = t/N, 范围 [0, (N-1)/N]
            # 例如 N=10: t_cont = 0.0, 0.1, 0.2, ..., 0.9
            t_cont = t / float(num_steps)  # e.g. goes 0, 1/N, 2/N, ...
            # t_discretized: 离散化的时间步桶索引
            t_discretized = int(t_cont * self.num_timestep_buckets)

            # ---- 编码当前的带噪动作 ----
            # timesteps_tensor: [B] — 全部填充为当前离散时间步
            # Embed noised action trajectory.
            timesteps_tensor = torch.full(
                size=(batch_size,), fill_value=t_discretized, device=device
            )
            # action_features: [B, T_action, embed_dim] — 编码后的当前动作特征
            action_features = self.action_encoder(actions, timesteps_tensor)
            # 添加位置嵌入 (如果启用)
            # Maybe add position embedding.
            if self.config.add_pos_embed:
                pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
                pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
                action_features = action_features + pos_embs

            # ---- 拼接 DiT 输入序列 ----
            # future_tokens: [B, N_future, embed_dim]
            # sa_embs: [B, 1+N+T 或 N+T, embed_dim]
            # Join vision, language, state and action embedding along sequence dimension.
            future_tokens = self.future_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1)
            sa_embs = torch.cat((state_features, future_tokens, action_features), dim=1) \
                if state_features is not None else torch.cat((future_tokens, action_features), dim=1)


            # ---- DiT 前向推理 ----
            # model_output: [B, S, DiT_output_dim]
            # Run model forward.
            model_output = self.model(
                hidden_states=sa_embs,
                encoder_hidden_states=vl_embs,
                timestep=timesteps_tensor,
            )
            # pred: [B, S, action_dim] — 解码为动作空间
            pred = self.action_decoder(model_output)

            # pred_velocity: [B, T_action, action_dim] — 只取动作部分的预测速度场
            pred_velocity = pred[:, -self.config.action_horizon :]

            # ---- Euler 积分更新 ----
            # actions = actions + dt * pred_velocity
            # 即 x_{t+dt} = x_t + dt * v_theta(x_t, t)
            # 沿模型预测的速度场方向前进 dt 步
            # Update actions using euler integration.
            actions = actions + dt * pred_velocity
        # 经过 num_steps 步迭代后，actions 从纯噪声演化为最终的动作预测
        return actions

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype



def get_action_model(config=None):
    """
    Factory: build FlowmatchingActionHead from global framework config.
    
    Args:
        config: Global config (expects config.framework.action_model namespace).

    Returns:
        FlowmatchingActionHead: Initialized FlowMatchingActionHead.
    """
    return FlowmatchingActionHead(
        full_config=config
    )


if __name__ == "__main__":
    # TODO make each backbone.py can be debug independently

    pass

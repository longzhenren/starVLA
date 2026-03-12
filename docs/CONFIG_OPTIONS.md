# UAV-VLA 统一配置参考手册

> **更新日期**: 2026-03-06
> **配置入口**: `starVLA/config/training/unified.yaml`
> **加载器**: `starVLA/config/config_loader.py`

---

## 一、快速开始

```bash
# 默认配置 (Qwen2.5-3B + GR00T + 无Depth + PWVA 12D)
python -m starVLA.training.train_uav_vla \
    --config_yaml starVLA/config/training/unified.yaml

# 切换实验维度
python -m starVLA.training.train_uav_vla \
    --config_yaml starVLA/config/training/unified.yaml \
    experiment.vlm=qwen3-4b \
    experiment.action_head=oft \
    experiment.use_depth=true \
    experiment.action_mode=pw
```

---

## 二、实验维度 (4维 × 24实验)

只需修改 `experiment` 段即可切换全部 24 个实验组合：

```yaml
experiment:
  vlm: qwen25-3b        # 3 选 1
  action_head: groot     # 2 选 1
  use_depth: false       # 2 选 1
  action_mode: pwva      # 2 选 1
```

### 2.1 VLM 模型 (`experiment.vlm`)

| 值 | 模型 | hidden_dim | batch_size |
|----|------|-----------|-----------|
| `qwen3-2b` | Qwen/Qwen3-VL-2B-Instruct | 1536 | 28 |
| `qwen3-4b` | Qwen/Qwen3-VL-4B-Instruct | 2048 | 24 |
| `qwen25-3b` | Qwen/Qwen2.5-VL-3B-Instruct | 2048 | 24 |

### 2.2 动作头 (`experiment.action_head`)

| 值 | 框架 | 类型 | 说明 |
|----|------|------|------|
| `groot` | QwenGR00T | FlowMatching | 生成式动作头，采样质量高 |
| `oft` | QwenOFT | MLP 直接回归 | 确定性输出，训练快 |

### 2.3 动作模式 (`experiment.action_mode`)

| 值 | 维度 | 向量内容 | 说明 |
|----|------|---------|------|
| `pw` | 6D | `[Δx, Δy, Δz, Δroll, Δyaw, Δpitch]` | 仅位置+姿态 delta |
| `pwva` | 12D | `[Δx, Δy, Δz, Δroll, Δyaw, Δpitch, vx, vy, vz, ax, ay, az]` | 完整动力学信息 |

> **注意**: `dims[3:5]` 的顺序是 `[Δroll, Δyaw, Δpitch]`（非标准 RPY），这是由 `convert_v6_data.py` 的 pitch/yaw 交换决定的。eval 端 `apply_action` 会自动交换回标准 RPY。

### 2.4 Depth Expert (`experiment.use_depth`)

| 值 | 说明 |
|----|------|
| `true` | 启用 VQ-VAE + Depth-Expert 深度感知模块 |
| `false` | 仅使用 RGB 图像 |

---

## 三、配置分段说明

### 3.1 运行标识

```yaml
run_id: auto           # "auto" = 按维度自动生成 (如 qwen253b_nodepth_groot_pwva)
run_root_dir: outputs  # 输出根目录
seed: 42
```

### 3.2 日志追踪

```yaml
trackers: [jsonl, wandb]
wandb_entity: null
wandb_project: uav-vla-trajectory
is_debug: false        # true 时减少日志频率
```

### 3.3 数据集 (`datasets.vla_data`)

```yaml
datasets:
  vla_data:
    dataset_name: AmurBear/uav-flow3
    data_dir: null                 # 本地 parquet 目录, null = HF 在线下载
    streaming: false               # 大数据集建议 false + 本地 parquet
    per_device_batch_size: null    # ← 由 VLM 预设自动设置

    # 采样窗口
    horizon: 16                    # 未来预测步长 H
    history_window: 4              # 历史帧数 K
    stride: 1
    max_train_samples: null        # null = 使用全部数据
    max_val_samples: 500
    image_size: [224, 224]

    # Delta & 归一化
    input_mode: null               # ← 自动: PW | PWVA
    output_mode: null              # ← 自动: PW | PWVA
    use_delta_pos: true            # 位置使用 delta 增量
    use_delta_att: true            # 姿态使用 delta 增量
    enable_tail_padding: true      # 尾部填充 + validity mask
    normalize_actions: true        # 百分位归一化 → [-1, 1]
    frequency: 10                  # 采样频率 Hz (原始 ~18Hz 降采样)
    norm_method: percentile        # 归一化方法: percentile (1%/99%)
    compute_global_stats: true     # 计算全局统计量
```

### 3.3.1 VLM Prompt 注入 (`framework.qwenvl.prompt_injection`)

```yaml
framework:
  qwenvl:
    prompt_injection:
      enable_system_prompt: true          # 注入 Qwen3 风格 system prompt
      template: qwen3_vla_system_v1       # 模板名 (当前内置 v1)
      inject_first_frame_info: true       # 是否注入首帧全局信息
      inject_history_global_info: true    # 是否注入历史序列全局信息
      inject_current_frame_info: true     # 是否注入当前帧全局信息
      inject_time_info: true              # 是否注入时间上下文
      use_first_frame_as_takeoff_start: true # true 时首帧 timestamp 作为起飞完成时刻
      takeoff_start_time_sec: null        # 手动覆盖起飞完成时刻 (秒), null=自动
      history_global_steps: 4             # 历史注入的最大步数
      float_precision: 3                  # 文本中浮点保留位数
```

说明:
- `PW/PWVA` 模式会自动从 `datasets.vla_data.output_mode` / `loss.output_mode` 推断并写入模板。
- 欧拉角顺序统一为 `[roll, yaw, pitch]`（与训练 meta 保持一致）。
- 注入内容来自 dataloader 的 `prompt_context`（首帧/当前帧/历史全局 `trajectory` 字段）。

### 3.4 LoRA

```yaml
training_mode: lora
lora:
  use_lora: true
  lora_r: 64                      # LoRA rank
  lora_alpha: 128                 # α = 2 × r
  lora_dropout: 0.05
  target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
  modules_to_save: [action_model, projector]  # 全量训练的模块
  bias: none
  gradient_checkpointing: true
```

### 3.5 训练器 (`trainer`)

```yaml
trainer:
  epochs: 1
  max_train_steps: 1000000        # 大值 → 实际由 epoch 控制
  num_warmup_steps: 1500
  save_interval: 2000
  eval_interval: 2000
  logging_frequency: 10
  repeated_diffusion_steps: 8     # GR00T FlowMatching 扩散步数

  learning_rate:
    base: 1.5e-4                  # action_model 基础学习率
    qwen_vl_interface: 1e-5       # VLM backbone (LoRA 部分)
    action_model: 1.5e-4

  lr_scheduler_type: cosine_with_min_lr
  scheduler_specific_kwargs:
    min_lr: 1e-6

  gradient_clipping: 1.0
  max_grad_norm: 1.0
  weight_decay: 0.01

  optimizer:
    name: AdamW
    betas: [0.9, 0.95]
    eps: 1e-8
    weight_decay: 1e-4

  enable_gradient_checkpointing: true
  enable_mixed_precision_training: true
  save_optimizer_state: false     # false = 仅保存模型权重 (节省空间)
```

### 3.6 损失 (`loss`)

```yaml
loss:
  output_mode: null               # ← 自动: PW | PWVA
  dt: 0.1                         # 物理损失时间步
  use_delta: true
  enable_base: true               # Huber 基础损失
  enable_endpoint: true           # 终点位置损失
  enable_smoothness: true         # 平滑度损失
  enable_physics: true            # 物理一致性损失 (p + v·dt)
  enable_directional: true        # 方向意图损失 (余弦相似度)
  lambda_base: 1.0
  lambda_endpoint: 0.5
  lambda_smoothness: 0.2
  lambda_physics: 0.3
  lambda_directional: 0.2
  lambda_auxiliary: 0.5           # OFT 辅助损失权重 (仅对 OFT 生效)
  normalize_total_by_lambda_sum: true      # 对 Σ(λ_i * loss_i) 按 Σλ_i 归一化
  normalize_main_aux_by_weight_sum: true   # OFT 主损失+辅助损失按 (1+lambda_aux) 归一化
  normalize_dual_head_by_weight_sum: true  # dual-head 按 (w_pw+w_va) 归一化
  base_loss_type: huber
  dual_head_pw_weight: 4.0        # PW 头损失权重
  dual_head_va_weight: 1.0        # VA 头损失权重

  # PWVA 12D 分量权重
  w_pos: 1.0                     # 位置 delta [0:3]
  w_att: 0.5                     # 姿态 delta [3:6]
  w_vel: 0.5                     # 速度 [6:9]
  w_acc: 0.3                     # 加速度 [9:12]
```

**损失使用方式**:
- **GR00T**: FlowMatching MSE 使用 `w_pos/w_att/w_vel/w_acc` 做分量加权，且按分量权重和归一化
- **OFT**: 主损失为加权 L1；`LossManager` 作为辅助损失（由 `lambda_auxiliary` 控制）
- **总损失对齐**: 推荐保持 `normalize_total_by_lambda_sum=true` 与 `normalize_main_aux_by_weight_sum=true`，确保不同配置可比

### 3.7 评估指标 (`metrics`)

```yaml
metrics:
  primary_metric: ndtw_mean       # 用于 best_model 选择
  primary_metric_mode: max        # max = 越大越好
  compute_dtw: true
  compute_ndtw: true              # Normalized DTW (0-1)
  compute_ate: true               # Absolute Trajectory Error
  compute_fde: true               # Final Displacement Error
```

### 3.8 推理 (`inference`)

```yaml
inference:
  enable_temporal_integration: true   # 时序积分 (overlapping chunk 加权)
  weight_mode: linear_decay           # 权重衰减模式
  decay_rate: 0.3
```

### 3.9 Depth Expert

```yaml
depth_expert:
  enabled: false                  # ← 由 experiment.use_depth 自动设置
  pretrained_encoder: null        # VQ-VAE 权重路径
  depth_dim: 512
  num_depth_tokens: 16
  num_codebook_entries: 512
  num_layers: 3
  num_heads: 8
  dropout: 0.1
  use_time_conditioning: false
  rgb_dim: 2048
```

---

## 四、配置解析流程

```
unified.yaml
    │
    ▼  load_config(path, overrides)
OmegaConf.load + CLI overrides
    │
    ▼  resolve_experiment(cfg)
experiment 4 维度 → 展开为具体参数:
  vlm       → framework.qwenvl.*, datasets.*.per_device_batch_size
  action_head → framework.name, framework.action_model.*
  action_mode → framework.action_model.action_dim, loss.output_mode, ...
  use_depth  → framework.qwenvl.use_depth, depth_expert.enabled, ...
    │
    ▼  同步冗余字段
data.* ← datasets.vla_data.*  (V2 Dataloader 读 cfg.data)
model.history_window ← datasets.vla_data.history_window
    │
    ▼  返回完全解析的 DictConfig
```

---

## 五、相机位姿坐标变换 (camera_pose)

**统一模块**: `eval_system/camera_pose.py`

### 5.1 数据约定预设

| 预设 | `negate_pos_y` | `negate_quat_y` | `undo_yaw_180` | 适用数据 |
|------|:-:|:-:|:-:|------|
| `original` | ✓ | ✓ | ✗ | collected_012915, collected_0205 |
| `0205_fix` | ✗ | ✓ | ✓ | collected_full_0205_fix |
| `isaacsim_native` | ✗ | ✗ | ✗ | Isaac Sim 原生坐标 |

### 5.2 使用示例

```python
from camera_pose import compute_camera_pose, compute_camera_pose_from_euler

# 从 CSV 四元数计算 (数据采集)
cam_pos, cam_q = compute_camera_pose(body_pos, body_quat_wxyz, preset='0205_fix')

# 从 Euler 角计算 (eval 渲染)
cam_pos, cam_q = compute_camera_pose_from_euler(pos, [r, p, y], euler_order='xyz', preset='0205_fix')
```

#!/usr/bin/env python3
"""
生成24个实验配置文件
Generate 24 experiment configuration files for the experiment matrix
"""

import os
from pathlib import Path

# 实验矩阵定义
EXPERIMENT_MATRIX = [
    # Qwen3-VL-2B-Instruct (exp001-008)
    {"id": "exp001", "vlm": "Qwen3-2B", "depth": True, "action_head": "GR00T", "mode": "PWVA", "priority": 1},
    {"id": "exp002", "vlm": "Qwen3-2B", "depth": True, "action_head": "GR00T", "mode": "PW", "priority": 3},
    {"id": "exp003", "vlm": "Qwen3-2B", "depth": True, "action_head": "OFT", "mode": "PWVA", "priority": 2},
    {"id": "exp004", "vlm": "Qwen3-2B", "depth": True, "action_head": "OFT", "mode": "PW", "priority": 3},
    {"id": "exp005", "vlm": "Qwen3-2B", "depth": False, "action_head": "GR00T", "mode": "PWVA", "priority": 2},
    {"id": "exp006", "vlm": "Qwen3-2B", "depth": False, "action_head": "GR00T", "mode": "PW", "priority": 3},
    {"id": "exp007", "vlm": "Qwen3-2B", "depth": False, "action_head": "OFT", "mode": "PWVA", "priority": 3},
    {"id": "exp008", "vlm": "Qwen3-2B", "depth": False, "action_head": "OFT", "mode": "PW", "priority": 3},

    # Qwen3-VL-4B-Instruct (exp009-016)
    {"id": "exp009", "vlm": "Qwen3-4B", "depth": True, "action_head": "GR00T", "mode": "PWVA", "priority": 1},
    {"id": "exp010", "vlm": "Qwen3-4B", "depth": True, "action_head": "GR00T", "mode": "PW", "priority": 3},
    {"id": "exp011", "vlm": "Qwen3-4B", "depth": True, "action_head": "OFT", "mode": "PWVA", "priority": 2},
    {"id": "exp012", "vlm": "Qwen3-4B", "depth": True, "action_head": "OFT", "mode": "PW", "priority": 3},
    {"id": "exp013", "vlm": "Qwen3-4B", "depth": False, "action_head": "GR00T", "mode": "PWVA", "priority": 2},
    {"id": "exp014", "vlm": "Qwen3-4B", "depth": False, "action_head": "GR00T", "mode": "PW", "priority": 3},
    {"id": "exp015", "vlm": "Qwen3-4B", "depth": False, "action_head": "OFT", "mode": "PWVA", "priority": 3},
    {"id": "exp016", "vlm": "Qwen3-4B", "depth": False, "action_head": "OFT", "mode": "PW", "priority": 3},

    # Qwen2.5-VL-3B-Instruct (exp017-024)
    {"id": "exp017", "vlm": "Qwen2.5-3B", "depth": True, "action_head": "GR00T", "mode": "PWVA", "priority": 1},
    {"id": "exp018", "vlm": "Qwen2.5-3B", "depth": True, "action_head": "GR00T", "mode": "PW", "priority": 2},
    {"id": "exp019", "vlm": "Qwen2.5-3B", "depth": True, "action_head": "OFT", "mode": "PWVA", "priority": 2},
    {"id": "exp020", "vlm": "Qwen2.5-3B", "depth": True, "action_head": "OFT", "mode": "PW", "priority": 3},
    {"id": "exp021", "vlm": "Qwen2.5-3B", "depth": False, "action_head": "GR00T", "mode": "PWVA", "priority": 2},
    {"id": "exp022", "vlm": "Qwen2.5-3B", "depth": False, "action_head": "GR00T", "mode": "PW", "priority": 1},
    {"id": "exp023", "vlm": "Qwen2.5-3B", "depth": False, "action_head": "OFT", "mode": "PWVA", "priority": 3},
    {"id": "exp024", "vlm": "Qwen2.5-3B", "depth": False, "action_head": "OFT", "mode": "PW", "priority": 3},
]

# VLM配置映射
VLM_CONFIG = {
    "Qwen3-2B": {
        "base_vlm": "Qwen/Qwen3-VL-2B-Instruct",
        "vl_hidden_dim": 1536,
    },
    "Qwen3-4B": {
        "base_vlm": "Qwen/Qwen3-VL-4B-Instruct",
        "vl_hidden_dim": 2048,
    },
    "Qwen2.5-3B": {
        "base_vlm": "Qwen/Qwen2.5-VL-3B-Instruct",
        "vl_hidden_dim": 2048,
    },
}

# 动作模式配置
MODE_CONFIG = {
    "PW": {
        "action_dim": 6,
        "state_dim": 6,
        "description": "Position delta + Waypoint (orientation delta)",
        "loss_weights": "  w_pos: 1.0  # 位置delta权重\n  w_att: 0.5  # 姿态delta权重",
    },
    "PWVA": {
        "action_dim": 12,
        "state_dim": 12,
        "description": "Position delta + Waypoint + Velocity + Acceleration",
        "loss_weights": "  w_pos: 1.0  # 位置delta权重\n  w_att: 0.5  # 姿态delta权重\n  w_vel: 0.5  # 速度权重\n  w_acc: 0.3  # 加速度权重",
    },
}


def generate_config(exp):
    """生成单个实验配置"""
    exp_id = exp["id"]
    vlm_name = exp["vlm"]
    use_depth = exp["depth"]
    action_head = exp["action_head"]
    mode = exp["mode"]

    vlm_cfg = VLM_CONFIG[vlm_name]
    mode_cfg = MODE_CONFIG[mode]

    depth_str = "depth" if use_depth else "nodepth"
    action_head_lower = action_head.lower()

    # 生成配置文件内容
    config = f"""# 实验配置: {exp_id}
# Experiment Configuration: {exp_id}
# VLM: {vlm_cfg['base_vlm']}
# Depth-Expert: {'Enabled' if use_depth else 'Disabled'}
# Action Head: {action_head}
# Action Mode: {mode} ({mode_cfg['action_dim']}D - {mode_cfg['description']})

run_id: {exp_id}_{vlm_name.lower().replace('.', '')}_{depth_str}_{action_head_lower}_{mode.lower()}
run_root_dir: outputs/experiment_matrix_2026/{exp_id}
seed: 42
trackers: [jsonl, wandb]
wandb_entity: null
wandb_project: uav-vla-experiment-4B-2026
is_debug: false

# Model Framework
framework:
  name: Qwen{action_head}
  qwenvl:
    base_vlm: {vlm_cfg['base_vlm']}
    attn_implementation: flash_attention_2
    vl_hidden_dim: {vlm_cfg['vl_hidden_dim']}
    use_depth: {str(use_depth).lower()}
  action_model:
"""

    # 根据动作头类型添加不同的配置
    if action_head == "GR00T":
        config += f"""    action_model_type: FlowMatching
    hidden_dim: 512
    add_pos_embed: true
    max_seq_len: 512
    action_dim: {mode_cfg['action_dim']}  # {mode} mode
    state_dim: {mode_cfg['state_dim']}
    action_query_num: 32
    use_pro_version: true
    use_proprio: true
    phase: Training
    num_actions_chunk: 5
    action_horizon: 5
    future_action_window_size: 4
    past_action_window_size: 0
    repeated_diffusion_steps: 8
    noise_beta_alpha: 1.5
    noise_beta_beta: 1.0
    noise_s: 0.999
    num_timestep_buckets: 1000
    num_inference_timesteps: 8
    num_target_vision_tokens: 16
    diffusion_model_cfg:
      input_embedding_dim: 512
      attention_head_dim: 32
      num_attention_heads: 16
"""
    else:  # OFT
        config += f"""    action_model_type: MLP
    hidden_dim: 512
    action_dim: {mode_cfg['action_dim']}  # {mode} mode
    state_dim: {mode_cfg['state_dim']}
    num_actions_chunk: 5
    action_horizon: 5
    use_proprio: true
"""

    config += f"""
# Dataset Configuration
datasets:
  vla_data:
    dataset_py: hf_uav_datasets
    data_dir: /media/user/APP/parquet_files/
    dataset_name: null
    hf_token: null
    split: train
    streaming: true
    per_device_batch_size: 1
    num_workers: 0
    horizon: 5
    input_mode: {mode}
    output_mode: {mode}
    max_train_samples: null  # 使用全量数据
    max_val_samples: 500
    image_size: [224, 224]
    use_delta: true  # 使用delta量
    include_yaw: true  # 包含yaw角度
    use_depth: {str(use_depth).lower()}
    depth_normalization: minmax

# Training Mode
training_mode: lora

lora:
  use_lora: true
  lora_r: 8
  lora_alpha: 16
  lora_dropout: 0.05
  target_modules:
    - q_proj
    - k_proj
    - v_proj
    - o_proj
    - gate_proj
    - up_proj
    - down_proj
  modules_to_save:
    - action_model
    - projector
  bias: none
  gradient_checkpointing: true

# Trainer Configuration
trainer:
  epochs: 1
  max_train_steps: 10000
  num_warmup_steps: 1500
  save_interval: 2000
  eval_interval: 2000
  logging_frequency: 10
"""

    if action_head == "GR00T":
        config += "  repeated_diffusion_steps: 8\n"

    config += f"""
  learning_rate:
    base: 1.5e-04
    qwen_vl_interface: 1e-05
    action_model: 1.5e-04

  lr_scheduler_type: cosine_with_min_lr
  scheduler_specific_kwargs:
    min_lr: 1e-06

  gradient_clipping: 1.0
  gradient_accumulation_steps: 8
  max_grad_norm: 1.0
  weight_decay: 0.01

  optimizer:
    name: AdamW
    betas: [0.9, 0.95]
    eps: 1e-08
    weight_decay: 1e-04

  enable_gradient_checkpointing: true
  enable_mixed_precision_training: true
  save_optimizer_state: false
# Loss Configuration
loss:
  output_mode: {mode}
  dt: 0.1
  use_delta: true
  enable_base: true
  enable_endpoint: true
  enable_smoothness: true
  enable_physics: true
  lambda_base: 1.0
  lambda_endpoint: 0.5
  lambda_smoothness: 0.2
  lambda_physics: 0.3
  base_loss_type: huber
{mode_cfg['loss_weights']}

# Metrics
metrics:
  primary_metric: ndtw_mean
  primary_metric_mode: max
  compute_dtw: true
  compute_ndtw: true
  compute_ate: true
  compute_fde: true
"""

    return config


def main():
    """主函数：生成所有实验配置文件"""
    output_dir = Path("starVLA/config/training/experiment_matrix_2026")
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"生成24个实验配置文件到: {output_dir}")
    print("=" * 80)

    for exp in EXPERIMENT_MATRIX:
        exp_id = exp["id"]
        config_content = generate_config(exp)

        output_file = output_dir / f"{exp_id}.yaml"
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(config_content)

        print(f"✓ {exp_id}: {exp['vlm']} + {'Depth' if exp['depth'] else 'NoDepth'} + {exp['action_head']} + {exp['mode']} (Priority {exp['priority']})")

    print("=" * 80)
    print(f"✓ 成功生成 {len(EXPERIMENT_MATRIX)} 个配置文件")

    # 生成README
    readme_content = """# 实验矩阵配置文件 (2026-02-18)

本目录包含24个实验配置文件，用于系统性评估UAV-VLA模型的不同组合。

## 实验维度

1. **VLM模型** (3种):
   - Qwen3-VL-2B-Instruct (1536 hidden_dim)
   - Qwen3-VL-4B-Instruct (2048 hidden_dim)
   - Qwen2.5-VL-3B-Instruct (2048 hidden_dim)

2. **Depth-Expert** (2种):
   - 使用 Depth-Expert (VQ-VAE + Depth-Expert)
   - 不使用 Depth-Expert (仅RGB)

3. **动作头** (2种):
   - GR00T (FlowMatching)
   - OFT (MLP)

4. **动作模式** (2种):
   - PW (6D): [Δx, Δy, Δz, Δroll, Δpitch, Δyaw]
   - PWVA (12D): [Δx, Δy, Δz, Δroll, Δpitch, Δyaw, vx, vy, vz, ax, ay, az]

## 实验列表

### Qwen3-VL-2B-Instruct (exp001-008)
- exp001: Qwen3-2B + Depth + GR00T + PWVA (Priority 1) ⭐⭐⭐
- exp002: Qwen3-2B + Depth + GR00T + PW (Priority 3)
- exp003: Qwen3-2B + Depth + OFT + PWVA (Priority 2) ⭐⭐
- exp004: Qwen3-2B + Depth + OFT + PW (Priority 3)
- exp005: Qwen3-2B + NoDepth + GR00T + PWVA (Priority 2) ⭐⭐
- exp006: Qwen3-2B + NoDepth + GR00T + PW (Priority 3)
- exp007: Qwen3-2B + NoDepth + OFT + PWVA (Priority 3)
- exp008: Qwen3-2B + NoDepth + OFT + PW (Priority 3)

### Qwen3-VL-4B-Instruct (exp009-016)
- exp009: Qwen3-4B + Depth + GR00T + PWVA (Priority 1) ⭐⭐⭐
- exp010: Qwen3-4B + Depth + GR00T + PW (Priority 3)
- exp011: Qwen3-4B + Depth + OFT + PWVA (Priority 2) ⭐⭐
- exp012: Qwen3-4B + Depth + OFT + PW (Priority 3)
- exp013: Qwen3-4B + NoDepth + GR00T + PWVA (Priority 2) ⭐⭐
- exp014: Qwen3-4B + NoDepth + GR00T + PW (Priority 3)
- exp015: Qwen3-4B + NoDepth + OFT + PWVA (Priority 3)
- exp016: Qwen3-4B + NoDepth + OFT + PW (Priority 3)

### Qwen2.5-VL-3B-Instruct (exp017-024)
- exp017: Qwen2.5-3B + Depth + GR00T + PWVA (Priority 1) ⭐⭐⭐
- exp018: Qwen2.5-3B + Depth + GR00T + PW (Priority 2) ⭐⭐
- exp019: Qwen2.5-3B + Depth + OFT + PWVA (Priority 2) ⭐⭐
- exp020: Qwen2.5-3B + Depth + OFT + PW (Priority 3)
- exp021: Qwen2.5-3B + NoDepth + GR00T + PWVA (Priority 2) ⭐⭐
- exp022: Qwen2.5-3B + NoDepth + GR00T + PW (Priority 1) ⭐⭐⭐
- exp023: Qwen2.5-3B + NoDepth + OFT + PWVA (Priority 3)
- exp024: Qwen2.5-3B + NoDepth + OFT + PW (Priority 3)

## 优先级说明

- **Priority 1** (⭐⭐⭐): 关键基线实验，最先执行
- **Priority 2** (⭐⭐): 重要对比实验
- **Priority 3**: 全面覆盖实验

## 使用方法

```bash
# 单个实验
python -m starVLA.training.train_uav_vla_hydra \\
    --config-path config/training/experiment_matrix_2026 \\
    --config-name exp001

# 批量执行（按优先级）
bash scripts/run_experiment_matrix.sh
```

## 预期结果

| 维度 | 配置 | 预期NDTW | 说明 |
|------|------|----------|------|
| VLM规模 | Qwen3-2B | 0.70-0.75 | 轻量级，推理快 |
| VLM规模 | Qwen2.5-3B | 0.73-0.78 | 当前基线 |
| VLM规模 | Qwen3-4B | 0.76-0.82 | 大模型，性能最佳 |
| Depth | 使用 | +2-3% | 空间感知更强 |
| Depth | 不使用 | 基线 | 仅RGB |
| 动作头 | GR00T | 0.75-0.80 | 生成式，多模态 |
| 动作头 | OFT | 0.73-0.78 | 确定性，快速 |
| 动作模式 | PWVA | 0.75-0.80 | 完整动力学 |
| 动作模式 | PW | 0.72-0.77 | 简化模式 |
"""

    readme_file = output_dir / "README.md"
    with open(readme_file, "w", encoding="utf-8") as f:
        f.write(readme_content)

    print(f"✓ 生成README: {readme_file}")


if __name__ == "__main__":
    main()

#!/bin/bash
# 深度信息引入完整训练流程
# Complete Training Pipeline with Depth Information Integration

set -e
set -o pipefail

echo "============================================================"
echo "深度信息引入训练流程"
echo "Depth Information Integration Training Pipeline"
echo "============================================================"
echo "开始时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================================"
echo ""

# 激活conda环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate uav-vla

# 设置离线模式
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# 确保在项目根目录
cd /home/user/vla/starVLA

# 创建输出目录
mkdir -p outputs/depth_integration

# ============================================================
# 阶段1：预训练DiT深度编码器
# ============================================================
echo ""
echo "========================================================================"
echo "阶段1：预训练DiT深度编码器"
echo "Stage 1: Pretrain DiT Depth Encoder"
echo "========================================================================"
echo ""

if [ ! -f "outputs/depth_encoder_pretrain/best_model.pt" ]; then
    echo "开始预训练DiT深度编码器..."
    python3 -m starVLA.model.modules.depth_expert_training \
        --stage pretrain \
        --data_dir /media/user/APP/parquet_files/ \
        --output_dir outputs/depth_encoder_pretrain \
        --learning_rate 1e-4 \
        --batch_size 32 \
        --num_epochs 10 \
        2>&1 | tee outputs/depth_integration/stage1_pretrain.log

    echo "✓ DiT深度编码器预训练完成"
else
    echo "✓ 发现已有预训练模型，跳过预训练阶段"
fi

# ============================================================
# 阶段2：使用最佳超参数训练UAV-VLA + Depth-Expert
# ============================================================
echo ""
echo "========================================================================"
echo "阶段2：训练UAV-VLA + Depth-Expert"
echo "Stage 2: Train UAV-VLA with Depth-Expert"
echo "========================================================================"
echo ""
echo "使用最佳超参数:"
echo "  Learning Rate: 2e-4"
echo "  Warmup Steps: 200"
echo ""

# 创建配置文件
cat > /tmp/depth_expert_config.yaml <<EOF
run_id: uav_vla_depth_expert
run_root_dir: outputs/depth_expert_training
seed: 42
trackers: [jsonl, wandb]
wandb_entity: null
wandb_project: uav-vla-depth-expert
is_debug: false

framework:
  name: QwenGR00T
  qwenvl:
    base_vlm: Qwen/Qwen2.5-VL-3B-Instruct
    attn_implementation: flash_attention_2
    vl_hidden_dim: 2048
    use_depth: true
  action_model:
    action_model_type: FlowMatching
    hidden_dim: 1024
    add_pos_embed: true
    max_seq_len: 512
    action_dim: 9
    state_dim: 9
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

# Depth-Expert配置
depth_expert:
  enabled: true
  pretrained_encoder: outputs/depth_encoder_pretrain/best_model.pt
  rgb_dim: 2048
  depth_dim: 512
  num_depth_tokens: 16
  num_layers: 3
  num_heads: 8
  dropout: 0.1

# 深度损失调度
depth_loss_scheduler:
  max_weight: 1.0
  min_weight: 0.1
  warmup_steps: 1000
  total_steps: 10000

datasets:
  vla_data:
    dataset_py: hf_uav_datasets
    data_dir: /media/user/APP/parquet_files/
    dataset_name: AmurBear/uav-flow3
    hf_token: null
    split: train
    streaming: true
    per_device_batch_size: 1
    num_workers: 0
    horizon: 5
    max_train_samples: null
    max_val_samples: 500
    image_size: [224, 224]
    use_delta_pos: true
    use_delta_att: false
    include_att: false
    use_depth: true
    depth_normalization: minmax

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
    - depth_expert
  bias: none
  gradient_checkpointing: true

trainer:
  epochs: 1
  max_train_steps: 10000
  num_warmup_steps: 200
  save_interval: 2000
  eval_interval: 2000
  logging_frequency: 10
  repeated_diffusion_steps: 8
  learning_rate:
    base: 2e-04
    qwen_vl_interface: 1e-05
    action_model: 2e-04
    depth_expert: 1e-04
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
loss:
  output_mode: PVA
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
  w_pos: 1.0
  w_vel: 0.5
  w_acc: 0.3

metrics:
  primary_metric: ndtw_mean
  primary_metric_mode: max
  compute_dtw: true
  compute_ndtw: true
  compute_ate: true
  compute_fde: true

evaluation:
  mode: mode_a
  eval_episodes: 10
  eval_env_config:
    usd_path: /home/user/export/Demo_Environment1.usda
    headless: true
    camera_resolution: [1280, 720]
  http_gateway_url: http://127.0.0.1:8081
EOF

echo "开始训练UAV-VLA + Depth-Expert..."
CUDA_VISIBLE_DEVICES=0 python3 -m starVLA.training.train_uav_vla \
    --config_yaml /tmp/depth_expert_config.yaml \
    2>&1 | tee outputs/depth_integration/stage2_training.log

echo ""
echo "========================================================================"
echo "训练完成"
echo "========================================================================"
echo "结束时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo ""

# 提取结果
if [ -f "outputs/depth_integration/stage2_training.log" ]; then
    echo "提取评估结果..."
    NDTW=$(grep "eval/ndtw_mean" outputs/depth_integration/stage2_training.log | tail -1 | grep -oP 'eval/ndtw_mean=\K[\d.]+' || echo "N/A")
    ATE=$(grep "eval/ate_mean" outputs/depth_integration/stage2_training.log | tail -1 | grep -oP 'eval/ate_mean=\K[\d.]+' || echo "N/A")
    FDE=$(grep "eval/fde_mean" outputs/depth_integration/stage2_training.log | tail -1 | grep -oP 'eval/fde_mean=\K[\d.]+' || echo "N/A")

    echo "最终结果:"
    echo "  NDTW: $NDTW"
    echo "  ATE: $ATE"
    echo "  FDE: $FDE"
    echo ""
    echo "对比baseline (无深度): NDTW=0.7111"
    echo "对比最佳超参数: NDTW=0.7433"
fi

echo ""
echo "模型保存在: outputs/depth_expert_training/"
echo "日志保存在: outputs/depth_integration/"
echo "========================================================================"

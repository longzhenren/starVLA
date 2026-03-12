#!/bin/bash
# Minimal training test with HuggingFace dataset
# Copyright 2026 UAV-VLA Amur@BUAA-ColaLAB

set -e

echo "=========================================="
echo "UAV-VLA Minimal Training Test"
echo "=========================================="

# Activate conda environment
eval "$(conda shell.bash hook)"
conda activate uav-vla

# Configure HuggingFace
export HF_ENDPOINT=https://hf-mirror.com
# export HF_TOKEN=your_token_here  # Set your Hugging Face token

cd /home/user/vla/starVLA

echo ""
echo "Configuration:"
echo "  - Model: Qwen3-VL + GR00T + LoRA"
echo "  - Dataset: AmurBear/uav-flow3 (streaming)"
echo "  - Train samples: 20"
echo "  - Val samples: 5"
echo "  - Max steps: 10"
echo ""

# Create minimal test config
cat > /tmp/test_config.yaml << 'EOF'
run_id: test_hf_uav
run_root_dir: /tmp/uav_test_output
seed: 42
trackers: []
is_debug: false

framework:
  name: QwenGR00T
  qwenvl:
    base_vlm: Qwen/Qwen2.5-VL-3B-Instruct
    attn_implementation: flash_attention_2
    vl_hidden_dim: 2048
  action_model:
    action_model_type: FlowMatching
    hidden_dim: 2048
    action_dim: 9
    state_dim: 9
    action_query_num: 64
    use_pro_version: true
    use_proprio: true
    phase: Training
    num_actions_chunk: 10

datasets:
  vla_data:
    dataset_py: hf_uav_datasets
    dataset_name: AmurBear/uav-flow3
    hf_token: ${HF_TOKEN}
    split: train
    streaming: true
    per_device_batch_size: 2
    num_workers: 0
    horizon: 10
    max_train_samples: 20
    max_val_samples: 5
    image_size: [224, 224]

training_mode: lora

lora:
  use_lora: true
  lora_r: 8
  lora_alpha: 16
  lora_dropout: 0.05
  target_modules: [q_proj, k_proj, v_proj, o_proj]
  modules_to_save: [action_model]
  bias: none
  gradient_checkpointing: true

trainer:
  epochs: 1
  max_train_steps: 10
  num_warmup_steps: 2
  save_interval: 10
  eval_interval: 5
  logging_frequency: 1
  learning_rate:
    base: 1e-04
    qwen_vl_interface: 1e-05
    action_model: 1e-04
  lr_scheduler_type: constant
  gradient_clipping: 1.0
  gradient_accumulation_steps: 1
  max_grad_norm: 1.0
  weight_decay: 0.01
  optimizer:
    name: AdamW
    betas: [0.9, 0.95]
    eps: 1e-08
    weight_decay: 1e-04
  enable_gradient_checkpointing: true
  enable_mixed_precision_training: false

loss:
  output_mode: PVA
  dt: 0.1
  enable_base: true
  lambda_base: 1.0
  base_loss_type: huber
  w_pos: 1.0
  w_vel: 0.5
  w_acc: 0.3

metrics:
  primary_metric: loss
  primary_metric_mode: min
EOF

echo "Starting minimal training test..."
python3 -m starVLA.training.train_uav_vla \
    --config_yaml /tmp/test_config.yaml 2>&1 | tee /tmp/training_test.log

echo ""
echo "Training test completed!"
echo "Log saved to: /tmp/training_test.log"

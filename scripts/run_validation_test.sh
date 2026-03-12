#!/bin/bash
# Phase 6 Validation Test Script
# Tests the complete evaluation pipeline with existing checkpoints

set -e

echo "========================================="
echo "Phase 6 Validation Test"
echo "========================================="

# Configuration
CHECKPOINT_DIR=${1:-"outputs/baseline_v3"}
CONFIG_PATH=${2:-"/tmp/exp6_1_qwen3_2b_oft_pwva_4k.yaml"}
NUM_SAMPLES=${3:-10}

echo "Checkpoint: $CHECKPOINT_DIR"
echo "Config: $CONFIG_PATH"
echo "Num samples: $NUM_SAMPLES"
echo ""

# Activate environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate uav-vla

# Step 1: Check if checkpoint exists
echo "Step 1: Checking checkpoint..."
if [ ! -d "$CHECKPOINT_DIR" ]; then
    echo "Error: Checkpoint directory not found: $CHECKPOINT_DIR"
    echo "Available checkpoints:"
    find outputs -maxdepth 2 -name "checkpoint-*" -type d 2>/dev/null | head -5
    exit 1
fi
echo "✓ Checkpoint found"
echo ""

# Step 2: Check if config exists
echo "Step 2: Checking config..."
if [ ! -f "$CONFIG_PATH" ]; then
    echo "Error: Config file not found: $CONFIG_PATH"
    echo "Creating test config..."

    # Create a minimal test config
    cat > /tmp/test_eval_config.yaml <<EOF
run_id: test_eval

vlm:
  model_name: Qwen/Qwen3-VL-2B-Instruct
  pretrained_checkpoint: null
  freeze_vision_encoder: false
  freeze_language_model: false

framework:
  framework_type: QwenOFT
  action_model:
    action_model_type: MLP
    action_dim: 12
    action_horizon: 5
    chunk_len: 5
    hidden_dim: 512
    num_layers: 3
    dropout: 0.1

state_manager:
  input_mode: PWVA
  output_mode: PWVA
  dt: 0.1
  horizon: 5

datasets:
  vla_data:
    dataset_type: hf_uav
    data_dir: /media/user/APP/parquet_files/
    split: train
    streaming: false
    max_train_samples: null
    max_val_samples: 1000
    batch_size: 1
    num_workers: 4

lora:
  enabled: true
  r: 16
  alpha: 32
  dropout: 0.1

depth_expert:
  enabled: false

wandb:
  enabled: false
EOF

    CONFIG_PATH="/tmp/test_eval_config.yaml"
    echo "✓ Created test config: $CONFIG_PATH"
fi
echo "✓ Config found"
echo ""

# Step 3: Test Mode A evaluation
echo "Step 3: Testing Mode A evaluation..."
echo "Running evaluation with $NUM_SAMPLES samples..."

python3 scripts/evaluate_phase6.py \
    --checkpoint "$CHECKPOINT_DIR" \
    --config "$CONFIG_PATH" \
    --mode A \
    --num_samples "$NUM_SAMPLES" \
    --device cuda:0 \
    --output_dir outputs/validation_test

if [ $? -eq 0 ]; then
    echo "✓ Mode A evaluation completed successfully"
else
    echo "✗ Mode A evaluation failed"
    exit 1
fi
echo ""

# Step 4: Check results
echo "Step 4: Checking results..."
RESULT_FILE=$(find outputs/validation_test -name "*_modeA_results.json" -type f | head -1)

if [ -f "$RESULT_FILE" ]; then
    echo "✓ Results file found: $RESULT_FILE"
    echo ""
    echo "Results:"
    cat "$RESULT_FILE" | python3 -m json.tool
else
    echo "✗ Results file not found"
    exit 1
fi
echo ""

echo "========================================="
echo "✓ Validation test completed successfully!"
echo "========================================="
echo ""
echo "Next steps:"
echo "1. Review results in: outputs/validation_test/"
echo "2. If Mode A works, test Mode B with PX4 SITL"
echo "3. Run full evaluation on all checkpoints"

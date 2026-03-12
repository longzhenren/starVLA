#!/bin/bash
# Copyright 2026 UAV-VLA Amur@BUAA-ColaLAB
# Phase 6 Evaluation Launcher

"""
Phase 6 Evaluation Launcher
============================

Batch evaluation script for Phase 6 experiments.

Usage:
    # Evaluate all experiments with Mode A
    bash scripts/run_phase6_evaluation.sh

    # Evaluate specific experiment
    bash scripts/run_phase6_evaluation.sh exp6_1_qwen3_2b_oft_pwva_50k

    # Evaluate with Mode B (requires PX4 SITL)
    MODE=B bash scripts/run_phase6_evaluation.sh
"""

# Configuration
MODE=${MODE:-A}  # Default to Mode A
NUM_SAMPLES=${NUM_SAMPLES:-100}
DEVICE=${DEVICE:-cuda:0}
OUTPUT_DIR=${OUTPUT_DIR:-outputs/evaluations}

# Experiment list (24 experiments)
EXPERIMENTS=(
    "exp6_1_qwen25_3b_gr00t_pw_50k"
    "exp6_1_qwen25_3b_gr00t_pw_depth_50k"
    "exp6_1_qwen25_3b_gr00t_pwva_50k"
    "exp6_1_qwen25_3b_gr00t_pwva_depth_50k"
    "exp6_1_qwen25_3b_oft_pw_50k"
    "exp6_1_qwen25_3b_oft_pw_depth_50k"
    "exp6_1_qwen25_3b_oft_pwva_50k"
    "exp6_1_qwen25_3b_oft_pwva_depth_50k"
    "exp6_1_qwen3_2b_gr00t_pw_50k"
    "exp6_1_qwen3_2b_gr00t_pw_depth_50k"
    "exp6_1_qwen3_2b_gr00t_pwva_50k"
    "exp6_1_qwen3_2b_gr00t_pwva_depth_50k"
    "exp6_1_qwen3_2b_oft_pw_50k"
    "exp6_1_qwen3_2b_oft_pw_depth_50k"
    "exp6_1_qwen3_2b_oft_pwva_50k"
    "exp6_1_qwen3_2b_oft_pwva_depth_50k"
    "exp6_1_qwen3_4b_gr00t_pw_50k"
    "exp6_1_qwen3_4b_gr00t_pw_depth_50k"
    "exp6_1_qwen3_4b_gr00t_pwva_50k"
    "exp6_1_qwen3_4b_gr00t_pwva_depth_50k"
    "exp6_1_qwen3_4b_oft_pw_50k"
    "exp6_1_qwen3_4b_oft_pw_depth_50k"
    "exp6_1_qwen3_4b_oft_pwva_50k"
    "exp6_1_qwen3_4b_oft_pwva_depth_50k"
)

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate uav-vla

echo "========================================="
echo "Phase 6 Evaluation"
echo "Mode: $MODE"
echo "Num Samples: $NUM_SAMPLES"
echo "Device: $DEVICE"
echo "========================================="

# If specific experiment is provided
if [ $# -eq 1 ]; then
    EXP_NAME=$1
    echo "Evaluating single experiment: $EXP_NAME"

    CHECKPOINT_DIR="outputs/$EXP_NAME"
    CONFIG_PATH="/tmp/phase6_configs/${EXP_NAME}.yaml"

    if [ ! -d "$CHECKPOINT_DIR" ]; then
        echo "Error: Checkpoint directory not found: $CHECKPOINT_DIR"
        exit 1
    fi

    if [ ! -f "$CONFIG_PATH" ]; then
        echo "Error: Config file not found: $CONFIG_PATH"
        exit 1
    fi

    python3 scripts/evaluate_phase6.py \
        --checkpoint_dir "$CHECKPOINT_DIR" \
        --config "$CONFIG_PATH" \
        --mode "$MODE" \
        --num_samples "$NUM_SAMPLES" \
        --device "$DEVICE" \
        --output_dir "$OUTPUT_DIR"

    exit 0
fi

# Evaluate all experiments
TOTAL=${#EXPERIMENTS[@]}
CURRENT=0

for EXP_NAME in "${EXPERIMENTS[@]}"; do
    CURRENT=$((CURRENT + 1))

    echo ""
    echo "========================================="
    echo "[$CURRENT/$TOTAL] Evaluating: $EXP_NAME"
    echo "========================================="

    CHECKPOINT_DIR="outputs/$EXP_NAME"
    CONFIG_PATH="/tmp/phase6_configs/${EXP_NAME}.yaml"

    # Check if checkpoint exists
    if [ ! -d "$CHECKPOINT_DIR" ]; then
        echo "Warning: Checkpoint directory not found: $CHECKPOINT_DIR"
        echo "Skipping..."
        continue
    fi

    # Check if config exists
    if [ ! -f "$CONFIG_PATH" ]; then
        echo "Warning: Config file not found: $CONFIG_PATH"
        echo "Skipping..."
        continue
    fi

    # Run evaluation
    python3 scripts/evaluate_phase6.py \
        --checkpoint_dir "$CHECKPOINT_DIR" \
        --config "$CONFIG_PATH" \
        --mode "$MODE" \
        --num_samples "$NUM_SAMPLES" \
        --device "$DEVICE" \
        --output_dir "$OUTPUT_DIR"

    if [ $? -eq 0 ]; then
        echo "✓ Evaluation complete: $EXP_NAME"
    else
        echo "✗ Evaluation failed: $EXP_NAME"
    fi
done

echo ""
echo "========================================="
echo "All evaluations complete!"
echo "========================================="
echo "Results saved to: $OUTPUT_DIR"
echo ""
echo "To view results:"
echo "  ls -lh $OUTPUT_DIR"
echo "  cat $OUTPUT_DIR/*_summary.json"

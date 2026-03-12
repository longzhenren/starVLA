#!/bin/bash
# Mode B Lockstep Evaluation Launcher - Aligned with UAV-Flow-Eval
# 严格锁步闭环评估 - 推理期间暂停仿真
# 支持两种推理模式：Direct (本地模型) 和 HTTP (部署服务器)

set -e

# Default values
CHECKPOINT=""
SERVER_URL=""
GROUND_TRUTH=""
INSTRUCTION="Fly forward 5 meters"
TARGET_X=5.0
TARGET_Y=0.0
TARGET_Z=1.0
MAX_STEPS=50
ENABLE_LOCKSTEP="--enable-lockstep"

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --checkpoint)
            CHECKPOINT="$2"
            shift 2
            ;;
        --server-url)
            SERVER_URL="$2"
            shift 2
            ;;
        --ground-truth)
            GROUND_TRUTH="$2"
            shift 2
            ;;
        --instruction)
            INSTRUCTION="$2"
            shift 2
            ;;
        --target-x)
            TARGET_X="$2"
            shift 2
            ;;
        --target-y)
            TARGET_Y="$2"
            shift 2
            ;;
        --target-z)
            TARGET_Z="$2"
            shift 2
            ;;
        --max-steps)
            MAX_STEPS="$2"
            shift 2
            ;;
        --disable-lockstep)
            ENABLE_LOCKSTEP="--disable-lockstep"
            shift
            ;;
        --batch)
            BATCH="--batch"
            shift
            ;;
        --help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Mode B Lockstep Evaluation - Aligned with UAV-Flow-Eval"
            echo "Supports two inference modes:"
            echo "  1. Direct: Load model locally (--checkpoint)"
            echo "  2. HTTP: Use inference server (--server-url)"
            echo ""
            echo "Options:"
            echo "  --checkpoint PATH       Model checkpoint path (direct inference)"
            echo "  --server-url URL        HTTP inference server URL (deployment mode)"
            echo "  --ground-truth PATH     Ground truth trajectory JSON (for nDTW calculation)"
            echo "  --instruction TEXT      Task instruction (default: 'Fly forward 5 meters')"
            echo "  --target-x FLOAT        Target X coordinate (default: 5.0)"
            echo "  --target-y FLOAT        Target Y coordinate (default: 0.0)"
            echo "  --target-z FLOAT        Target Z coordinate (default: 1.0)"
            echo "  --max-steps INT         Maximum control steps (default: 50)"
            echo "  --disable-lockstep      Disable lockstep mode (default: enabled)"
            echo "  --batch                 Run batch evaluation on all models"
            echo "  --help                  Show this help message"
            echo ""
            echo "Examples:"
            echo "  # Direct inference with local model"
            echo "  $0 --checkpoint outputs/phase3_compare_6k/phase3_compare_6k/checkpoints/best_model"
            echo ""
            echo "  # HTTP inference with deployment server"
            echo "  $0 --server-url http://localhost:8000/predict"
            echo ""
            echo "  # With ground truth for nDTW calculation"
            echo "  $0 --checkpoint <model> --ground-truth data/ground_truth.json"
            echo ""
            echo "  # Batch evaluation"
            echo "  $0 --batch"
            echo ""
            echo "  # Disable lockstep mode"
            echo "  $0 --disable-lockstep"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

# Validate parameters
if [ -z "$CHECKPOINT" ] && [ -z "$SERVER_URL" ] && [ -z "$BATCH" ]; then
    echo "Error: Must provide either --checkpoint or --server-url (or --batch for batch evaluation)"
    exit 1
fi

# Set environment variables
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0

echo "================================================================================"
echo "Mode B Lockstep Evaluation - Aligned with UAV-Flow-Eval"
echo "================================================================================"
if [ -n "$CHECKPOINT" ]; then
    echo "Mode: Direct Inference"
    echo "Checkpoint: $CHECKPOINT"
fi
if [ -n "$SERVER_URL" ]; then
    echo "Mode: HTTP Inference"
    echo "Server URL: $SERVER_URL"
fi
if [ -n "$GROUND_TRUTH" ]; then
    echo "Ground Truth: $GROUND_TRUTH"
    echo "Metrics: nDTW (Normalized Dynamic Time Warping)"
fi
echo "Instruction: $INSTRUCTION"
echo "Target: ($TARGET_X, $TARGET_Y, $TARGET_Z)"
echo "Max Steps: $MAX_STEPS"
echo "Lockstep Mode: $([ "$ENABLE_LOCKSTEP" = "--enable-lockstep" ] && echo "ENABLED" || echo "DISABLED")"
echo "================================================================================"
echo ""

# Run evaluation
if [ -n "$BATCH" ]; then
    python3 scripts/mode_b_lockstep_eval_complete.py \
        $BATCH \
        $ENABLE_LOCKSTEP \
        --max-steps $MAX_STEPS
else
    CMD="python3 scripts/mode_b_lockstep_eval_complete.py"

    if [ -n "$CHECKPOINT" ]; then
        CMD="$CMD --checkpoint \"$CHECKPOINT\""
    fi

    if [ -n "$SERVER_URL" ]; then
        CMD="$CMD --server-url \"$SERVER_URL\""
    fi

    if [ -n "$GROUND_TRUTH" ]; then
        CMD="$CMD --ground-truth \"$GROUND_TRUTH\""
    fi

    CMD="$CMD --instruction \"$INSTRUCTION\""
    CMD="$CMD --target-x $TARGET_X"
    CMD="$CMD --target-y $TARGET_Y"
    CMD="$CMD --target-z $TARGET_Z"
    CMD="$CMD --max-steps $MAX_STEPS"
    CMD="$CMD $ENABLE_LOCKSTEP"

    eval $CMD
fi

#!/bin/bash
# Mode B Evaluation with Ground Truth and Asset Support
# 带ground truth和asset支持的Mode B评估启动脚本

set -e

# 默认参数
CHECKPOINT=""
SERVER_URL=""
TASK=""
BATCH=""
MAX_TASKS=0
MAX_STEPS=50
DISABLE_LOCKSTEP=""
OUTPUT="outputs/gt_evaluation/results.json"
IMAGE_BASE="http://127.0.0.1:8081"

# 解析参数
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
        --task)
            TASK="$2"
            shift 2
            ;;
        --batch)
            BATCH="--batch"
            shift
            ;;
        --max-tasks)
            MAX_TASKS="$2"
            shift 2
            ;;
        --max-steps)
            MAX_STEPS="$2"
            shift 2
            ;;
        --disable-lockstep)
            DISABLE_LOCKSTEP="--disable-lockstep"
            shift
            ;;
        --output)
            OUTPUT="$2"
            shift 2
            ;;
        --image-base)
            IMAGE_BASE="$2"
            shift 2
            ;;
        --help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Mode B Evaluation with Ground Truth and Asset Support"
            echo ""
            echo "Options:"
            echo "  --checkpoint PATH       Model checkpoint path (direct inference)"
            echo "  --server-url URL        HTTP inference server URL (deployment mode)"
            echo "  --task NAME             Single task name to evaluate"
            echo "  --batch                 Run batch evaluation on all tasks"
            echo "  --max-tasks N           Maximum number of tasks (0=all)"
            echo "  --max-steps N           Maximum control steps per task (default: 50)"
            echo "  --disable-lockstep      Disable lockstep mode"
            echo "  --output PATH           Output results file (default: outputs/gt_evaluation/results.json)"
            echo "  --image-base URL        PegasusSimulator HTTP base URL (default: http://127.0.0.1:8081)"
            echo "  --help                  Show this help message"
            echo ""
            echo "Examples:"
            echo "  # Single task evaluation"
            echo "  $0 --checkpoint outputs/phase3_compare_6k/checkpoints/best_model --task 2025-03-30_11-49-14"
            echo ""
            echo "  # Batch evaluation (first 10 tasks)"
            echo "  $0 --checkpoint outputs/phase3_compare_6k/checkpoints/best_model --batch --max-tasks 10"
            echo ""
            echo "  # HTTP inference mode"
            echo "  $0 --server-url http://localhost:8000/predict --task 2025-03-30_11-49-14"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

# 验证参数
if [ -z "$CHECKPOINT" ] && [ -z "$SERVER_URL" ]; then
    echo "Error: Must provide either --checkpoint or --server-url"
    exit 1
fi

if [ -z "$TASK" ] && [ -z "$BATCH" ]; then
    echo "Error: Must provide either --task or --batch"
    exit 1
fi

# 设置环境变量
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0

echo "================================================================================"
echo "Mode B Evaluation with Ground Truth and Asset Support"
echo "================================================================================"
if [ -n "$CHECKPOINT" ]; then
    echo "Mode: Direct Inference"
    echo "Checkpoint: $CHECKPOINT"
fi
if [ -n "$SERVER_URL" ]; then
    echo "Mode: HTTP Inference"
    echo "Server URL: $SERVER_URL"
fi
if [ -n "$TASK" ]; then
    echo "Task: $TASK"
fi
if [ -n "$BATCH" ]; then
    echo "Batch Mode: Enabled"
    echo "Max Tasks: $MAX_TASKS"
fi
echo "Max Steps: $MAX_STEPS"
echo "Lockstep: $([ -z "$DISABLE_LOCKSTEP" ] && echo "ENABLED" || echo "DISABLED")"
echo "Output: $OUTPUT"
echo "Image Base: $IMAGE_BASE"
echo "================================================================================"
echo ""

# 构建命令（使用conda环境中的Python）
CMD="/home/user/miniconda3/envs/uav-vla/bin/python scripts/eval_with_gt/eval_with_gt.py"

if [ -n "$CHECKPOINT" ]; then
    CMD="$CMD --checkpoint \"$CHECKPOINT\""
fi

if [ -n "$SERVER_URL" ]; then
    CMD="$CMD --server-url \"$SERVER_URL\""
fi

if [ -n "$TASK" ]; then
    CMD="$CMD --task \"$TASK\""
fi

if [ -n "$BATCH" ]; then
    CMD="$CMD $BATCH"
    CMD="$CMD --max-tasks $MAX_TASKS"
fi

CMD="$CMD --max-steps $MAX_STEPS"

if [ -n "$DISABLE_LOCKSTEP" ]; then
    CMD="$CMD $DISABLE_LOCKSTEP"
fi

CMD="$CMD --output \"$OUTPUT\""
CMD="$CMD --image-base \"$IMAGE_BASE\""

# 执行评估
eval $CMD

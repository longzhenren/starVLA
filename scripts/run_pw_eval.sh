#!/bin/bash
# PW模式闭环评估测试
# PW Mode Closed-Loop Evaluation Test

set -e

# 激活conda环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate uav-vla

# 设置环境变量
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0

# 配置参数
CHECKPOINT="outputs/uav_vla/fulldata_pw_10k/checkpoints/best_model"
INSTRUCTION="Fly forward 5 meters"
TARGET_X=5.0
TARGET_Y=0.0
TARGET_Z=1.0
MAX_STEPS=100

# 创建日志目录
mkdir -p logs/eval_pw_mode

# 运行评估
LOG_FILE="logs/eval_pw_mode/eval_$(date +%Y%m%d_%H%M%S).log"

echo "=========================================="
echo "PW模式闭环评估测试"
echo "PW Mode Closed-Loop Evaluation Test"
echo "=========================================="
echo "Checkpoint: $CHECKPOINT"
echo "Instruction: $INSTRUCTION"
echo "Target: ($TARGET_X, $TARGET_Y, $TARGET_Z)"
echo "Max Steps: $MAX_STEPS"
echo "Log File: $LOG_FILE"
echo "=========================================="

python3 scripts/mode_b_lockstep_eval_complete.py \
    --checkpoint "$CHECKPOINT" \
    --instruction "$INSTRUCTION" \
    --target-x $TARGET_X \
    --target-y $TARGET_Y \
    --target-z $TARGET_Z \
    --max-steps $MAX_STEPS \
    --disable-lockstep \
    2>&1 | tee "$LOG_FILE"

echo ""
echo "=========================================="
echo "评估完成！"
echo "Evaluation Complete!"
echo "=========================================="
echo "日志文件: $LOG_FILE"

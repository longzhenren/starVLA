#!/bin/bash
# 自动监控训练进度并分析评估结果
# Auto-monitor training progress and analyze evaluation results

set -e

# 配置
LOG_FILE="/tmp/claude-1000/-home-user-vla-starVLA/tasks/b05397e.output"
JSONL_LOG="outputs/uav_vla_delta_depth/uav_vla_delta_depth_fulldata/training_log.jsonl"
ANALYSIS_SCRIPT="scripts/analyze_evaluation.py"
TARGET_STEP=4000
CHECK_INTERVAL=10  # 每10秒检查一次

echo "============================================================"
echo "训练监控与评估分析"
echo "Training Monitor and Evaluation Analysis"
echo "============================================================"
echo "目标步骤: $TARGET_STEP"
echo "检查间隔: ${CHECK_INTERVAL}秒"
echo "============================================================"
echo ""

# 检查训练是否已经到达目标步骤
check_step_reached() {
    if [ -f "$LOG_FILE" ]; then
        grep -q "Step $TARGET_STEP" "$LOG_FILE"
        return $?
    else
        return 1
    fi
}

# 检查评估是否完成
check_evaluation_complete() {
    if [ -f "$JSONL_LOG" ]; then
        # 检查 JSONL 日志中是否有步骤 4000 的评估结果
        grep -q "\"step\": $TARGET_STEP" "$JSONL_LOG" && grep -q "\"eval\"" "$JSONL_LOG"
        return $?
    else
        return 1
    fi
}

# 获取当前训练步数
get_current_step() {
    if [ -f "$LOG_FILE" ]; then
        tail -100 "$LOG_FILE" | grep -oP "Step \K[0-9]+" | tail -1
    else
        echo "0"
    fi
}

# 主监控循环
echo "开始监控训练进度..."
while true; do
    CURRENT_STEP=$(get_current_step)
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] 当前步数: $CURRENT_STEP / $TARGET_STEP"

    # 检查是否到达目标步骤
    if check_step_reached; then
        echo ""
        echo "✓ 已到达步骤 $TARGET_STEP"
        echo "等待评估完成..."

        # 等待评估完成（最多等待 5 分钟）
        WAIT_COUNT=0
        MAX_WAIT=30  # 30次 * 10秒 = 5分钟

        while [ $WAIT_COUNT -lt $MAX_WAIT ]; do
            if check_evaluation_complete; then
                echo ""
                echo "✓ 评估完成"
                echo ""
                echo "============================================================"
                echo "开始分析评估结果"
                echo "============================================================"
                echo ""

                # 运行分析脚本
                python "$ANALYSIS_SCRIPT" "$JSONL_LOG" "$TARGET_STEP"

                echo ""
                echo "============================================================"
                echo "分析完成"
                echo "============================================================"
                exit 0
            fi

            sleep $CHECK_INTERVAL
            WAIT_COUNT=$((WAIT_COUNT + 1))
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] 等待评估完成... ($WAIT_COUNT/$MAX_WAIT)"
        done

        echo ""
        echo "警告: 评估超时（等待超过 5 分钟）"
        echo "请手动检查训练日志"
        exit 1
    fi

    # 如果已经超过目标步骤但没有检测到，可能是日志格式问题
    if [ "$CURRENT_STEP" -gt "$TARGET_STEP" ]; then
        echo ""
        echo "警告: 当前步数 ($CURRENT_STEP) 已超过目标步骤 ($TARGET_STEP)"
        echo "但未检测到评估结果，请手动检查日志"
        exit 1
    fi

    sleep $CHECK_INTERVAL
done

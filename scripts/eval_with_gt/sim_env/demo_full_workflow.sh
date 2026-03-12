#!/bin/bash
# Mode B评估完整流程示例脚本
# 演示从启动环境到运行评估的完整流程

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

echo "========================================"
echo "Mode B评估完整流程演示"
echo "========================================"
echo ""
echo "本脚本将演示完整的评估流程："
echo "  1. 检查依赖"
echo "  2. 启动评估环境"
echo "  3. 运行单任务评估"
echo "  4. 停止环境"
echo ""
read -p "按Enter键继续..."

# 步骤1：检查依赖
echo ""
echo "========================================"
echo "步骤1：检查依赖"
echo "========================================"
bash "${SCRIPT_DIR}/check_dependencies.sh"
if [ $? -ne 0 ]; then
    echo "依赖检查失败，请先解决问题"
    exit 1
fi

# 步骤2：启动评估环境
echo ""
echo "========================================"
echo "步骤2：启动评估环境"
echo "========================================"
echo "注意：首次启动可能需要5-10分钟"
echo ""
read -p "按Enter键启动环境..."

bash "${SCRIPT_DIR}/start_eval_sim.sh"
if [ $? -ne 0 ]; then
    echo "环境启动失败"
    exit 1
fi

# 等待用户确认环境就绪
echo ""
read -p "环境已启动，按Enter键继续运行评估..."

# 步骤3：运行评估
echo ""
echo "========================================"
echo "步骤3：运行单任务评估"
echo "========================================"

cd "${PROJECT_ROOT}"

# 检查checkpoint是否存在
CHECKPOINT="outputs/phase3_compare_6k/phase3_compare_6k/checkpoints/best_model"
if [ ! -d "${CHECKPOINT}" ]; then
    echo "警告：Checkpoint不存在: ${CHECKPOINT}"
    echo "请使用实际存在的checkpoint路径"
    CHECKPOINT="outputs/phase3_compare_8k/phase3_compare_8k/checkpoints/best_model"
    echo "尝试使用: ${CHECKPOINT}"
fi

# 运行评估
echo "运行评估任务: 2025-03-30_11-49-14"
bash scripts/eval_with_gt/run_gt_eval.sh \
    --checkpoint "${CHECKPOINT}" \
    --task 2025-03-30_11-49-14

EVAL_STATUS=$?

# 步骤4：停止环境
echo ""
echo "========================================"
echo "步骤4：停止评估环境"
echo "========================================"
read -p "按Enter键停止环境..."

bash "${SCRIPT_DIR}/stop_eval_sim.sh"

# 总结
echo ""
echo "========================================"
echo "评估流程完成"
echo "========================================"
if [ ${EVAL_STATUS} -eq 0 ]; then
    echo "✓ 评估成功完成"
else
    echo "✗ 评估失败（退出码: ${EVAL_STATUS}）"
fi
echo ""
echo "查看更多信息："
echo "  cat ${SCRIPT_DIR}/README.md"

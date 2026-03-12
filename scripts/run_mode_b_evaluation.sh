#!/bin/bash
# Mode B闭环评估测试
# Mode B Closed-Loop Evaluation Test

set -e

echo "============================================================"
echo "Mode B闭环评估测试"
echo "Mode B Closed-Loop Evaluation Test"
echo "============================================================"
echo "开始时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================================"
echo ""

# 激活conda环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate uav-vla

# 确保在项目根目录
cd /home/user/vla/starVLA

# 检查模型checkpoint是否存在
CHECKPOINT_PATH="outputs/baseline_full/final_model/model.pt"

if [ ! -f "$CHECKPOINT_PATH" ]; then
    echo "错误: 找不到baseline模型checkpoint: $CHECKPOINT_PATH"
    echo "请先完成baseline完整训练"
    exit 1
fi

echo "使用模型: $CHECKPOINT_PATH"
echo "评估模式: Mode B (Pymavlink Control)"
echo ""

# 创建输出目录
mkdir -p outputs/mode_b_evaluation

# 运行闭环评估
echo "开始Mode B闭环评估..."
python3 -m starVLA.evaluation.evaluator.closed_loop_evaluator \
    --config starVLA/config/training/baseline_full_training.yaml \
    --checkpoint "$CHECKPOINT_PATH" \
    --mode pymavlink \
    --tasks starVLA/evaluation/tests/example_tasks.json \
    --output outputs/mode_b_evaluation/results.json \
    2>&1 | tee outputs/mode_b_evaluation/evaluation.log

echo ""
echo "============================================================"
echo "Mode B评估完成"
echo "============================================================"
echo "结束时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo ""

# 显示结果摘要
if [ -f "outputs/mode_b_evaluation/results.json" ]; then
    echo "评估结果:"
    python3 -c "
import json
with open('outputs/mode_b_evaluation/results.json') as f:
    results = json.load(f)
    print(f\"  成功率: {results['success_rate']:.2%}\")
    print(f\"  平均步数: {results['avg_steps']:.1f}\")
    print(f\"  平均最终距离: {results['avg_final_distance']:.3f}m\")
    print(f\"  总任务数: {results['total_tasks']}\")
    print(f\"  成功任务数: {results['successful_tasks']}\")
"
fi

echo ""
echo "详细结果: outputs/mode_b_evaluation/results.json"
echo "评估日志: outputs/mode_b_evaluation/evaluation.log"
echo "============================================================"

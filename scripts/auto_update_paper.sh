#!/bin/bash
# 自动更新论文结果
# Automatically update paper with experiment results

set -e

echo "============================================================"
echo "自动论文更新工作流"
echo "Automated Paper Update Workflow"
echo "============================================================"
echo ""

# 等待8小时实验管道完成
echo "[1/3] 等待实验管道完成..."
echo "Waiting for experiment pipeline to complete..."

PIPELINE_LOG="outputs/8hour_experiments_main.log"
EXPERIMENTS_DIR="outputs/8hour_experiments"

# 检查管道是否正在运行
while ps aux | grep -E "run_8hour_experiments.sh" | grep -v grep > /dev/null; do
    # 显示进度
    if [ -f "$PIPELINE_LOG" ]; then
        COMPLETED=$(grep -c "✓ 实验.*完成" "$PIPELINE_LOG" 2>/dev/null || echo "0")
        echo "  进度: $COMPLETED/9 实验完成"
    fi
    sleep 60  # 每分钟检查一次
done

echo "✓ 实验管道已完成"
echo ""

# 提取实验结果
echo "[2/3] 提取实验结果..."
echo "Extracting experiment results..."

python3 scripts/extract_8hour_results.py \
    --output-dir "$EXPERIMENTS_DIR" \
    --save-path "$EXPERIMENTS_DIR/summary.json"

if [ $? -ne 0 ]; then
    echo "✗ 结果提取失败"
    exit 1
fi

echo "✓ 结果提取完成"
echo ""

# 更新论文
echo "[3/3] 更新论文..."
echo "Updating paper..."

python3 scripts/update_paper_with_results.py \
    "$EXPERIMENTS_DIR/summary.json" \
    "docs"

if [ $? -ne 0 ]; then
    echo "✗ 论文更新失败"
    exit 1
fi

echo "✓ 论文更新完成"
echo ""

# 显示最终摘要
echo "============================================================"
echo "工作流完成"
echo "Workflow Complete"
echo "============================================================"
echo ""
echo "生成的文件:"
echo "  - $EXPERIMENTS_DIR/summary.json (实验结果摘要)"
echo "  - docs/tables/hyperparameter_search.tex (超参数搜索表格)"
echo "  - docs/tables/loss_ablation.tex (损失函数消融表格)"
echo "  - docs/tables/ablation_study.tex (消融实验表格)"
echo "  - docs/results_section.tex (结果章节)"
echo ""
echo "下一步:"
echo "  1. 查看实验结果: cat $EXPERIMENTS_DIR/summary.json"
echo "  2. 查看论文更新: cat docs/results_section.tex"
echo "  3. 编译论文以查看最终效果"
echo ""
echo "============================================================"

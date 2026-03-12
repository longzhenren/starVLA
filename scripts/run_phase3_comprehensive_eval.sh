#!/bin/bash
# Phase 3: 全面评估实验自动执行脚本
# Comprehensive Evaluation Experiments Auto-Execution

set -e
set -o pipefail

echo "============================================================"
echo "Phase 3: 全面评估实验 (使用最佳超参数)"
echo "Comprehensive Evaluation with Best Hyperparameters"
echo "============================================================"
echo "开始时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================================"
echo ""

# 激活conda环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate uav-vla

# 设置离线模式
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# 确保在项目根目录
cd /home/user/vla/starVLA

# 创建输出目录
mkdir -p outputs/phase3_logs

# 运行Python实验脚本
echo "执行Phase 3全面评估实验..."
python3 scripts/phase3_comprehensive_eval.py

echo ""
echo "============================================================"
echo "Phase 3实验完成"
echo "============================================================"
echo "结束时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo ""
echo "查看结果:"
echo "  日志目录: outputs/phase3_logs/"
echo "  结果文件: outputs/phase3_logs/phase3_results.json"
echo "============================================================"

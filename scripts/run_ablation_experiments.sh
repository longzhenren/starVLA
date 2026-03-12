#!/bin/bash
# 执行Phase 3消融实验
# Execute Phase 3 Ablation Experiments

set -e
set -o pipefail

echo "============================================================"
echo "Phase 3: 消融实验"
echo "Phase 3: Ablation Experiments"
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
mkdir -p outputs/ablation_experiments

# 记录开始时间
START_TIME=$(date +%s)

# 实验计数器
EXPERIMENT_COUNT=0
SUCCESS_COUNT=0

# 运行单个实验的函数
run_experiment() {
    local EXP_NAME=$1
    local CONFIG_FILE=$2
    local DESCRIPTION=$3

    EXPERIMENT_COUNT=$((EXPERIMENT_COUNT + 1))

    echo ""
    echo "========================================================================"
    echo "消融实验 #$EXPERIMENT_COUNT: $EXP_NAME"
    echo "描述: $DESCRIPTION"
    echo "配置文件: $CONFIG_FILE"
    echo "========================================================================"
    echo ""

    # 运行训练
    echo "开始训练..."
    if CUDA_VISIBLE_DEVICES=0 python3 -m starVLA.training.train_uav_vla \
        --config_yaml starVLA/config/training/$CONFIG_FILE \
        2>&1 | tee outputs/ablation_experiments/${EXP_NAME}.log; then

        echo "✓ 实验 $EXP_NAME 完成"
        SUCCESS_COUNT=$((SUCCESS_COUNT + 1))

        # 提取结果
        NDTW=$(grep "eval/ndtw_mean" "outputs/ablation_experiments/${EXP_NAME}.log" | tail -1 | grep -oP 'eval/ndtw_mean=\K[\d.]+' 2>/dev/null || echo "N/A")
        ATE=$(grep "eval/ate_mean" "outputs/ablation_experiments/${EXP_NAME}.log" | tail -1 | grep -oP 'eval/ate_mean=\K[\d.]+' 2>/dev/null || echo "N/A")
        FDE=$(grep "eval/fde_mean" "outputs/ablation_experiments/${EXP_NAME}.log" | tail -1 | grep -oP 'eval/fde_mean=\K[\d.]+' 2>/dev/null || echo "N/A")

        echo "  结果: NDTW=$NDTW, ATE=$ATE, FDE=$FDE"
    else
        echo "✗ 实验 $EXP_NAME 失败"
    fi

    return 0
}

# 实验7: 无深度信息
run_experiment "ablation_no_depth" "uav_vla_delta_baseline.yaml" "Without depth information"

# 实验8: 无Delta模式
run_experiment "ablation_no_delta" "ablation_no_delta.yaml" "Without delta positioning"

# 实验9: 仅基础损失
run_experiment "ablation_base_only" "ablation_base_only.yaml" "Base loss only"

# ============================================================
# 总结
# ============================================================
echo ""
echo "========================================================================"
echo "消融实验完成"
echo "========================================================================"
echo "结束时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "总实验数: $EXPERIMENT_COUNT"
echo "成功数: $SUCCESS_COUNT"
echo "失败数: $((EXPERIMENT_COUNT - SUCCESS_COUNT))"

END_TIME=$(date +%s)
TOTAL_ELAPSED=$((END_TIME - START_TIME))
TOTAL_HOURS=$((TOTAL_ELAPSED / 3600))
TOTAL_MINUTES=$(((TOTAL_ELAPSED % 3600) / 60))

echo "总耗时: ${TOTAL_HOURS}小时${TOTAL_MINUTES}分钟"
echo ""
echo "下一步: 提取所有结果并更新论文"
echo "  python3 scripts/extract_8hour_results.py"
echo "  python3 scripts/update_paper_with_results.py"
echo "========================================================================"

#!/bin/bash
# 并行评估 exp009-016 全部 8 个实验
# 每个实验使用 4 槽位并行评估，预计 ~1.5-2h/实验，总计 ~12-16h

PYTHON=/home/user/miniconda3/envs/uav-vla/bin/python
SCRIPT=/home/user/vla/starVLA/eval_system/run_parallel_eval_save.py
CKPT_BASE=/home/user/best_checkpoints
FRAMEWORK=/home/user/vla/starVLA-4B
NUM_SLOTS=4

# 获取当前时间戳，格式为 20231027_103000
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

for EXP in exp013 exp014 exp015 exp016 exp009 exp010 exp011 exp012; do
    echo ""
    echo "================================================================"
    echo "  开始并行评估: $EXP  (${NUM_SLOTS}槽位)  $(date)"
    echo "================================================================"

    # 在 results-dir 路径最后加上时间戳变量
    # 路径示例: .../results/exp013/20231027_103000
    CURRENT_RESULTS_DIR="/home/user/vla/starVLA/eval_system/results/${EXP}/${TIMESTAMP}"

    $PYTHON $SCRIPT \
        --checkpoint ${CKPT_BASE}/${EXP}_step_62556 \
        --framework-code $FRAMEWORK \
        --exp-name $EXP \
        --num-slots $NUM_SLOTS \
        --save-records \
        --results-dir "${CURRENT_RESULTS_DIR}"

    echo "  完成: $EXP  $(date)"
    echo ""
done

echo "全部 8 个实验评估完成！ $(date)"

#!/bin/bash
# 并行评估 exp009-016 全部 8 个实验
# 每个实验使用 4 槽位并行评估，预计 ~1.5-2h/实验，总计 ~12-16h

PYTHON=/home/user/miniconda3/envs/uav-vla/bin/python
SCRIPT=/home/user/vla/starVLA/eval_system/run_parallel_eval.py
CKPT_BASE=/home/user/best_checkpoints
FRAMEWORK=/home/user/vla/starVLA-4B
NUM_SLOTS=4

for EXP in exp013 exp014 exp015 exp016 exp009 exp010 exp011 exp012; do
    echo ""
    echo "================================================================"
    echo "  开始并行评估: $EXP  (${NUM_SLOTS}槽位)  $(date)"
    echo "================================================================"

    $PYTHON $SCRIPT \
        --checkpoint ${CKPT_BASE}/${EXP}_step_62556 \
        --framework-code $FRAMEWORK \
        --exp-name $EXP \
        --num-slots $NUM_SLOTS

    echo "  完成: $EXP  $(date)"
    echo ""
done

echo "全部 8 个实验评估完成！ $(date)"

#!/bin/bash
# 串行评估 exp009-016 全部 8 个实验
# 每个实验 273 个任务，约 4-5 小时
# 总计约 32-40 小时

PYTHON=/home/user/miniconda3/envs/uav-vla/bin/python
SCRIPT=/home/user/vla/starVLA/eval_system/run_batch_eval.py
CKPT_BASE=/home/user/best_checkpoints
FRAMEWORK=/home/user/vla/starVLA-4B

for EXP in exp013 exp014 exp015 exp016 exp009 exp010 exp011 exp012; do
    echo ""
    echo "================================================================"
    echo "  开始评估: $EXP  $(date)"
    echo "================================================================"
    
    $PYTHON $SCRIPT \
        --checkpoint ${CKPT_BASE}/${EXP}_step_62556 \
        --framework-code $FRAMEWORK \
        --exp-name $EXP
    
    echo "  完成: $EXP  $(date)"
    echo ""
done

echo "全部 8 个实验评估完成！ $(date)"

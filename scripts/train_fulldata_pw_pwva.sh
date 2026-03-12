#!/bin/bash
# 全数据PW和PWVA模式训练启动脚本
# Full Data PW and PWVA Mode Training Launch Script

set -e

# 激活conda环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate uav-vla

# 设置环境变量
export CUDA_VISIBLE_DEVICES=0
export HF_ENDPOINT=https://hf-mirror.com
export WANDB_API_KEY=local-d0e5e8c8e0e0e0e0e0e0e0e0e0e0e0e0e0e0e0e0

# 工作目录
cd /home/user/vla/starVLA

echo "=========================================="
echo "全数据PW/PWVA模式训练"
echo "=========================================="
echo "数据路径: /media/user/APP/parquet_files/"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "=========================================="

# 选择实验
echo ""
echo "请选择要运行的实验:"
echo "1) PW模式 (6维: 位置delta + 姿态delta)"
echo "2) PWVA模式 (12维: 位置delta + 姿态delta + 速度 + 加速度)"
echo "3) 两个实验依次运行"
echo ""
read -p "请输入选择 (1/2/3): " choice

case $choice in
    1)
        echo ""
        echo "=========================================="
        echo "启动实验: PW模式"
        echo "模式: PW (6维)"
        echo "=========================================="
        python -m starVLA.training.train_uav_vla_hydra \
            data=uav_pw \
            run_id=fulldata_pw_10k \
            trainer.max_train_steps=10000 \
            trainer.save_interval=2000 \
            trainer.eval_interval=2000 \
            2>&1 | tee logs/fulldata_pw_10k_$(date +%Y%m%d_%H%M%S).log
        ;;
    2)
        echo ""
        echo "=========================================="
        echo "启动实验: PWVA模式"
        echo "模式: PWVA (12维)"
        echo "=========================================="
        python -m starVLA.training.train_uav_vla_hydra \
            data=uav_pwva \
            run_id=fulldata_pwva_10k \
            trainer.max_train_steps=10000 \
            trainer.save_interval=2000 \
            trainer.eval_interval=2000 \
            2>&1 | tee logs/fulldata_pwva_10k_$(date +%Y%m%d_%H%M%S).log
        ;;
    3)
        echo ""
        echo "=========================================="
        echo "依次运行两个实验"
        echo "=========================================="

        echo ""
        echo ">>> 实验 1/2: PW模式"
        python -m starVLA.training.train_uav_vla_hydra \
            data=uav_pw \
            run_id=fulldata_pw_10k \
            trainer.max_train_steps=10000 \
            trainer.save_interval=2000 \
            trainer.eval_interval=2000 \
            2>&1 | tee logs/fulldata_pw_10k_$(date +%Y%m%d_%H%M%S).log

        echo ""
        echo ">>> 实验 2/2: PWVA模式"
        python -m starVLA.training.train_uav_vla_hydra \
            data=uav_pwva \
            run_id=fulldata_pwva_10k \
            trainer.max_train_steps=10000 \
            trainer.save_interval=2000 \
            trainer.eval_interval=2000 \
            2>&1 | tee logs/fulldata_pwva_10k_$(date +%Y%m%d_%H%M%S).log

        echo ""
        echo "=========================================="
        echo "两个实验全部完成！"
        echo "=========================================="
        ;;
    *)
        echo "无效选择，退出"
        exit 1
        ;;
esac

echo ""
echo "=========================================="
echo "训练完成！"
echo "=========================================="

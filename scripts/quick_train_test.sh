#!/bin/bash
# Quick training test with minimal steps

set -e

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate uav-vla

# Set HuggingFace mirror
export HF_ENDPOINT=https://hf-mirror.com

# Run training with minimal steps for testing
python -m starVLA.training.train_uav_vla \
    --config_yaml starVLA/config/training/uav_vla_hf.yaml \
    trainer.max_train_steps=10 \
    trainer.eval_interval=5 \
    trainer.save_interval=10 \
    trainer.gradient_accumulation_steps=1 \
    data.batch_size=1 \
    data.num_workers=0

#!/bin/bash
# Setup script for OpenVLA environment

set -e

echo "Activating openvla-env..."
source /root/miniconda3/bin/activate openvla-env

echo "Installing transformers 4.40.1..."
pip install transformers==4.40.1 tokenizers==0.19.1

echo "Installing OpenVLA dependencies..."
pip install draccus timm jsonlines einops accelerate peft datasets wandb pillow numpy pandas scipy omegaconf hydra-core

echo "Installing flash-attn (may take a while)..."
pip install flash-attn --no-build-isolation || echo "Warning: flash-attn installation failed, will try to run without it"

echo "Installing additional dependencies..."
pip install opencv-python matplotlib seaborn tqdm

echo "OpenVLA environment setup complete!"
conda list | grep -E "(torch|transformers|flash)"

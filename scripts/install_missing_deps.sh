#!/bin/bash
# Install missing dependencies in conda environment

set -e

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate uav-vla

echo "Installing missing dependencies..."

# Install decord (video decoding library)
pip install decord

# Install timm (PyTorch Image Models)
pip install timm

echo ""
echo "All dependencies installed successfully!"

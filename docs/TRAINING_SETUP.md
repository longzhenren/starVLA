# UAV-VLA Training Setup Guide

## Environment Setup

### 1. Create Conda Environment

```bash
conda create -n uav-vla python=3.10 -y
conda activate uav-vla
```

### 2. Install Dependencies

```bash
# Core dependencies
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# ML frameworks
pip install transformers accelerate peft datasets wandb

# Utilities
pip install hydra-core omegaconf pillow numpy pandas scipy matplotlib

# Optional: Flash Attention 2 (for faster training)
pip install flash-attn --no-build-isolation
```

## Training with HuggingFace Dataset

### Quick Start

```bash
# Configure HuggingFace mirror (for China users)
export HF_ENDPOINT=https://hf-mirror.com

# Run training
bash scripts/train_hf_uav.sh
```

### Configuration

Training configuration: `starVLA/config/training/uav_vla_hf.yaml`

Key parameters:
- **Model**: Qwen3-VL + GR00T (Flow-matching)
- **Training mode**: LoRA (r=16, alpha=32)
- **Dataset**: AmurBear/uav-flow3 (streaming mode)
- **Samples**: 800 train + 200 val
- **Horizon**: 10 steps
- **Output**: PVA (Position + Velocity + Acceleration)

### Manual Training Command

```bash
export HF_ENDPOINT=https://hf-mirror.com

python3 -m starVLA.training.train_uav_vla \
    --config_yaml starVLA/config/training/uav_vla_hf.yaml \
    framework.name=QwenGR00T \
    training_mode=lora
```

## Project Structure

```
starVLA/
├── config/training/
│   ├── uav_vla.yaml          # Local CSV dataset config
│   └── uav_vla_hf.yaml       # HuggingFace dataset config
├── dataloader/
│   ├── uav/                  # Local UAV dataset
│   │   ├── state_manager.py
│   │   ├── local_frame.py
│   │   └── uav_dataset.py
│   └── hf_uav_dataset.py     # HuggingFace dataset
├── losses/                   # Modular loss functions
├── metrics/                  # Trajectory metrics (DTW, NDTW, ATE, FDE)
├── training/
│   ├── lora_utils.py         # LoRA integration
│   └── train_uav_vla.py      # Main trainer
└── utils/
    ├── visualization.py      # Trajectory visualization
    └── checkpoint_manager.py # Best checkpoint management
```

## Features

- ✅ **Streaming mode**: No need to download entire dataset
- ✅ **LoRA training**: Parameter-efficient fine-tuning
- ✅ **Modular losses**: Huber, RMSE, Endpoint, Smoothness, Physics, Directional
- ✅ **Trajectory metrics**: DTW, NDTW, ATE, FDE
- ✅ **WandB integration**: Automatic logging and visualization
- ✅ **Best checkpoint**: Auto-save based on NDTW metric

## Troubleshooting

### HuggingFace Access Token

If you need to access gated datasets, set your token:

```bash
export HF_TOKEN=your_token_here
```

### CUDA Out of Memory

Reduce batch size in config:

```yaml
datasets:
  vla_data:
    per_device_batch_size: 2  # Reduce from 4
```

### Slow Download

Use HuggingFace mirror:

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

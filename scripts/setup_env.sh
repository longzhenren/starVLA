#!/bin/bash
# ============================================================================
# UAV-VLA Environment Setup Script
# Copyright 2026 UAV-VLA Embodied AI Laboratory
# ============================================================================
#
# Usage:
#   ./scripts/setup_env.sh                    # Full setup
#   ./scripts/setup_env.sh --deps-only        # Install dependencies only
#   ./scripts/setup_env.sh --download-model   # Download models only
#   ./scripts/setup_env.sh --help
#
# ============================================================================

set -e

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m'

# Project root
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

# ============================================================================
# Configuration
# ============================================================================

# Default models to download
QWEN_VL_MODEL="Qwen/Qwen2.5-VL-3B-Instruct"
QWEN_VL_7B_MODEL="Qwen/Qwen2.5-VL-7B-Instruct"

# Model cache directory
MODEL_CACHE_DIR="${HF_HOME:-$HOME/.cache/huggingface}/hub"

# Checkpoint URLs (customize these)
CHECKPOINT_BASE_URL="https://huggingface.co/uav-vla-lab/starVLA-checkpoints/resolve/main"

# Available checkpoints
declare -A CHECKPOINTS=(
    ["gr00t_pva_lora"]="gr00t_pva_lora_balanced.tar.gz"
    ["gr00t_pv_lora"]="gr00t_pv_lora_balanced.tar.gz"
    ["oft_pva_lora"]="oft_pva_lora_balanced.tar.gz"
)

# ============================================================================
# Helper Functions
# ============================================================================

print_header() {
    echo -e "${BLUE}============================================================================${NC}"
    echo -e "${BLUE}  $1${NC}"
    echo -e "${BLUE}============================================================================${NC}"
}

print_step() {
    echo -e "${GREEN}[STEP] $1${NC}"
}

print_info() {
    echo -e "${CYAN}[INFO] $1${NC}"
}

print_warn() {
    echo -e "${YELLOW}[WARN] $1${NC}"
}

print_error() {
    echo -e "${RED}[ERROR] $1${NC}"
}

check_command() {
    if ! command -v "$1" &> /dev/null; then
        print_error "$1 is not installed"
        return 1
    fi
    return 0
}

# ============================================================================
# Help
# ============================================================================

show_help() {
    cat << 'EOF'

UAV-VLA Environment Setup Script

USAGE:
    ./scripts/setup_env.sh [OPTIONS]

OPTIONS:
    --help, -h              Show this help message
    --deps-only             Install dependencies only (skip model download)
    --download-model        Download models only (skip dependency installation)
    --model MODEL           Specify model to download:
                              - qwen-3b (default): Qwen2.5-VL-3B-Instruct
                              - qwen-7b: Qwen2.5-VL-7B-Instruct
                              - all: Both models
    --checkpoint CKPT       Download specific checkpoint:
                              - gr00t_pva_lora (recommended)
                              - gr00t_pv_lora
                              - oft_pva_lora
                              - all: All checkpoints
    --output-dir DIR        Checkpoint output directory (default: checkpoints/)
    --use-conda             Use conda instead of venv
    --env-name NAME         Environment name (default: starvla)
    --skip-verify           Skip installation verification
    --china-mirror          Use China mirror for pip

EXAMPLES:
    # Full setup with default 3B model
    ./scripts/setup_env.sh

    # Setup with 7B model
    ./scripts/setup_env.sh --model qwen-7b

    # Download specific checkpoint
    ./scripts/setup_env.sh --checkpoint gr00t_pva_lora

    # Use conda environment
    ./scripts/setup_env.sh --use-conda --env-name uav_vla

    # Dependencies only (China mirror)
    ./scripts/setup_env.sh --deps-only --china-mirror

EOF
}

# ============================================================================
# Parse Arguments
# ============================================================================

DEPS_ONLY=false
DOWNLOAD_ONLY=false
MODEL_TO_DOWNLOAD="qwen-3b"
CHECKPOINT_TO_DOWNLOAD=""
OUTPUT_DIR="checkpoints"
USE_CONDA=false
ENV_NAME="starvla"
SKIP_VERIFY=false
CHINA_MIRROR=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --help|-h)
            show_help
            exit 0
            ;;
        --deps-only)
            DEPS_ONLY=true
            shift
            ;;
        --download-model)
            DOWNLOAD_ONLY=true
            shift
            ;;
        --model)
            MODEL_TO_DOWNLOAD="$2"
            shift 2
            ;;
        --checkpoint)
            CHECKPOINT_TO_DOWNLOAD="$2"
            shift 2
            ;;
        --output-dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --use-conda)
            USE_CONDA=true
            shift
            ;;
        --env-name)
            ENV_NAME="$2"
            shift 2
            ;;
        --skip-verify)
            SKIP_VERIFY=true
            shift
            ;;
        --china-mirror)
            CHINA_MIRROR=true
            shift
            ;;
        *)
            print_error "Unknown option: $1"
            show_help
            exit 1
            ;;
    esac
done

# ============================================================================
# System Check
# ============================================================================

check_system() {
    print_header "Checking System Requirements"
    
    # Check Python
    print_step "Checking Python..."
    if check_command python3; then
        PYTHON_VERSION=$(python3 --version 2>&1 | cut -d' ' -f2)
        print_info "Python version: $PYTHON_VERSION"
        
        # Check Python version >= 3.10
        PYTHON_MAJOR=$(echo $PYTHON_VERSION | cut -d'.' -f1)
        PYTHON_MINOR=$(echo $PYTHON_VERSION | cut -d'.' -f2)
        if [ "$PYTHON_MAJOR" -lt 3 ] || ([ "$PYTHON_MAJOR" -eq 3 ] && [ "$PYTHON_MINOR" -lt 10 ]); then
            print_error "Python >= 3.10 required, found $PYTHON_VERSION"
            exit 1
        fi
    else
        print_error "Python3 not found"
        exit 1
    fi
    
    # Check CUDA
    print_step "Checking CUDA..."
    if check_command nvidia-smi; then
        CUDA_VERSION=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
        GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
        GPU_MEMORY=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader | head -1)
        print_info "GPU: $GPU_NAME ($GPU_MEMORY)"
        print_info "Driver: $CUDA_VERSION"
    else
        print_warn "nvidia-smi not found - CUDA may not be available"
    fi
    
    # Check Git
    print_step "Checking Git..."
    if check_command git; then
        GIT_VERSION=$(git --version | cut -d' ' -f3)
        print_info "Git version: $GIT_VERSION"
    fi
    
    # Check disk space
    print_step "Checking disk space..."
    DISK_FREE=$(df -h "$PROJECT_ROOT" | tail -1 | awk '{print $4}')
    print_info "Available disk space: $DISK_FREE"
    
    echo ""
}

# ============================================================================
# Environment Setup
# ============================================================================

setup_environment() {
    print_header "Setting Up Python Environment"
    
    if [ "$USE_CONDA" = true ]; then
        setup_conda_env
    else
        setup_venv
    fi
}

setup_venv() {
    print_step "Creating virtual environment..."
    
    VENV_DIR="$PROJECT_ROOT/venv"
    
    if [ -d "$VENV_DIR" ]; then
        print_info "Virtual environment already exists at $VENV_DIR"
        print_info "Activating existing environment..."
    else
        python3 -m venv "$VENV_DIR"
        print_info "Created virtual environment at $VENV_DIR"
    fi
    
    # Activate
    source "$VENV_DIR/bin/activate"
    print_info "Activated virtual environment"
    
    # Upgrade pip
    print_step "Upgrading pip..."
    pip install --upgrade pip
    
    echo ""
}

setup_conda_env() {
    print_step "Setting up Conda environment..."
    
    if ! check_command conda; then
        print_error "Conda not found. Please install Miniconda or Anaconda."
        exit 1
    fi
    
    # Check if env exists
    if conda env list | grep -q "^$ENV_NAME "; then
        print_info "Conda environment '$ENV_NAME' already exists"
        print_info "Activating existing environment..."
    else
        print_info "Creating Conda environment '$ENV_NAME'..."
        conda create -n "$ENV_NAME" python=3.10 -y
    fi
    
    # Activate
    eval "$(conda shell.bash hook)"
    conda activate "$ENV_NAME"
    print_info "Activated Conda environment: $ENV_NAME"
    
    echo ""
}

# ============================================================================
# Install Dependencies
# ============================================================================

install_dependencies() {
    print_header "Installing Dependencies"
    
    # Set pip mirror if China
    PIP_OPTS=""
    if [ "$CHINA_MIRROR" = true ]; then
        PIP_OPTS="-i https://pypi.tuna.tsinghua.edu.cn/simple"
        print_info "Using China mirror: pypi.tuna.tsinghua.edu.cn"
    fi
    
    # Install PyTorch first
    print_step "Installing PyTorch..."
    pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124 $PIP_OPTS
    
    # Install requirements
    print_step "Installing requirements..."
    pip install -r requirements.txt $PIP_OPTS
    
    # Install PEFT for LoRA
    print_step "Installing PEFT (LoRA support)..."
    pip install peft>=0.7.0 $PIP_OPTS
    
    # Install Hydra
    print_step "Installing Hydra..."
    pip install hydra-core>=1.3.0 $PIP_OPTS
    
    # Install Flash Attention (optional but recommended)
    print_step "Installing Flash Attention..."
    pip install flash-attn --no-build-isolation $PIP_OPTS 2>/dev/null || \
        print_warn "Flash Attention installation failed (optional)"
    
    # Install project in editable mode
    print_step "Installing starVLA in editable mode..."
    pip install -e . $PIP_OPTS
    
    echo ""
}

# ============================================================================
# Download Models
# ============================================================================

download_models() {
    print_header "Downloading Models"
    
    # Check huggingface-cli
    if ! check_command huggingface-cli; then
        print_step "Installing huggingface_hub..."
        pip install huggingface_hub
    fi
    
    case "$MODEL_TO_DOWNLOAD" in
        qwen-3b)
            download_hf_model "$QWEN_VL_MODEL"
            ;;
        qwen-7b)
            download_hf_model "$QWEN_VL_7B_MODEL"
            ;;
        all)
            download_hf_model "$QWEN_VL_MODEL"
            download_hf_model "$QWEN_VL_7B_MODEL"
            ;;
        *)
            print_error "Unknown model: $MODEL_TO_DOWNLOAD"
            exit 1
            ;;
    esac
    
    echo ""
}

download_hf_model() {
    local model_name=$1
    print_step "Downloading $model_name..."
    
    # Check if already cached
    local model_dir="$MODEL_CACHE_DIR/models--${model_name//\//__}"
    if [ -d "$model_dir" ]; then
        print_info "Model already cached at $model_dir"
        return
    fi
    
    # Download using huggingface-cli
    huggingface-cli download "$model_name" --local-dir-use-symlinks False
    
    print_info "Downloaded $model_name"
}

# ============================================================================
# Download Checkpoints
# ============================================================================

download_checkpoints() {
    if [ -z "$CHECKPOINT_TO_DOWNLOAD" ]; then
        return
    fi
    
    print_header "Downloading Checkpoints"
    
    mkdir -p "$OUTPUT_DIR"
    
    if [ "$CHECKPOINT_TO_DOWNLOAD" = "all" ]; then
        for ckpt_name in "${!CHECKPOINTS[@]}"; do
            download_checkpoint "$ckpt_name"
        done
    else
        download_checkpoint "$CHECKPOINT_TO_DOWNLOAD"
    fi
    
    echo ""
}

download_checkpoint() {
    local ckpt_name=$1
    local ckpt_file="${CHECKPOINTS[$ckpt_name]}"
    
    if [ -z "$ckpt_file" ]; then
        print_error "Unknown checkpoint: $ckpt_name"
        print_info "Available checkpoints: ${!CHECKPOINTS[*]}"
        return 1
    fi
    
    local ckpt_url="$CHECKPOINT_BASE_URL/$ckpt_file"
    local ckpt_path="$OUTPUT_DIR/$ckpt_file"
    local ckpt_dir="$OUTPUT_DIR/$ckpt_name"
    
    if [ -d "$ckpt_dir" ]; then
        print_info "Checkpoint already exists: $ckpt_dir"
        return
    fi
    
    print_step "Downloading $ckpt_name..."
    
    # Download
    if check_command wget; then
        wget -O "$ckpt_path" "$ckpt_url" || {
            print_warn "Download failed (checkpoint may not be available yet)"
            return
        }
    elif check_command curl; then
        curl -L -o "$ckpt_path" "$ckpt_url" || {
            print_warn "Download failed (checkpoint may not be available yet)"
            return
        }
    else
        print_error "Neither wget nor curl found"
        return 1
    fi
    
    # Extract
    print_step "Extracting $ckpt_name..."
    tar -xzf "$ckpt_path" -C "$OUTPUT_DIR"
    rm "$ckpt_path"
    
    print_info "Checkpoint extracted to: $ckpt_dir"
}

# ============================================================================
# Create Environment File
# ============================================================================

create_env_file() {
    print_header "Creating Environment Configuration"
    
    ENV_FILE="$PROJECT_ROOT/.env"
    
    cat > "$ENV_FILE" << EOF
# UAV-VLA Environment Configuration
# Generated by setup_env.sh on $(date)

# Project
PROJECT_ROOT=$PROJECT_ROOT

# Model paths
HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
QWEN_VL_MODEL=$QWEN_VL_MODEL

# Training
WANDB_PROJECT=uav-trajectory-prediction
WANDB_ENTITY=uav-vla-lab

# CUDA
CUDA_VISIBLE_DEVICES=0

# Tokenizers
TOKENIZERS_PARALLELISM=false

# Hydra
HYDRA_FULL_ERROR=1
EOF

    print_info "Created environment file: $ENV_FILE"
    print_info "Source it with: source .env"
    
    echo ""
}

# ============================================================================
# Verify Installation
# ============================================================================

verify_installation() {
    if [ "$SKIP_VERIFY" = true ]; then
        return
    fi
    
    print_header "Verifying Installation"
    
    print_step "Testing Python imports..."
    
    python3 << 'PYEOF'
import sys

def test_import(module, name=None):
    name = name or module
    try:
        __import__(module)
        print(f"  ✓ {name}")
        return True
    except ImportError as e:
        print(f"  ✗ {name}: {e}")
        return False

print("Testing core dependencies...")
success = True
success &= test_import("torch", "PyTorch")
success &= test_import("transformers", "Transformers")
success &= test_import("accelerate", "Accelerate")
success &= test_import("peft", "PEFT (LoRA)")
success &= test_import("hydra", "Hydra")
success &= test_import("omegaconf", "OmegaConf")
success &= test_import("wandb", "WandB")

print("\nTesting starVLA...")
success &= test_import("starVLA", "starVLA")
success &= test_import("starVLA.model.framework", "Model Framework")
success &= test_import("starVLA.losses", "Loss Manager")
success &= test_import("starVLA.metrics", "Metrics")
success &= test_import("starVLA.training.lora_utils", "LoRA Utils")

print("\nTesting CUDA...")
import torch
if torch.cuda.is_available():
    print(f"  ✓ CUDA available: {torch.cuda.get_device_name(0)}")
else:
    print("  ⚠ CUDA not available")

if not success:
    sys.exit(1)
PYEOF

    if [ $? -eq 0 ]; then
        print_info "All tests passed!"
    else
        print_error "Some tests failed"
        exit 1
    fi
    
    echo ""
}

# ============================================================================
# Print Summary
# ============================================================================

print_summary() {
    print_header "Setup Complete!"
    
    cat << EOF

${GREEN}Environment is ready!${NC}

${CYAN}Quick Start:${NC}
  # Activate environment
  source venv/bin/activate  # or: conda activate $ENV_NAME

  # Run default training (GR00T + PVA + LoRA)
  ./scripts/run_uav_vla.sh gr00t_pva

  # Debug run
  ./scripts/run_uav_vla.sh debug

  # Show all options
  ./scripts/run_uav_vla.sh --help

${CYAN}Useful Commands:${NC}
  # Check GPU
  nvidia-smi

  # Monitor training
  tensorboard --logdir outputs/

  # WandB login
  wandb login

EOF
}

# ============================================================================
# Main
# ============================================================================

main() {
    print_header "UAV-VLA Environment Setup"
    echo ""
    
    # System check
    check_system
    
    # Dependencies only mode
    if [ "$DEPS_ONLY" = true ]; then
        setup_environment
        install_dependencies
        verify_installation
        print_summary
        exit 0
    fi
    
    # Download only mode
    if [ "$DOWNLOAD_ONLY" = true ]; then
        download_models
        download_checkpoints
        exit 0
    fi
    
    # Full setup
    setup_environment
    install_dependencies
    download_models
    download_checkpoints
    create_env_file
    verify_installation
    print_summary
}

main "$@"

#!/bin/bash
# ============================================================================
# UAV-VLA Fine-tuning from Pretrained Checkpoints
# Copyright 2026 UAV-VLA Embodied AI Laboratory
# ============================================================================
#
# Supported pretrained models:
#   - StarVLA/Qwen3VL-GR00T-Bridge-RT-1 (GR00T with Flow-Matching)
#   - StarVLA/Qwen3VL-OFT-Bridge-RT-1 (OFT with MLP)
#
# Usage:
#   ./scripts/finetune_from_pretrained.sh [model] [data] [extra_args...]
#   ./scripts/finetune_from_pretrained.sh qwen3_gr00t uav_pva
#   ./scripts/finetune_from_pretrained.sh --help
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

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

# ============================================================================
# Help
# ============================================================================
show_help() {
    cat << 'EOF'

UAV-VLA Fine-tuning from Pretrained Checkpoints

PRETRAINED MODELS:
    ┌─────────────────────────────────────────────────────────────────────┐
    │ Model          │ HuggingFace ID                           │ Type    │
    ├─────────────────────────────────────────────────────────────────────┤
    │ qwen3_gr00t    │ StarVLA/Qwen3VL-GR00T-Bridge-RT-1        │ GR00T   │
    │ qwen3_oft      │ StarVLA/Qwen3VL-OFT-Bridge-RT-1          │ OFT     │
    └─────────────────────────────────────────────────────────────────────┘

    Both models are based on Qwen3-VL-4B-Instruct (NOT Qwen2.5-VL)

USAGE:
    ./scripts/finetune_from_pretrained.sh [model] [data] [extra_args...]

EXAMPLES:
    # Fine-tune GR00T on UAV PVA data with LoRA
    ./scripts/finetune_from_pretrained.sh qwen3_gr00t uav_pva

    # Fine-tune OFT on UAV PV data
    ./scripts/finetune_from_pretrained.sh qwen3_oft uav_pv

    # With custom settings
    ./scripts/finetune_from_pretrained.sh qwen3_gr00t uav_pva \
        trainer.max_train_steps=20000 \
        trainer.learning_rate.base=5e-05

    # Debug run
    ./scripts/finetune_from_pretrained.sh debug

PREDEFINED EXPERIMENTS:
    qwen3_gr00t_pva     GR00T + PVA + LoRA (recommended)
    qwen3_gr00t_pv      GR00T + PV + LoRA
    qwen3_oft_pva       OFT + PVA + LoRA
    qwen3_oft_pv        OFT + PV + LoRA
    debug               Quick debug (100 steps)

EOF
}

# ============================================================================
# Pretrained Model Info
# ============================================================================
print_model_info() {
    local model=$1
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${BLUE}  Pretrained Model Information${NC}"
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    
    case "$model" in
        qwen3_gr00t)
            echo -e "  ${CYAN}Model:${NC}      Qwen3VL-GR00T-Bridge-RT-1"
            echo -e "  ${CYAN}HF ID:${NC}      StarVLA/Qwen3VL-GR00T-Bridge-RT-1"
            echo -e "  ${CYAN}Base VLM:${NC}   Qwen/Qwen3-VL-4B-Instruct"
            echo -e "  ${CYAN}Action:${NC}     Flow-Matching (GR00T style)"
            echo -e "  ${CYAN}Pretrain:${NC}   Bridge + RT-1 datasets"
            ;;
        qwen3_oft)
            echo -e "  ${CYAN}Model:${NC}      Qwen3VL-OFT-Bridge-RT-1"
            echo -e "  ${CYAN}HF ID:${NC}      StarVLA/Qwen3VL-OFT-Bridge-RT-1"
            echo -e "  ${CYAN}Base VLM:${NC}   Qwen/Qwen3-VL-4B-Instruct"
            echo -e "  ${CYAN}Action:${NC}     MLP (OpenVLA/OFT style)"
            echo -e "  ${CYAN}Pretrain:${NC}   Bridge + RT-1 datasets"
            ;;
    esac
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
}

# ============================================================================
# Download Model if needed
# ============================================================================
download_pretrained() {
    local model=$1
    local hf_id=""
    
    case "$model" in
        qwen3_gr00t) hf_id="StarVLA/Qwen3VL-GR00T-Bridge-RT-1" ;;
        qwen3_oft)   hf_id="StarVLA/Qwen3VL-OFT-Bridge-RT-1" ;;
        *)           return 0 ;;
    esac
    
    echo -e "${GREEN}[STEP] Checking pretrained model: $hf_id${NC}"
    
    # Check if model exists in cache
    local cache_dir="${HF_HOME:-$HOME/.cache/huggingface}/hub"
    local model_dir="$cache_dir/models--${hf_id//\//__}"
    
    if [ -d "$model_dir" ]; then
        echo -e "${CYAN}[INFO] Model already cached${NC}"
    else
        echo -e "${YELLOW}[INFO] Downloading pretrained model...${NC}"
        python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('$hf_id', local_dir_use_symlinks=False)
print('Download complete!')
"
    fi
}

# ============================================================================
# Fine-tune Function
# ============================================================================
run_finetune() {
    local model=$1
    local data=$2
    shift 2
    
    print_model_info "$model"
    download_pretrained "$model"
    
    echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${GREEN}  Starting Fine-tuning${NC}"
    echo -e "${GREEN}  Model: ${CYAN}$model${NC}"
    echo -e "${GREEN}  Data:  ${CYAN}$data${NC}"
    echo -e "${GREEN}  LoRA:  ${CYAN}enabled${NC}"
    echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    
    python -m starVLA.training.train_uav_vla_hydra \
        model=$model \
        data=$data \
        lora=default \
        loss=balanced \
        "$@"
}

# ============================================================================
# Predefined Experiments
# ============================================================================
run_qwen3_gr00t_pva() { run_finetune qwen3_gr00t uav_pva "$@"; }
run_qwen3_gr00t_pv()  { run_finetune qwen3_gr00t uav_pv "$@"; }
run_qwen3_oft_pva()   { run_finetune qwen3_oft uav_pva "$@"; }
run_qwen3_oft_pv()    { run_finetune qwen3_oft uav_pv "$@"; }

run_debug() {
    echo -e "${YELLOW}[DEBUG] Quick debug run with pretrained model${NC}"
    python -m starVLA.training.train_uav_vla_hydra \
        model=qwen3_gr00t \
        data=uav_pva \
        lora=default \
        loss=minimal \
        trainer.max_train_steps=100 \
        trainer.eval_interval=20 \
        trainer.save_interval=50 \
        is_debug=true \
        "$@"
}

# ============================================================================
# Main
# ============================================================================
case "${1:-}" in
    --help|-h|help)
        show_help
        exit 0
        ;;
    qwen3_gr00t_pva)
        shift; run_qwen3_gr00t_pva "$@"
        ;;
    qwen3_gr00t_pv)
        shift; run_qwen3_gr00t_pv "$@"
        ;;
    qwen3_oft_pva)
        shift; run_qwen3_oft_pva "$@"
        ;;
    qwen3_oft_pv)
        shift; run_qwen3_oft_pv "$@"
        ;;
    debug)
        shift; run_debug "$@"
        ;;
    qwen3_gr00t|qwen3_oft)
        model=$1
        data=${2:-uav_pva}
        shift 2 2>/dev/null || shift 1
        run_finetune "$model" "$data" "$@"
        ;;
    "")
        echo -e "${YELLOW}No model specified. Running default: qwen3_gr00t + uav_pva${NC}"
        run_qwen3_gr00t_pva "$@"
        ;;
    *)
        echo -e "${RED}Unknown option: $1${NC}"
        show_help
        exit 1
        ;;
esac

echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${GREEN}  Fine-tuning complete!${NC}"
echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"

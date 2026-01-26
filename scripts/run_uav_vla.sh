#!/bin/bash
# ============================================================================
# UAV-VLA Training Script
# Copyright 2026 UAV-VLA Embodied AI Laboratory
# ============================================================================
#
# Run ID Format: {model}_{data_mode}_{lora|sft}_{loss}_{timestamp}
# Example: QwenGR00T_PVA_lora_balanced_20260126_143022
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

echo -e "${BLUE}============================================================================${NC}"
echo -e "${BLUE}                    UAV-VLA Training Launcher v2.0                         ${NC}"
echo -e "${BLUE}============================================================================${NC}"

# ============================================================================
# Help
# ============================================================================
show_help() {
    cat << 'EOF'

UAV-VLA Training Script

USAGE:
    ./scripts/run_uav_vla.sh [experiment] [extra_args...]
    ./scripts/run_uav_vla.sh --help

EXPERIMENT NAMING:
    Run IDs auto-generated as: {model}_{data}_{lora|sft}_{loss}_{timestamp}
    Example: QwenGR00T_PVA_lora_balanced_20260126_143022

PREDEFINED EXPERIMENTS:
    ─────────────────────────────────────────────────────────────────────────
    Single Experiments (LoRA enabled by default):
    ─────────────────────────────────────────────────────────────────────────
    gr00t_pva           GR00T + PVA + LoRA + balanced (recommended)
    gr00t_pv            GR00T + PV + LoRA + balanced
    gr00t_p             GR00T + P + LoRA + balanced
    oft_pva             OFT + PVA + LoRA + balanced
    oft_pv              OFT + PV + LoRA + balanced
    oft_p               OFT + P + LoRA + balanced

    ─────────────────────────────────────────────────────────────────────────
    Loss Variants (GR00T + PVA + LoRA):
    ─────────────────────────────────────────────────────────────────────────
    gr00t_pva_minimal       GR00T + PVA + LoRA + minimal loss
    gr00t_pva_physics       GR00T + PVA + LoRA + physics_heavy loss

    ─────────────────────────────────────────────────────────────────────────
    SFT (Full Fine-tuning) Variants:
    ─────────────────────────────────────────────────────────────────────────
    gr00t_pva_sft       GR00T + PVA + SFT (no LoRA)
    oft_pva_sft         OFT + PVA + SFT (no LoRA)

    ─────────────────────────────────────────────────────────────────────────
    Sweeps (Multirun):
    ─────────────────────────────────────────────────────────────────────────
    sweep_all           All combinations (2 models × 3 data × 3 loss = 18)
    sweep_models        Model comparison (gr00t vs oft)
    sweep_data          Data mode comparison (P vs PV vs PVA)
    sweep_loss          Loss comparison (minimal vs balanced vs physics)

    ─────────────────────────────────────────────────────────────────────────
    Utility:
    ─────────────────────────────────────────────────────────────────────────
    debug               Quick debug run (100 steps)
    resume PATH         Resume from checkpoint

CONFIGURATION OPTIONS:
    model=gr00t|oft
    data=uav_p|uav_pv|uav_pva
    lora=default|disabled|qlora
    loss=minimal|balanced|physics_heavy

EXAMPLES:
    ./scripts/run_uav_vla.sh gr00t_pva
    ./scripts/run_uav_vla.sh sweep_all
    ./scripts/run_uav_vla.sh debug
    ./scripts/run_uav_vla.sh gr00t_pva trainer.max_train_steps=10000

EOF
}

# ============================================================================
# Training Function
# ============================================================================
run_training() {
    local model=$1
    local data=$2
    local lora=$3
    local loss=$4
    shift 4
    
    echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${GREEN}  Model: ${CYAN}$model${NC}"
    echo -e "${GREEN}  Data:  ${CYAN}$data${NC}"
    echo -e "${GREEN}  LoRA:  ${CYAN}$lora${NC}"
    echo -e "${GREEN}  Loss:  ${CYAN}$loss${NC}"
    echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    
    python -m starVLA.training.train_uav_vla_hydra \
        model=$model \
        data=$data \
        lora=$lora \
        loss=$loss \
        "$@"
}

# ============================================================================
# Single Experiments - LoRA (Default)
# ============================================================================

# GR00T variants
run_gr00t_pva()         { run_training gr00t uav_pva default balanced "$@"; }
run_gr00t_pv()          { run_training gr00t uav_pv  default balanced "$@"; }
run_gr00t_p()           { run_training gr00t uav_p   default balanced "$@"; }

# OFT variants
run_oft_pva()           { run_training oft uav_pva default balanced "$@"; }
run_oft_pv()            { run_training oft uav_pv  default balanced "$@"; }
run_oft_p()             { run_training oft uav_p   default balanced "$@"; }

# Loss variants (GR00T + PVA + LoRA)
run_gr00t_pva_minimal() { run_training gr00t uav_pva default minimal "$@"; }
run_gr00t_pva_physics() { run_training gr00t uav_pva default physics_heavy "$@"; }

# SFT variants (no LoRA)
run_gr00t_pva_sft()     { run_training gr00t uav_pva disabled balanced "$@"; }
run_oft_pva_sft()       { run_training oft   uav_pva disabled balanced "$@"; }

# ============================================================================
# Sweeps
# ============================================================================

run_sweep_all() {
    echo -e "${CYAN}[SWEEP] All Combinations (18 runs)${NC}"
    python -m starVLA.training.train_uav_vla_hydra --multirun \
        model=gr00t,oft \
        data=uav_p,uav_pv,uav_pva \
        lora=default \
        loss=minimal,balanced,physics_heavy \
        "$@"
}

run_sweep_models() {
    echo -e "${CYAN}[SWEEP] Model Comparison${NC}"
    python -m starVLA.training.train_uav_vla_hydra --multirun \
        model=gr00t,oft \
        data=uav_pva \
        lora=default \
        loss=balanced \
        "$@"
}

run_sweep_data() {
    echo -e "${CYAN}[SWEEP] Data Mode Comparison${NC}"
    python -m starVLA.training.train_uav_vla_hydra --multirun \
        model=gr00t \
        data=uav_p,uav_pv,uav_pva \
        lora=default \
        loss=balanced \
        "$@"
}

run_sweep_loss() {
    echo -e "${CYAN}[SWEEP] Loss Comparison${NC}"
    python -m starVLA.training.train_uav_vla_hydra --multirun \
        model=gr00t \
        data=uav_pva \
        lora=default \
        loss=minimal,balanced,physics_heavy \
        "$@"
}

# ============================================================================
# Utility
# ============================================================================

run_debug() {
    echo -e "${YELLOW}[DEBUG] Quick Debug Run (100 steps)${NC}"
    python -m starVLA.training.train_uav_vla_hydra \
        model=gr00t \
        data=uav_pva \
        lora=default \
        loss=minimal \
        trainer.max_train_steps=100 \
        trainer.eval_interval=20 \
        trainer.save_interval=50 \
        is_debug=true \
        "$@"
}

run_resume() {
    local checkpoint_path=$1
    shift
    if [ -z "$checkpoint_path" ]; then
        echo -e "${RED}Error: Please provide checkpoint path${NC}"
        echo "Usage: ./scripts/run_uav_vla.sh resume /path/to/checkpoint"
        exit 1
    fi
    echo -e "${YELLOW}[RESUME] Resuming from: $checkpoint_path${NC}"
    python -m starVLA.training.train_uav_vla_hydra \
        trainer.is_resume=true \
        trainer.resume_from_checkpoint="$checkpoint_path" \
        "$@"
}

# ============================================================================
# Main
# ============================================================================

EXPERIMENT="${1:-}"
shift 2>/dev/null || true

case "$EXPERIMENT" in
    --help|-h|help)
        show_help
        exit 0
        ;;
    # LoRA experiments (default)
    gr00t_pva|gr00t-pva)          run_gr00t_pva "$@" ;;
    gr00t_pv|gr00t-pv)            run_gr00t_pv "$@" ;;
    gr00t_p|gr00t-p)              run_gr00t_p "$@" ;;
    oft_pva|oft-pva)              run_oft_pva "$@" ;;
    oft_pv|oft-pv)                run_oft_pv "$@" ;;
    oft_p|oft-p)                  run_oft_p "$@" ;;
    
    # Loss variants
    gr00t_pva_minimal)            run_gr00t_pva_minimal "$@" ;;
    gr00t_pva_physics)            run_gr00t_pva_physics "$@" ;;
    
    # SFT variants
    gr00t_pva_sft)                run_gr00t_pva_sft "$@" ;;
    oft_pva_sft)                  run_oft_pva_sft "$@" ;;
    
    # Sweeps
    sweep_all|sweep-all)          run_sweep_all "$@" ;;
    sweep_models|sweep-models)    run_sweep_models "$@" ;;
    sweep_data|sweep-data)        run_sweep_data "$@" ;;
    sweep_loss|sweep-loss)        run_sweep_loss "$@" ;;
    
    # Utility
    debug)                        run_debug "$@" ;;
    resume)                       run_resume "$@" ;;
    
    "")
        echo -e "${YELLOW}No experiment specified. Running default: gr00t_pva (LoRA)${NC}"
        run_gr00t_pva "$@"
        ;;
    *)
        echo -e "${RED}Unknown experiment: $EXPERIMENT${NC}"
        echo "Run './scripts/run_uav_vla.sh --help' for available options"
        exit 1
        ;;
esac

echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${GREEN}  Training complete!${NC}"
echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"

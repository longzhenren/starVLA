#!/bin/bash
# Simple parallel training script for 4 experiments
# No multistage complexity - just run all 4 experiments in parallel

PYTHON_PATH="/root/miniconda3/envs/uav-vla-clean/bin/python"
LOG_DIR="/root/exp/simple_training_logs"
mkdir -p "$LOG_DIR"

echo "=========================================="
echo "Starting 4 experiments in parallel"
echo "=========================================="
echo "Log directory: $LOG_DIR"
echo ""

# Experiment configurations
declare -A EXPERIMENTS
EXPERIMENTS[exp005]="0"
EXPERIMENTS[exp006]="1"
EXPERIMENTS[exp007]="2"
EXPERIMENTS[exp008]="3"

# Start all experiments in parallel
for exp_name in "${!EXPERIMENTS[@]}"; do
    gpu_id="${EXPERIMENTS[$exp_name]}"
    config_file="/root/starVLA/starVLA/config/training/experiment_matrix_2026/${exp_name}.yaml"
    log_file="${LOG_DIR}/${exp_name}_$(date +%Y%m%d_%H%M%S).log"

    echo "Starting $exp_name on GPU $gpu_id"
    echo "  Config: $config_file"
    echo "  Log: $log_file"

    CUDA_VISIBLE_DEVICES=$gpu_id $PYTHON_PATH -m starVLA.training.train_uav_vla \
        --config_yaml "$config_file" \
        > "$log_file" 2>&1 &

    sleep 2  # Stagger starts slightly
done

echo ""
echo "All experiments started!"
echo "Monitor logs in: $LOG_DIR"
echo ""
echo "To check GPU usage: nvidia-smi"
echo "To check training processes: ps aux | grep train_uav_vla"
echo "To tail a log: tail -f $LOG_DIR/exp005_*.log"

#!/bin/bash
# 手动启动4个实验的简单脚本

PYTHON=/root/miniconda3/envs/uav-vla-clean/bin/python
LOG_DIR=/root/exp/manual_training_logs_$(date +%Y%m%d)
mkdir -p "$LOG_DIR"

echo "Starting 4 experiments in parallel..."
echo "Logs will be saved to: $LOG_DIR"
echo ""

# GPU 0: exp009
echo "Starting exp009 on GPU 0..."
CUDA_VISIBLE_DEVICES=0 $PYTHON -m starVLA.training.train_uav_vla \
    --config_yaml starVLA/config/training/experiment_matrix_2026/exp009.yaml \
    > "$LOG_DIR/exp009_$(date +%Y%m%d_%H%M%S).log" 2>&1 &
PID1=$!
echo "  PID: $PID1"

# GPU 1: exp010
echo "Starting exp010 on GPU 1..."
CUDA_VISIBLE_DEVICES=1 $PYTHON -m starVLA.training.train_uav_vla \
    --config_yaml starVLA/config/training/experiment_matrix_2026/exp010.yaml \
    > "$LOG_DIR/exp010_$(date +%Y%m%d_%H%M%S).log" 2>&1 &
PID2=$!
echo "  PID: $PID2"

# GPU 2: exp011
echo "Starting exp011 on GPU 2..."
CUDA_VISIBLE_DEVICES=2 $PYTHON -m starVLA.training.train_uav_vla \
    --config_yaml starVLA/config/training/experiment_matrix_2026/exp011.yaml \
    > "$LOG_DIR/exp011_$(date +%Y%m%d_%H%M%S).log" 2>&1 &
PID3=$!
echo "  PID: $PID3"

# GPU 3: exp012
echo "Starting exp012 on GPU 3..."
CUDA_VISIBLE_DEVICES=3 $PYTHON -m starVLA.training.train_uav_vla \
    --config_yaml starVLA/config/training/experiment_matrix_2026/exp012.yaml \
    > "$LOG_DIR/exp012_$(date +%Y%m%d_%H%M%S).log" 2>&1 &
PID4=$!
echo "  PID: $PID4"

# GPU 4: exp013
echo "Starting exp013 on GPU 4..."
CUDA_VISIBLE_DEVICES=4 $PYTHON -m starVLA.training.train_uav_vla \
    --config_yaml starVLA/config/training/experiment_matrix_2026/exp013.yaml \
    > "$LOG_DIR/exp013_$(date +%Y%m%d_%H%M%S).log" 2>&1 &
PID5=$!
echo "  PID: $PID5"

# GPU 5: exp014
echo "Starting exp014 on GPU 5..."
CUDA_VISIBLE_DEVICES=5 $PYTHON -m starVLA.training.train_uav_vla \
    --config_yaml starVLA/config/training/experiment_matrix_2026/exp014.yaml \
    > "$LOG_DIR/exp014_$(date +%Y%m%d_%H%M%S).log" 2>&1 &
PID6=$!
echo "  PID: $PID6"

# GPU 6: exp015
echo "Starting exp015 on GPU 6..."
CUDA_VISIBLE_DEVICES=6 $PYTHON -m starVLA.training.train_uav_vla \
    --config_yaml starVLA/config/training/experiment_matrix_2026/exp015.yaml \
    > "$LOG_DIR/exp015_$(date +%Y%m%d_%H%M%S).log" 2>&1 &
PID7=$!
echo "  PID: $PID7"

# GPU 7: exp016
echo "Starting exp016 on GPU 7..."
CUDA_VISIBLE_DEVICES=7 $PYTHON -m starVLA.training.train_uav_vla \
    --config_yaml starVLA/config/training/experiment_matrix_2026/exp016.yaml \
    > "$LOG_DIR/exp016_$(date +%Y%m%d_%H%M%S).log" 2>&1 &
PID8=$!
echo "  PID: $PID8"

echo ""
echo "All 8 experiments started!"
echo "PIDs: $PID1, $PID2, $PID3, $PID4, $PID5, $PID6, $PID7, $PID8"
echo ""
echo "Monitor with:"
echo "  tail -f $LOG_DIR/exp009_*.log"
echo "  tail -f $LOG_DIR/exp010_*.log"
echo "  tail -f $LOG_DIR/exp011_*.log"
echo "  tail -f $LOG_DIR/exp012_*.log"
echo "  tail -f $LOG_DIR/exp013_*.log"
echo "  tail -f $LOG_DIR/exp014_*.log"
echo "  tail -f $LOG_DIR/exp015_*.log"
echo "  tail -f $LOG_DIR/exp016_*.log"
echo ""
echo "Check GPU: watch -n 5 nvidia-smi"

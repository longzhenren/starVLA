#!/bin/bash
# 直接使用streaming=true从CephFS读取
# 配合DataLoader优化参数

PYTHON=/root/miniconda3/envs/uav-vla-clean/bin/python
LOG_DIR=/root/exp/streaming_direct_logs
mkdir -p "$LOG_DIR"

echo "Starting 4 experiments with streaming=true (direct from CephFS)..."
echo "DataLoader optimization: workers=8, persistent_workers=True, prefetch_factor=8"
echo ""

# 启动4个实验
for i in 5 6 7 8; do
    exp="exp00$i"
    gpu=$((i-5))
    
    echo "Starting $exp on GPU $gpu..."
    CUDA_VISIBLE_DEVICES=$gpu $PYTHON -m starVLA.training.train_uav_vla \
        --config_yaml starVLA/config/training/experiment_matrix_2026/$exp.yaml \
        > "$LOG_DIR/${exp}_$(date +%Y%m%d_%H%M%S).log" 2>&1 &
    
    echo "  PID: $!"
    sleep 2
done

echo ""
echo "All 4 experiments started!"
echo "Monitor: tail -f $LOG_DIR/exp005_*.log"

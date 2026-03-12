#!/bin/bash
# Sequential E2E testing script for all remaining models

PYTHON=/home/user/miniconda3/envs/uav-vla/bin/python
SCRIPT=scripts/test_end_to_end_trajectory.py
OUTPUT_DIR=outputs/e2e_tests
NUM_SAMPLES=10

echo "=========================================="
echo "Starting Sequential E2E Tests"
echo "=========================================="
echo ""

# Test 1: phase3_compare_6k
echo "[1/3] Testing phase3_compare_6k..."
$PYTHON $SCRIPT \
    --checkpoint outputs/phase3_compare_6k/phase3_compare_6k/checkpoints/best_model \
    --num_samples $NUM_SAMPLES \
    --output_dir $OUTPUT_DIR
echo "✓ phase3_compare_6k completed"
echo ""

# Test 2: phase5_pva_gr00t_10k
echo "[2/3] Testing phase5_pva_gr00t_10k..."
$PYTHON $SCRIPT \
    --checkpoint outputs/phase5_pva_gr00t_10k/phase5_pva_gr00t_10k/checkpoints/best_model \
    --num_samples $NUM_SAMPLES \
    --output_dir $OUTPUT_DIR
echo "✓ phase5_pva_gr00t_10k completed"
echo ""

# Test 3: uav_vla_baseline_v3
echo "[3/3] Testing uav_vla_baseline_v3..."
$PYTHON $SCRIPT \
    --checkpoint outputs/uav_vla_baseline_v3/checkpoints/best_model \
    --num_samples $NUM_SAMPLES \
    --output_dir $OUTPUT_DIR
echo "✓ uav_vla_baseline_v3 completed"
echo ""

echo "=========================================="
echo "All E2E Tests Completed!"
echo "=========================================="
echo ""
echo "Results saved to: $OUTPUT_DIR"

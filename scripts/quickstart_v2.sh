#!/bin/bash
# UAV-VLA V2 Quick Start Script
# This script helps you get started with the V2 architecture

set -e

echo "=========================================="
echo "UAV-VLA V2 Quick Start"
echo "=========================================="
echo ""

# Check if data directory is provided
if [ -z "$1" ]; then
    echo "Usage: $0 <data_directory> [output_directory]"
    echo ""
    echo "Example:"
    echo "  $0 /root/shared-nvme/zhangzhibo/uav-flow3 outputs/exp_v2_test"
    echo ""
    exit 1
fi

DATA_DIR="$1"
OUTPUT_DIR="${2:-outputs/exp_v2_quickstart}"

echo "Configuration:"
echo "  Data directory: $DATA_DIR"
echo "  Output directory: $OUTPUT_DIR"
echo ""

# Step 1: Compute global statistics
echo "=========================================="
echo "Step 1: Computing global statistics"
echo "=========================================="
echo ""

STATS_FILE="$OUTPUT_DIR/global_stats.json"
mkdir -p "$OUTPUT_DIR"

if [ -f "$STATS_FILE" ]; then
    echo "Global statistics already exist at: $STATS_FILE"
    echo "Skipping computation. Delete the file to recompute."
else
    python scripts/compute_global_stats.py \
        --data_dir "$DATA_DIR" \
        --output_file "$STATS_FILE" \
        --max_samples 10000
fi

echo ""
echo "✅ Global statistics ready: $STATS_FILE"
echo ""

# Step 2: Test V2 components
echo "=========================================="
echo "Step 2: Testing V2 components"
echo "=========================================="
echo ""

python scripts/test_v2_components.py \
    --data_dir "$DATA_DIR" \
    --num_samples 5 \
    --max_stats_samples 100

if [ $? -eq 0 ]; then
    echo ""
    echo "✅ All V2 components tested successfully!"
else
    echo ""
    echo "❌ Some tests failed. Please check the output above."
    exit 1
fi

echo ""
echo "=========================================="
echo "Quick Start Complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo ""
echo "1. Review the V2 documentation:"
echo "   - docs/UAV_VLA_V2_README.md"
echo "   - docs/HISTORY_ACTIONS_MIGRATION_GUIDE.md"
echo ""
echo "2. Update your training configuration:"
echo "   - Copy: starVLA/config/training/experiment_matrix_2026/exp_v2_example.yaml"
echo "   - Modify: data_root_dir, output_dir, etc."
echo ""
echo "3. Start training with V2:"
echo "   python -m starVLA.training.train_uav_vla_hydra \\"
echo "       --config-path /root/starVLA/starVLA/config/training/experiment_matrix_2026 \\"
echo "       --config-name exp_v2_example"
echo ""
echo "4. For inference with temporal integration:"
echo "   - See examples in docs/UAV_VLA_V2_README.md"
echo "   - Use StatefulPredictor class"
echo ""
echo "Global statistics saved at: $STATS_FILE"
echo "Use this file in your training configuration."
echo ""

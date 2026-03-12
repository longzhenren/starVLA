#!/bin/bash
# 闭环验证测试启动脚本
# 使用Isaac Sim Python解释器运行测试

set -e

# Isaac Sim Python解释器路径
ISAAC_PYTHON="$HOME/isaacsim-5.1.0/python.sh"

# 检查Isaac Sim是否存在
if [ ! -f "$ISAAC_PYTHON" ]; then
    echo "Error: Isaac Sim Python not found at $ISAAC_PYTHON"
    exit 1
fi

# 默认参数
TEST_DATA="${1:-/home/user/uav-data/sim_collected_5env_stable_20260121_205323}"
OUTPUT_DIR="${2:-verification_results}"

echo "============================================================"
echo "Closed-Loop Verification Test"
echo "============================================================"
echo "Isaac Sim Python: $ISAAC_PYTHON"
echo "Test Data: $TEST_DATA"
echo "Output Directory: $OUTPUT_DIR"
echo "============================================================"
echo ""

# 运行测试
$ISAAC_PYTHON starVLA/evaluation/tests/test_closed_loop_verification.py \
    --test-data "$TEST_DATA" \
    --output "$OUTPUT_DIR"

echo ""
echo "============================================================"
echo "Test completed. Results saved to: $OUTPUT_DIR"
echo "============================================================"

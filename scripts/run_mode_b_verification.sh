#!/bin/bash
# Mode B验证测试启动脚本
# Mode B Verification Test Runner

set -e

# 默认配置
HTTP_BASE="${HTTP_BASE:-http://127.0.0.1:8081}"
OUTPUT_DIR="${OUTPUT_DIR:-mode_b_verification}"
ISAAC_PYTHON="${ISAAC_PYTHON:-$HOME/isaacsim-5.1.0/python.sh}"

# 检查Isaac Sim Python是否存在
if [ ! -f "$ISAAC_PYTHON" ]; then
    echo "错误: Isaac Sim Python未找到: $ISAAC_PYTHON"
    echo "请设置环境变量 ISAAC_PYTHON 或安装Isaac Sim"
    exit 1
fi

# 切换到项目根目录
cd "$(dirname "$0")/.."

echo "============================================================"
echo "Mode B验证测试套件 - Mode B Verification Test Suite"
echo "============================================================"
echo "HTTP Base: $HTTP_BASE"
echo "Output Directory: $OUTPUT_DIR"
echo "Isaac Python: $ISAAC_PYTHON"
echo "============================================================"
echo ""

# 检查HTTP网关是否运行
echo "检查HTTP网关状态..."
if curl -s "$HTTP_BASE/health" > /dev/null 2>&1; then
    echo "✓ HTTP网关正在运行"
else
    echo "✗ HTTP网关未运行"
    echo ""
    echo "请先启动HTTP网关："
    echo "  bash scripts/start_gateway.sh"
    exit 1
fi

echo ""
echo "开始运行验证测试..."
echo ""

# 运行验证测试
$ISAAC_PYTHON starVLA/evaluation/tests/test_mode_b_verification.py \
    --http-base "$HTTP_BASE" \
    --output "$OUTPUT_DIR"

echo ""
echo "============================================================"
echo "验证测试完成"
echo "============================================================"
echo "结果保存在: $OUTPUT_DIR/"
echo ""
echo "查看报告："
echo "  cat $OUTPUT_DIR/verification_report_*.json"
echo "  open $OUTPUT_DIR/timing_analysis.png"

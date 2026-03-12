#!/bin/bash
# Mode B评估环境快速测试脚本（不启动Isaac Sim）

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "========================================"
echo "Mode B评估环境依赖测试"
echo "========================================"
echo ""

# 运行依赖检查
bash "${SCRIPT_DIR}/sim_env/check_dependencies.sh"

if [ $? -eq 0 ]; then
    echo ""
    echo "========================================"
    echo "✓ 评估环境测试通过"
    echo "========================================"
    echo ""
    echo "环境已就绪，可以启动："
    echo "  bash ${SCRIPT_DIR}/sim_env/start_eval_sim.sh"
    exit 0
else
    echo ""
    echo "========================================"
    echo "✗ 评估环境测试失败"
    echo "========================================"
    exit 1
fi

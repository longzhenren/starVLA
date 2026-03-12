#!/bin/bash
# 启动HTTP网关脚本
# Start HTTP Gateway Script

set -e

# 默认配置
HOST="${GATEWAY_HOST:-0.0.0.0}"
PORT="${GATEWAY_PORT:-8081}"
ISAAC_PYTHON="${ISAAC_PYTHON:-$HOME/isaacsim-5.1.0/python.sh}"

# 检查Isaac Sim Python是否存在
if [ ! -f "$ISAAC_PYTHON" ]; then
    echo "错误: Isaac Sim Python未找到: $ISAAC_PYTHON"
    echo "请设置环境变量 ISAAC_PYTHON 或安装Isaac Sim"
    exit 1
fi

# 切换到项目根目录
cd "$(dirname "$0")/.."
PROJECT_ROOT="$(pwd)"

echo "============================================================"
echo "启动HTTP网关 - HTTP Gateway"
echo "============================================================"
echo "Host: $HOST"
echo "Port: $PORT"
echo "Isaac Python: $ISAAC_PYTHON"
echo "Project Root: $PROJECT_ROOT"
echo "============================================================"

# 启动网关（设置PYTHONPATH以支持相对导入）
PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH" $ISAAC_PYTHON -m starVLA.evaluation.gateway.http_gateway \
    --host "$HOST" \
    --port "$PORT"

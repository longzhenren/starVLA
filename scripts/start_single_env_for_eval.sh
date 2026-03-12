#!/bin/bash
# 启动单个仿真环境用于Mode B评估
# 参考: ~/PegasusSimulator-5.1/examples/start_6env_1uav.sh

set +e

SCRIPT_DIR="/home/user/PegasusSimulator-5.1/examples"
CONFIG_FILE="${SCRIPT_DIR}/multi_env_configs/env0_1uav.json"
LOG_DIR="/tmp/single_env_eval_$(date +%Y%m%d_%H%M%S)"
ISAACSIM_PYTHON="${HOME}/isaacsim-5.1.0/python.sh"

SIM_PORT=8081
CTRL_PORT=5009
UAV_ID=0

echo "=========================================="
echo "启动单个仿真环境用于Mode B评估"
echo "=========================================="
echo "HTTP端口: ${SIM_PORT}"
echo "控制器端口: ${CTRL_PORT}"
echo "UAV ID: ${UAV_ID}"
echo "日志目录: ${LOG_DIR}"
echo ""

# 创建日志目录
mkdir -p "${LOG_DIR}"

# [1/4] 清理残留进程
echo "[1/4] 清理残留进程..."
pkill -9 -f "mavlink_sim_vehicle" 2>/dev/null || true
pkill -9 -f "px4_sitl" 2>/dev/null || true
pkill -9 -f "simple_trajectory_collector" 2>/dev/null || true
sleep 2

# 清理PX4锁文件
rm -rf /tmp/px4_instance_* /tmp/px4-* /tmp/px4_lock-* /tmp/px4_*.pid 2>/dev/null || true
echo "✓ 清理完成"

# [2/4] 启动仿真环境
echo ""
echo "[2/4] 启动仿真环境..."

if [ ! -f "${CONFIG_FILE}" ]; then
    echo "错误: 配置文件不存在: ${CONFIG_FILE}"
    exit 1
fi

nohup ${ISAACSIM_PYTHON} "${SCRIPT_DIR}/mavlink_sim_vehicle.py" \
    --config "${CONFIG_FILE}" \
    --headless \
    --usd "${HOME}/export/Demo_Environment.usda" \
    --sim-port ${SIM_PORT} \
    --ctrl-base-port ${CTRL_PORT} \
    > "${LOG_DIR}/env0.log" 2>&1 &

ENV_PID=$!
echo "仿真进程PID: ${ENV_PID}"

# [3/4] 等待HTTP服务就绪 (照搬auto_collect_10k.sh逻辑)
echo ""
echo "[3/4] 等待HTTP服务就绪（最多5分钟）..."

for i in $(seq 1 300); do
    if curl -s --connect-timeout 1 "http://127.0.0.1:${SIM_PORT}/health" >/dev/null 2>&1; then
        echo "✓ HTTP服务就绪 (${i}秒)"
        break
    fi

    if [ $((i % 30)) -eq 0 ]; then
        echo "  [${i}s] 仍在等待HTTP服务..."
    fi

    sleep 1
done

# 验证HTTP服务
if ! curl -s --connect-timeout 2 "http://127.0.0.1:${SIM_PORT}/health" >/dev/null 2>&1; then
    echo "✗ HTTP服务启动失败"
    echo "查看日志: ${LOG_DIR}/env0.log"
    exit 1
fi

# [4/4] 等待PX4就绪 (照搬auto_collect_10k.sh逻辑)
echo ""
echo "[4/4] 等待PX4就绪（最多3分钟）..."
sleep 10  # 先等待10秒让PX4启动

for i in $(seq 1 180); do
    result=$(curl -s --connect-timeout 2 "http://127.0.0.1:${SIM_PORT}/uav/${UAV_ID}/px4/ready" 2>/dev/null || echo '{"ready":false}')

    if echo "$result" | grep -q '"ready": true\|"ready":true'; then
        echo "✓ PX4就绪 (${i}秒)"
        break
    fi

    if [ $((i % 20)) -eq 0 ]; then
        echo "  [${i}s] 仍在等待PX4..."
    fi

    sleep 1
done

# 最终状态检查
echo ""
echo "=========================================="
echo "环境状态检查"
echo "=========================================="

http_status=$(curl -s --connect-timeout 2 "http://127.0.0.1:${SIM_PORT}/health" >/dev/null 2>&1 && echo "✓" || echo "✗")
px4_result=$(curl -s --connect-timeout 2 "http://127.0.0.1:${SIM_PORT}/uav/${UAV_ID}/px4/ready" 2>/dev/null || echo '{"ready":false}')
px4_status=$(echo "$px4_result" | grep -q '"ready": true\|"ready":true' && echo "✓" || echo "✗")

echo "HTTP服务: ${http_status}"
echo "PX4状态: ${px4_status}"
echo "进程PID: ${ENV_PID}"
echo "日志文件: ${LOG_DIR}/env0.log"
echo ""

if [ "$px4_status" = "✓" ]; then
    echo "✓ 环境就绪，可以开始Mode B评估"
    echo ""
    echo "停止环境: pkill -9 -f mavlink_sim_vehicle"
    exit 0
else
    echo "✗ 环境未完全就绪"
    echo "查看日志: tail -f ${LOG_DIR}/env0.log"
    exit 1
fi

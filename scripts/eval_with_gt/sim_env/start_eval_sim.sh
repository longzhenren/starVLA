#!/bin/bash
# Mode B评估环境启动脚本
# 启动单个UAV用于闭环评估

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
PEGASUS_DIR="${HOME}/PegasusSimulator-5.1"
ISAACSIM_PYTHON="${HOME}/isaacsim-5.1.0/python.sh"

# 配置文件
CONFIG_FILE="${SCRIPT_DIR}/eval_uav_config.json"
LOG_DIR="/tmp/eval_sim_$(date +%Y%m%d_%H%M%S)"

# 端口配置
SIM_PORT=8081
CTRL_PORT=5009
UAV_ID=0

echo "========================================"
echo "Mode B评估环境启动器"
echo "========================================"
echo "配置文件: ${CONFIG_FILE}"
echo "日志目录: ${LOG_DIR}"
echo "HTTP端口: ${SIM_PORT}"
echo "控制端口: ${CTRL_PORT}"
echo "UAV ID: ${UAV_ID}"
echo ""

# 检查依赖
if [ ! -f "${ISAACSIM_PYTHON}" ]; then
    echo "错误: Isaac Sim未找到: ${ISAACSIM_PYTHON}"
    exit 1
fi

if [ ! -d "${PEGASUS_DIR}" ]; then
    echo "错误: PegasusSimulator未找到: ${PEGASUS_DIR}"
    exit 1
fi

if [ ! -f "${CONFIG_FILE}" ]; then
    echo "错误: 配置文件未找到: ${CONFIG_FILE}"
    exit 1
fi

# 创建日志目录
mkdir -p "${LOG_DIR}"

# 清理残留进程
echo "[1/3] 清理残留进程..."
pkill -9 -f "mavlink_sim_vehicle" 2>/dev/null || true
pkill -9 -f "px4_sitl" 2>/dev/null || true
sleep 2

# 清理PX4锁文件
rm -rf /tmp/px4_instance_* /tmp/px4-* /tmp/px4_lock-* /tmp/px4_*.pid 2>/dev/null || true

echo "[2/3] 启动仿真环境..."

# 启动仿真（加载Demo_Environment场景，使用评估专用脚本）
nohup ${ISAACSIM_PYTHON} "${SCRIPT_DIR}/eval_mavlink_vehicle.py" \
    --config "${CONFIG_FILE}" \
    --usd /home/user/export/Demo_Environment.usda \
    --sim-port ${SIM_PORT} \
    --ctrl-base-port ${CTRL_PORT} \
    > "${LOG_DIR}/sim.log" 2>&1 &

SIM_PID=$!
echo "仿真进程PID: ${SIM_PID}"

# 保存PID到文件
echo ${SIM_PID} > "${LOG_DIR}/sim.pid"

echo ""
echo "[3/3] 等待环境就绪..."

MAX_WAIT=120
READY=0

for wait_time in $(seq 1 ${MAX_WAIT}); do
    # 检查进程是否还在运行
    if ! kill -0 ${SIM_PID} 2>/dev/null; then
        echo ""
        echo "错误: 仿真进程已退出"
        echo "查看日志: tail -f ${LOG_DIR}/sim.log"
        exit 1
    fi

    # 检查HTTP服务器是否就绪
    if curl -s http://127.0.0.1:${SIM_PORT}/health > /dev/null 2>&1; then
        READY=1
        break
    fi

    if [ $((wait_time % 10)) -eq 0 ]; then
        echo "  等待中... ${wait_time}s"
    fi
    sleep 1
done

echo ""
if [ ${READY} -eq 1 ]; then
    echo "========================================"
    echo "✓ 评估环境启动成功！"
    echo "========================================"
    echo ""
    echo "环境信息:"
    echo "  HTTP服务器: http://127.0.0.1:${SIM_PORT}"
    echo "  控制端口: ${CTRL_PORT}"
    echo "  UAV ID: ${UAV_ID}"
    echo "  PX4 MAVLink: udpout:127.0.0.1:14580"
    echo "  日志目录: ${LOG_DIR}"
    echo "  进程PID: ${SIM_PID}"
    echo ""
    echo "测试连接:"
    echo "  curl http://127.0.0.1:${SIM_PORT}/health"
    echo ""
    echo "停止环境:"
    echo "  bash ${SCRIPT_DIR}/stop_eval_sim.sh"
    echo ""
    echo "运行评估:"
    echo "  cd ${PROJECT_ROOT}"
    echo "  bash scripts/eval_with_gt/run_gt_eval.sh \\"
    echo "    --checkpoint outputs/phase3_compare_6k/phase3_compare_6k/checkpoints/best_model \\"
    echo "    --task 2025-03-30_11-49-14"
    echo ""
else
    echo "========================================"
    echo "✗ 环境启动超时"
    echo "========================================"
    echo ""
    echo "查看日志:"
    echo "  tail -f ${LOG_DIR}/sim.log"
    echo ""
    echo "停止进程:"
    echo "  kill ${SIM_PID}"
    exit 1
fi

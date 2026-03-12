#!/bin/bash
# 评估环境依赖检查脚本

echo "========================================"
echo "Mode B评估环境依赖检查"
echo "========================================"
echo ""

ERRORS=0

# 检查Isaac Sim
echo "[1/4] 检查Isaac Sim..."
if [ -f "${HOME}/isaacsim-5.1.0/python.sh" ]; then
    echo "  ✓ Isaac Sim 5.1.0: ${HOME}/isaacsim-5.1.0/python.sh"
else
    echo "  ✗ Isaac Sim 5.1.0未找到: ${HOME}/isaacsim-5.1.0/python.sh"
    ERRORS=$((ERRORS + 1))
fi

# 检查PegasusSimulator
echo "[2/4] 检查PegasusSimulator..."
if [ -d "${HOME}/PegasusSimulator-5.1" ]; then
    echo "  ✓ PegasusSimulator: ${HOME}/PegasusSimulator-5.1"
    if [ -f "${HOME}/PegasusSimulator-5.1/examples/mavlink_sim_vehicle.py" ]; then
        echo "  ✓ mavlink_sim_vehicle.py存在"
    else
        echo "  ✗ mavlink_sim_vehicle.py未找到"
        ERRORS=$((ERRORS + 1))
    fi
else
    echo "  ✗ PegasusSimulator未找到: ${HOME}/PegasusSimulator-5.1"
    ERRORS=$((ERRORS + 1))
fi

# 检查PX4-Autopilot
echo "[3/4] 检查PX4-Autopilot..."
if [ -d "/home/user/PX4-Autopilot" ]; then
    echo "  ✓ PX4-Autopilot: /home/user/PX4-Autopilot"
else
    echo "  ✗ PX4-Autopilot未找到: /home/user/PX4-Autopilot"
    ERRORS=$((ERRORS + 1))
fi

# 检查配置文件
echo "[4/4] 检查配置文件..."
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "${SCRIPT_DIR}/eval_uav_config.json" ]; then
    echo "  ✓ 配置文件: ${SCRIPT_DIR}/eval_uav_config.json"
else
    echo "  ✗ 配置文件未找到: ${SCRIPT_DIR}/eval_uav_config.json"
    ERRORS=$((ERRORS + 1))
fi

echo ""
echo "========================================"
if [ ${ERRORS} -eq 0 ]; then
    echo "✓ 所有依赖检查通过"
    echo "========================================"
    echo ""
    echo "可以启动评估环境:"
    echo "  bash ${SCRIPT_DIR}/start_eval_sim.sh"
    exit 0
else
    echo "✗ 发现 ${ERRORS} 个问题"
    echo "========================================"
    echo ""
    echo "请先解决上述问题后再启动评估环境"
    exit 1
fi

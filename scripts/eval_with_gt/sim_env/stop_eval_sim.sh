#!/bin/bash
# 停止Mode B评估环境

echo "停止评估环境..."

# 停止所有相关进程
pkill -9 -f "mavlink_sim_vehicle" 2>/dev/null || true
pkill -9 -f "px4_sitl" 2>/dev/null || true

# 清理PX4锁文件
rm -rf /tmp/px4_instance_* /tmp/px4-* /tmp/px4_lock-* /tmp/px4_*.pid 2>/dev/null || true

echo "✓ 评估环境已停止"

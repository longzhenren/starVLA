#!/bin/bash
# 快速启动示例：运行exp005-008实验（带缓存管理）

set -e

echo "=========================================="
echo "UAV-VLA Training with Cache Management"
echo "=========================================="
echo ""

# 配置
EXPERIMENTS=(
    "starVLA/config/training/experiment_matrix_2026/exp005.yaml"
    "starVLA/config/training/experiment_matrix_2026/exp006.yaml"
    "starVLA/config/training/experiment_matrix_2026/exp007.yaml"
    "starVLA/config/training/experiment_matrix_2026/exp008.yaml"
)

# 检查配置文件
echo "检查配置文件..."
for config in "${EXPERIMENTS[@]}"; do
    if [ ! -f "$config" ]; then
        echo "❌ 配置文件不存在: $config"
        exit 1
    fi
    echo "✓ $config"
done
echo ""

# 检查系统资源
echo "检查系统资源..."
TOTAL_MEM=$(free -g | awk '/^Mem:/{print $2}')
USED_MEM=$(free -g | awk '/^Mem:/{print $3}')
SHM_AVAIL=$(df -BG /dev/shm | awk 'NR==2{print $4}' | sed 's/G//')

echo "  总内存: ${TOTAL_MEM}GB"
echo "  已用内存: ${USED_MEM}GB"
echo "  /dev/shm可用: ${SHM_AVAIL}GB"
echo ""

if [ "$TOTAL_MEM" -lt 400 ]; then
    echo "⚠️  警告: 系统总内存 < 400GB，可能需要调整MAX_MEMORY参数"
fi

if [ "$SHM_AVAIL" -lt 100 ]; then
    echo "⚠️  警告: /dev/shm可用空间 < 100GB，可能不足"
fi

# 询问用户
echo "准备运行 ${#EXPERIMENTS[@]} 个实验，使用缓存管理系统"
echo ""
read -p "是否继续? (y/n) " -n 1 -r
echo ""

if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "已取消"
    exit 0
fi

# 启动队列
echo ""
echo "启动实验队列..."
echo "日志目录: /root/exp/queue_logs/"
echo ""

bash scripts/run_experiments_queue.sh

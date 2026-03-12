#!/bin/bash
# 顺序训练所有3个数据分片
# 每个分片训练完成后自动清理缓存，然后加载下一个分片

set -e

# 配置
CONFIG_FILE="starVLA/config/training/experiment_matrix_2026/exp005.yaml"
MAX_MEMORY_GB=400
LOG_DIR="/root/exp/shard_training_logs"

# 创建日志目录
mkdir -p "$LOG_DIR"

echo "=========================================="
echo "Sequential Shard Training"
echo "=========================================="
echo "Config: $CONFIG_FILE"
echo "Max Memory: ${MAX_MEMORY_GB}GB"
echo "Log Directory: $LOG_DIR"
echo ""

# 训练3个分片
for shard_id in "shard_1_of_3" "shard_2_of_3" "shard_3_of_3"; do
    echo "=========================================="
    echo "Training: $shard_id"
    echo "=========================================="

    log_file="$LOG_DIR/${shard_id}_$(date +%Y%m%d_%H%M%S).log"

    echo "Log file: $log_file"
    echo ""

    # 运行训练
    if python scripts/train_shard.py \
        --config "$CONFIG_FILE" \
        --shard-id "$shard_id" \
        --max-memory "$MAX_MEMORY_GB" \
        > "$log_file" 2>&1; then

        echo "✓ $shard_id completed successfully"
    else
        echo "✗ $shard_id failed (see $log_file)"
        exit 1
    fi

    echo ""

    # 短暂延迟，确保资源释放
    sleep 5
done

echo "=========================================="
echo "All Shards Training Complete!"
echo "=========================================="
echo ""
echo "Logs saved in: $LOG_DIR"
echo ""
echo "Next steps:"
echo "1. Check training logs for each shard"
echo "2. Evaluate model performance"
echo "3. Optionally merge checkpoints from all shards"

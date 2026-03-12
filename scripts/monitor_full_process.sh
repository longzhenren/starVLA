#!/bin/bash
# 持续监控和协调脚本 - 监督整个训练流程

set -e

LOG_DIR="logs/monitor_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${LOG_DIR}"
MONITOR_LOG="${LOG_DIR}/monitor.log"

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a "${MONITOR_LOG}"
}

log "=========================================="
log "启动持续监控系统"
log "=========================================="

# 监控循环
while true; do
    log ""
    log "=== 状态检查 ==="

    # 1. 检查数据集下载状态
    if [ -f "logs/download.pid" ]; then
        DOWNLOAD_PID=$(cat logs/download.pid)
        if ps -p ${DOWNLOAD_PID} > /dev/null 2>&1; then
            PARQUET_COUNT=$(find /media/user/APP/parquet_files_new -name "*.parquet" 2>/dev/null | wc -l || echo 0)
            log "[数据集下载] 进行中 (PID: ${DOWNLOAD_PID}, 已下载: ${PARQUET_COUNT}/74)"
        else
            # 下载完成，检查结果
            PARQUET_COUNT=$(find /media/user/APP/parquet_files -name "*.parquet" 2>/dev/null | wc -l || echo 0)
            if [ ${PARQUET_COUNT} -ge 74 ]; then
                log "[数据集下载] ✓ 完成 (${PARQUET_COUNT}/74)"

                # 启动训练
                if [ ! -f "logs/train.pid" ] || ! ps -p $(cat logs/train.pid 2>/dev/null) > /dev/null 2>&1; then
                    log "[训练] 启动全量训练..."
                    bash scripts/auto_train_full.sh > "${LOG_DIR}/train_restart.log" 2>&1 &
                    echo $! > logs/train.pid
                    log "[训练] 已启动 (PID: $(cat logs/train.pid))"
                fi
            else
                log "[数据集下载] ✗ 失败或不完整 (${PARQUET_COUNT}/74)"
            fi
            rm -f logs/download.pid
        fi
    fi

    # 2. 检查训练状态
    if [ -f "logs/train.pid" ]; then
        TRAIN_PID=$(cat logs/train.pid)
        if ps -p ${TRAIN_PID} > /dev/null 2>&1; then
            # 检查训练进度
            if [ -f "logs/auto_training_*/train.log" ]; then
                LAST_LINE=$(tail -1 logs/auto_training_*/train.log 2>/dev/null || echo "")
                log "[训练] 运行中 (PID: ${TRAIN_PID})"
                if [ -n "${LAST_LINE}" ]; then
                    log "[训练] 最新: ${LAST_LINE:0:100}"
                fi
            fi
        else
            log "[训练] 进程已退出"
            rm -f logs/train.pid
        fi
    fi

    # 3. 检查评估环境状态
    if [ -f "logs/auto_training_*/eval.pid" ]; then
        EVAL_PID=$(cat logs/auto_training_*/eval.pid 2>/dev/null || echo "")
        if [ -n "${EVAL_PID}" ] && ps -p ${EVAL_PID} > /dev/null 2>&1; then
            if curl -s http://127.0.0.1:8081/health > /dev/null 2>&1; then
                log "[评估环境] ✓ 运行中 (PID: ${EVAL_PID})"
            else
                log "[评估环境] ⚠ 进程存在但HTTP不可用"
            fi
        else
            log "[评估环境] 未运行"
        fi
    fi

    # 4. GPU状态
    GPU_INFO=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null || echo "N/A")
    log "[GPU] ${GPU_INFO}"

    # 每30秒检查一次
    sleep 30
done

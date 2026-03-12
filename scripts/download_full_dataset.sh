#!/bin/bash
# 完整数据集下载脚本 - 从HuggingFace下载74个parquet文件
# 使用环境变量 HF_TOKEN
# 使用hf-mirror.com镜像加速下载

set -e

LOG_DIR="logs/dataset_download_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/download.log"

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a "${LOG_FILE}"
}

log "=========================================="
log "开始下载完整数据集（74个文件）"
log "=========================================="
log "目标目录: /media/user/APP/parquet_files/"
log "数据集: AmurBear/uav-flow3"
log "文件范围: train-00000.parquet 到 train-00073.parquet"
log "Token: ${HF_TOKEN}"
log "镜像: hf-mirror.com"

# 激活conda环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate uav-vla

# 设置HuggingFace镜像
export HF_ENDPOINT=https://hf-mirror.com

# 创建目标目录
mkdir -p /media/user/APP/parquet_files_new/

# 下载数据集
log ""
log "开始下载数据集..."

python3 << 'EOF'
from huggingface_hub import snapshot_download
import os
import sys

try:
    print("正在下载数据集...")
    print("仓库: AmurBear/uav-flow3")
    print("目标: /media/user/APP/parquet_files_new/")

    # 下载完整数据集
    snapshot_download(
        repo_id="AmurBear/uav-flow3",
        repo_type="dataset",
        local_dir="/media/user/APP/parquet_files_new/",
        allow_patterns="*.parquet",
        token=os.environ.get("HF_TOKEN"),
        resume_download=True,
        max_workers=4
    )

    print("✓ 数据集下载完成")
    sys.exit(0)

except Exception as e:
    print(f"✗ 下载失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
EOF

DOWNLOAD_STATUS=$?

if [ ${DOWNLOAD_STATUS} -eq 0 ]; then
    log "✓ 数据集下载成功"

    # 验证文件数量
    PARQUET_COUNT=$(find /media/user/APP/parquet_files_new -name "*.parquet" | wc -l)
    log "验证: 找到 ${PARQUET_COUNT} 个parquet文件"

    if [ ${PARQUET_COUNT} -ge 74 ]; then
        log "✓ 数据集完整（${PARQUET_COUNT}/74）"

        # 备份旧数据集
        if [ -d "/media/user/APP/parquet_files" ]; then
            log "备份旧数据集..."
            mv /media/user/APP/parquet_files /media/user/APP/parquet_files_old_$(date +%Y%m%d_%H%M%S)
        fi

        # 使用新数据集
        mv /media/user/APP/parquet_files_new /media/user/APP/parquet_files
        log "✓ 数据集已更新"

        exit 0
    else
        log "✗ 数据集不完整（${PARQUET_COUNT}/74）"
        exit 1
    fi
else
    log "✗ 数据集下载失败"
    exit 1
fi

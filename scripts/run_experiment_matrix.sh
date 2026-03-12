#!/bin/bash
# 实验矩阵批量执行脚本
# Experiment Matrix Batch Execution Script
#
# 用法 / Usage:
#   bash scripts/run_experiment_matrix.sh [priority|exp_id]
#
# 示例 / Examples:
#   bash scripts/run_experiment_matrix.sh 1          # 执行所有Priority 1实验
#   bash scripts/run_experiment_matrix.sh exp001    # 执行单个实验
#   bash scripts/run_experiment_matrix.sh all       # 执行所有实验

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 配置
CONFIG_DIR="starVLA/config/training/experiment_matrix_2026"
LOG_DIR="logs/experiment_matrix_2026"
DATA_PATH="${DATA_PATH:-/media/user/APP/parquet_files/}"

# HuggingFace镜像配置（解决模型下载问题）
export HF_ENDPOINT=https://hf-mirror.com

# 创建日志目录
mkdir -p "$LOG_DIR"

# 实验列表（按优先级分组）
declare -A PRIORITY_1=(
    ["exp001"]="Qwen3-2B + Depth + GR00T + PWVA"
    ["exp009"]="Qwen3-4B + Depth + GR00T + PWVA"
    ["exp017"]="Qwen2.5-3B + Depth + GR00T + PWVA"
    ["exp022"]="Qwen2.5-3B + NoDepth + GR00T + PW"
)

declare -A PRIORITY_2=(
    ["exp003"]="Qwen3-2B + Depth + OFT + PWVA"
    ["exp005"]="Qwen3-2B + NoDepth + GR00T + PWVA"
    ["exp011"]="Qwen3-4B + Depth + OFT + PWVA"
    ["exp013"]="Qwen3-4B + NoDepth + GR00T + PWVA"
    ["exp018"]="Qwen2.5-3B + Depth + GR00T + PW"
    ["exp019"]="Qwen2.5-3B + Depth + OFT + PWVA"
    ["exp021"]="Qwen2.5-3B + NoDepth + GR00T + PWVA"
)

declare -A PRIORITY_3=(
    ["exp002"]="Qwen3-2B + Depth + GR00T + PW"
    ["exp004"]="Qwen3-2B + Depth + OFT + PW"
    ["exp006"]="Qwen3-2B + NoDepth + GR00T + PW"
    ["exp007"]="Qwen3-2B + NoDepth + OFT + PWVA"
    ["exp008"]="Qwen3-2B + NoDepth + OFT + PW"
    ["exp010"]="Qwen3-4B + Depth + GR00T + PW"
    ["exp012"]="Qwen3-4B + Depth + OFT + PW"
    ["exp014"]="Qwen3-4B + NoDepth + GR00T + PW"
    ["exp015"]="Qwen3-4B + NoDepth + OFT + PWVA"
    ["exp016"]="Qwen3-4B + NoDepth + OFT + PW"
    ["exp020"]="Qwen2.5-3B + Depth + OFT + PW"
    ["exp023"]="Qwen2.5-3B + NoDepth + OFT + PWVA"
    ["exp024"]="Qwen2.5-3B + NoDepth + OFT + PW"
)

# 函数：打印带颜色的消息
print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# 函数：执行单个实验
run_experiment() {
    local exp_id=$1
    local description=$2

    print_info "开始实验: $exp_id - $description"

    local log_file="$LOG_DIR/${exp_id}_$(date +%Y%m%d_%H%M%S).log"
    local start_time=$(date +%s)

    # 检查配置文件是否存在
    if [ ! -f "$CONFIG_DIR/${exp_id}.yaml" ]; then
        print_error "配置文件不存在: $CONFIG_DIR/${exp_id}.yaml"
        return 1
    fi

    # 执行训练
    print_info "日志文件: $log_file"

    if CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python -m starVLA.training.train_uav_vla_hydra \
        --config-path "/root/starVLA/starVLA/config/training/experiment_matrix_2026" \
        --config-name "$exp_id" \
        datasets.vla_data.data_dir="$DATA_PATH" \
        > "$log_file" 2>&1; then

        local end_time=$(date +%s)
        local duration=$((end_time - start_time))
        print_success "实验完成: $exp_id (耗时: ${duration}s)"
        return 0
    else
        print_error "实验失败: $exp_id"
        print_error "查看日志: $log_file"
        return 1
    fi
}

# 函数：执行指定优先级的所有实验
run_priority() {
    local priority=$1
    local -n experiments="PRIORITY_$priority"

    print_info "=========================================="
    print_info "执行 Priority $priority 实验 (共 ${#experiments[@]} 个)"
    print_info "=========================================="

    local success_count=0
    local fail_count=0

    for exp_id in "${!experiments[@]}"; do
        if run_experiment "$exp_id" "${experiments[$exp_id]}"; then
            ((success_count++))
        else
            ((fail_count++))
        fi
        echo ""
    done

    print_info "=========================================="
    print_info "Priority $priority 完成: 成功 $success_count, 失败 $fail_count"
    print_info "=========================================="
}

# 函数：执行所有实验
run_all() {
    print_info "=========================================="
    print_info "执行所有24个实验"
    print_info "=========================================="

    run_priority 1
    echo ""
    run_priority 2
    echo ""
    run_priority 3

    print_success "所有实验执行完成！"
}

# 函数：显示帮助信息
show_help() {
    cat << EOF
实验矩阵批量执行脚本
Experiment Matrix Batch Execution Script

用法 / Usage:
  bash scripts/run_experiment_matrix.sh [option]

选项 / Options:
  1, 2, 3       执行指定优先级的所有实验
  exp001-024    执行单个实验
  all           执行所有24个实验
  list          列出所有实验
  help          显示此帮助信息

环境变量 / Environment Variables:
  DATA_PATH     数据路径 (默认: /media/user/APP/parquet_files/)

示例 / Examples:
  bash scripts/run_experiment_matrix.sh 1          # 执行Priority 1实验
  bash scripts/run_experiment_matrix.sh exp001    # 执行exp001
  bash scripts/run_experiment_matrix.sh all       # 执行所有实验

  # 自定义数据路径
  DATA_PATH=/path/to/data bash scripts/run_experiment_matrix.sh 1

日志位置 / Log Location:
  $LOG_DIR/

EOF
}

# 函数：列出所有实验
list_experiments() {
    echo "实验矩阵列表 (24个实验)"
    echo "========================================"

    echo ""
    echo "Priority 1 (⭐⭐⭐) - 4个实验:"
    for exp_id in "${!PRIORITY_1[@]}"; do
        echo "  $exp_id: ${PRIORITY_1[$exp_id]}"
    done | sort

    echo ""
    echo "Priority 2 (⭐⭐) - 7个实验:"
    for exp_id in "${!PRIORITY_2[@]}"; do
        echo "  $exp_id: ${PRIORITY_2[$exp_id]}"
    done | sort

    echo ""
    echo "Priority 3 (⭐) - 13个实验:"
    for exp_id in "${!PRIORITY_3[@]}"; do
        echo "  $exp_id: ${PRIORITY_3[$exp_id]}"
    done | sort

    echo ""
    echo "========================================"
}

# 主逻辑
main() {
    local option="${1:-help}"

    case "$option" in
        1)
            run_priority 1
            ;;
        2)
            run_priority 2
            ;;
        3)
            run_priority 3
            ;;
        all)
            run_all
            ;;
        list)
            list_experiments
            ;;
        help|--help|-h)
            show_help
            ;;
        exp*)
            # 检查实验ID是否有效
            if [[ -n "${PRIORITY_1[$option]}" ]]; then
                run_experiment "$option" "${PRIORITY_1[$option]}"
            elif [[ -n "${PRIORITY_2[$option]}" ]]; then
                run_experiment "$option" "${PRIORITY_2[$option]}"
            elif [[ -n "${PRIORITY_3[$option]}" ]]; then
                run_experiment "$option" "${PRIORITY_3[$option]}"
            else
                print_error "无效的实验ID: $option"
                echo ""
                list_experiments
                exit 1
            fi
            ;;
        *)
            print_error "无效的选项: $option"
            echo ""
            show_help
            exit 1
            ;;
    esac
}

# 执行主函数
main "$@"

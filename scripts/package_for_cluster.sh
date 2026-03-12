#!/bin/bash
# UAV-VLA 集群部署打包脚本

set -e

echo "========================================="
echo "UAV-VLA 集群部署打包工具"
echo "========================================="
echo ""

# 配置
PROJECT_NAME="uav-vla-training"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
PACKAGE_NAME="${PROJECT_NAME}_${TIMESTAMP}.tar.gz"
TEMP_DIR="/tmp/${PROJECT_NAME}_${TIMESTAMP}"

# 创建临时目录
echo "创建临时目录: ${TEMP_DIR}"
mkdir -p "${TEMP_DIR}"

# 复制核心代码
echo "复制核心代码..."
cp -r starVLA "${TEMP_DIR}/"

# 复制配置文件
echo "复制配置文件..."
mkdir -p "${TEMP_DIR}/configs"
cp -r starVLA/config/* "${TEMP_DIR}/configs/" 2>/dev/null || true

# 复制训练脚本
echo "复制训练脚本..."
mkdir -p "${TEMP_DIR}/scripts"
cp scripts/train_hf_uav.sh "${TEMP_DIR}/scripts/" 2>/dev/null || true

# 复制部署文档
echo "复制部署文档..."
cp DEPLOYMENT_README.md "${TEMP_DIR}/README.md"
cp CLAUDE.md "${TEMP_DIR}/CLAUDE.md" 2>/dev/null || true

# 创建环境配置文件
echo "创建环境配置文件..."
cat > "${TEMP_DIR}/requirements.txt" << 'EOF'
# PyTorch (根据 CUDA 版本调整)
torch>=2.0.0
torchvision>=0.15.0
torchaudio>=2.0.0

# Transformers & HuggingFace
transformers>=4.35.0
accelerate>=0.24.0
peft>=0.6.0
datasets>=2.14.0

# Qwen VL
qwen-vl-utils

# Configuration
hydra-core>=1.3.0
omegaconf>=2.3.0

# Data processing
pillow>=10.0.0
numpy>=1.24.0
pandas>=2.0.0
scipy>=1.11.0

# Logging & Monitoring
wandb>=0.15.0
tensorboard>=2.14.0

# Utilities
tqdm>=4.66.0
pyyaml>=6.0.0
EOF

# 创建快速启动脚本
echo "创建快速启动脚本..."
cat > "${TEMP_DIR}/quick_start.sh" << 'EOF'
#!/bin/bash
# 快速启动脚本

# 设置环境变量
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

# 检查数据集路径
if [ -z "$DATA_PATH" ]; then
    echo "错误: 请设置 DATA_PATH 环境变量"
    echo "示例: export DATA_PATH=/path/to/your/parquet_files/"
    exit 1
fi

# 启动训练
python -m starVLA.training.train_uav_vla_hydra \
    model=gr00t \
    data=uav_pw \
    lora=default \
    data.data_root_dir="${DATA_PATH}" \
    data.shuffle_trajectories=true \
    trainer.max_train_steps=10000 \
    trainer.save_interval=2000 \
    trainer.eval_interval=2000 \
    run_id="experiment_$(date +%Y%m%d_%H%M%S)"
EOF
chmod +x "${TEMP_DIR}/quick_start.sh"

# 创建数据集配置模板
echo "创建数据集配置模板..."
cat > "${TEMP_DIR}/dataset_config_template.yaml" << 'EOF'
# 数据集配置模板
# 复制此文件并修改为你的实际配置

dataset_type: uav_trajectory
data_root_dir: /path/to/your/parquet_files/  # 修改为你的数据集路径
per_device_batch_size: 1
num_workers: 0
streaming: true
shuffle_trajectories: true  # 训练时打乱轨迹顺序

# 数据模式选择 (PW, PVA, PWVA)
input_mode: PW
output_mode: PW
action_dim: 6
state_dim: 6

# 轨迹设置
horizon: 5
dt: 0.1
include_yaw: true
use_delta: true

# 指令类型
instr_type: unified

# 归一化
normalize: true
normalize_mode: minmax

# 图像
image_size: [224, 224]
skip_empty_images: true
cache_images: false

# 数据分割
train_ratio: 0.9
EOF

# 创建集群提交脚本模板 (SLURM)
echo "创建 SLURM 提交脚本模板..."
cat > "${TEMP_DIR}/submit_slurm.sh" << 'EOF'
#!/bin/bash
#SBATCH --job-name=uav-vla-training
#SBATCH --output=logs/train_%j.out
#SBATCH --error=logs/train_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=24:00:00

# 加载环境
source ~/.bashrc
conda activate uav-vla

# 设置环境变量
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

# 设置数据集路径
export DATA_PATH=/path/to/your/parquet_files/  # 修改为你的数据集路径

# 启动训练
cd /path/to/uav-vla-training/  # 修改为你的项目路径

python -m starVLA.training.train_uav_vla_hydra \
    model=gr00t \
    data=uav_pw \
    lora=default \
    data.data_root_dir="${DATA_PATH}" \
    data.shuffle_trajectories=true \
    trainer.max_train_steps=10000 \
    trainer.save_interval=2000 \
    trainer.eval_interval=2000 \
    run_id="exp_${SLURM_JOB_ID}"
EOF
chmod +x "${TEMP_DIR}/submit_slurm.sh"

# 创建安装脚本
echo "创建安装脚本..."
cat > "${TEMP_DIR}/install.sh" << 'EOF'
#!/bin/bash
# 环境安装脚本

set -e

echo "========================================="
echo "UAV-VLA 环境安装"
echo "========================================="
echo ""

# 检查 conda
if ! command -v conda &> /dev/null; then
    echo "错误: 未找到 conda，请先安装 Anaconda 或 Miniconda"
    exit 1
fi

# 创建环境
echo "创建 conda 环境..."
conda create -n uav-vla python=3.10 -y

# 激活环境
echo "激活环境..."
source $(conda info --base)/etc/profile.d/conda.sh
conda activate uav-vla

# 安装 PyTorch (根据 CUDA 版本调整)
echo "安装 PyTorch..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 安装其他依赖
echo "安装其他依赖..."
pip install -r requirements.txt

echo ""
echo "========================================="
echo "安装完成！"
echo "========================================="
echo ""
echo "使用方法:"
echo "  1. 激活环境: conda activate uav-vla"
echo "  2. 设置数据路径: export DATA_PATH=/path/to/your/data/"
echo "  3. 运行训练: ./quick_start.sh"
echo ""
EOF
chmod +x "${TEMP_DIR}/install.sh"

# 打包
echo "打包文件..."
cd /tmp
tar -czf "${PACKAGE_NAME}" "${PROJECT_NAME}_${TIMESTAMP}"

# 移动到当前目录
mv "${PACKAGE_NAME}" "${OLDPWD}/"

# 清理临时目录
echo "清理临时文件..."
rm -rf "${TEMP_DIR}"

echo ""
echo "========================================="
echo "打包完成！"
echo "========================================="
echo ""
echo "打包文件: ${PACKAGE_NAME}"
echo "文件大小: $(du -h ${PACKAGE_NAME} | cut -f1)"
echo ""
echo "上传到集群后，执行以下步骤:"
echo "  1. 解压: tar -xzf ${PACKAGE_NAME}"
echo "  2. 进入目录: cd ${PROJECT_NAME}_${TIMESTAMP}"
echo "  3. 阅读 README.md 了解详细说明"
echo "  4. 运行安装脚本: ./install.sh"
echo "  5. 修改数据集路径并启动训练"
echo ""

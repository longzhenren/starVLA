# 远程机器环境配置指南

## 预训练模型信息

| 模型 | Checkpoint | 训练步数 | 大小 |
|-----|-----------|---------|------|
| GR00T | `steps_20000_pytorch_model.pt` | 20000 | 9.4GB |
| OFT | `steps_5000_pytorch_model.pt` | 5000 | 9.2GB |

两个模型都基于 **Qwen3-VL-4B-Instruct**，在 Bridge-RT-1 机器人数据集上预训练，action_dim=7, action_horizon=16。

---

## 1. 从远程机器(125)拉取代码和数据

在125机器上执行：

```bash
# 创建目录
mkdir -p /home/user/vla
mkdir -p /home/user/uav-data

# 拉取项目代码 (排除.git和大文件)
rsync -avz --progress \
    --exclude='.git' \
    --exclude='pretrained_checkpoints' \
    --exclude='__pycache__' \
    --exclude='*.pyc' \
    user@192.168.196.81:/home/user/vla/starVLA/ \
    /home/user/vla/starVLA/

# 拉取预训练checkpoints (约19GB)
rsync -avz --progress \
    user@192.168.196.81:/home/user/vla/starVLA/pretrained_checkpoints/ \
    /home/user/vla/starVLA/pretrained_checkpoints/

# 拉取数据 (约49GB, 可能需要较长时间)
rsync -avz --progress \
    user@192.168.196.81:/home/user/uav-data/sim_collected_6env_20260122_final/ \
    /home/user/uav-data/sim_collected_6env_20260122_final/
```

---

## 2. 设置环境 (在125机器上)

```bash
# 创建符号链接 (保持与本地一致的路径结构)
ln -sf /home/user/uav-data/sim_collected_6env_20260122_final /home/user/vla/starVLA/data

# 进入项目目录
cd /home/user/vla/starVLA

# 创建虚拟环境并安装依赖
python3 -m venv venv
source venv/bin/activate

# 安装PyTorch (根据CUDA版本调整)
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124

# 安装项目依赖
pip install -r requirements.txt
pip install peft>=0.7.0 hydra-core>=1.3.0
pip install flash-attn --no-build-isolation  # 可选，需要CUDA编译环境

# 安装项目本身
pip install -e .
```

---

## 3. 下载基础VLM模型 (Qwen3-VL-4B)

```bash
# 如果需要代理
export HTTP_PROXY=http://10.134.64.104:17897
export HTTPS_PROXY=http://10.134.64.104:17897

# 下载Qwen3-VL-4B-Instruct
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='Qwen/Qwen3-VL-4B-Instruct',
    local_dir='/home/user/vla/starVLA/playground/Pretrained_models/Qwen3-VL-4B-Instruct'
)
"
```

---

## 4. 测试微调

```bash
cd /home/user/vla/starVLA
source venv/bin/activate

# 使用GR00T预训练checkpoint微调
python3 -m starVLA.training.train_uav_vla_hydra \
    model=qwen3_gr00t \
    model.pretrained_path=/home/user/vla/starVLA/pretrained_checkpoints/Qwen3VL-GR00T-Bridge-RT-1/checkpoints/steps_20000_pytorch_model.pt \
    model.qwenvl.base_vlm=/home/user/vla/starVLA/playground/Pretrained_models/Qwen3-VL-4B-Instruct \
    data=uav_sim \
    data.data_root_dir=/home/user/vla/starVLA/data \
    trainer.max_train_steps=1000 \
    trainer.save_interval=500

# 或使用OFT预训练checkpoint微调
python3 -m starVLA.training.train_uav_vla_hydra \
    model=qwen3_oft \
    model.pretrained_path=/home/user/vla/starVLA/pretrained_checkpoints/Qwen3VL-OFT-Bridge-RT-1/checkpoints/steps_5000_pytorch_model.pt \
    model.qwenvl.base_vlm=/home/user/vla/starVLA/playground/Pretrained_models/Qwen3-VL-4B-Instruct \
    data=uav_sim \
    data.data_root_dir=/home/user/vla/starVLA/data \
    trainer.max_train_steps=1000 \
    trainer.save_interval=500
```

---

## 备注

- 源机器(81): `192.168.196.81`
- 目标机器(125): `192.168.196.125:2222`, 密码 `colab8888`
- 代理地址: `http://10.134.64.104:17897`
- 数据大小: 约49GB
- Checkpoints大小: 约19GB

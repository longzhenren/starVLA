#!/usr/bin/env python3
"""
Phase 6 实验部署包生成器
生成24个完整实验配置 + 代码修改 + 启动脚本 + 文档
"""

import os
from pathlib import Path

# 实验矩阵定义
VLM_MODELS = {
    'qwen25_3b': 'Qwen/Qwen2.5-VL-3B-Instruct',
    'qwen3_4b': 'Qwen/Qwen3-VL-4B-Instruct',
    'qwen3_2b': 'Qwen/Qwen3-VL-2B-Instruct',
}

ARCHITECTURES = ['gr00t', 'oft']
STATE_MODES = {
    'pw': {'mode': 'PW', 'dim': 6, 'desc': 'Position+姿态delta'},
    'pwva': {'mode': 'PWVA', 'dim': 12, 'desc': 'Position+姿态+Velocity+Acceleration'}
}
DEPTH_OPTIONS = [False, True]

def generate_config(vlm_key, arch, state_key, use_depth, exp_id):
    """生成单个实验配置文件"""
    vlm_model = VLM_MODELS[vlm_key]
    state_info = STATE_MODES[state_key]

    depth_suffix = '_depth' if use_depth else ''
    config_name = f"exp6_1_{vlm_key}_{arch}_{state_key}{depth_suffix}_50k"

    framework_type = "QwenGR00T" if arch == "gr00t" else "QwenOFT"
    action_model_type = "FlowMatching" if arch == "gr00t" else "MLP"

    config = f"""# Phase 6.1 实验配置: {config_name}
# VLM: {vlm_model}
# 架构: {arch.upper()}
# 状态模式: {state_info['desc']} ({state_info['dim']}D)
# 深度信息: {'启用' if use_depth else '禁用'}
# 训练步数: 50000 (全量数据)

run_id: {config_name}

# VLM配置
vlm:
  model_name: {vlm_model}
  pretrained_checkpoint: null
  freeze_vision_encoder: false
  freeze_language_model: false

# 框架配置
framework:
  framework_type: {framework_type}
  action_model:
    action_model_type: {action_model_type}
    action_dim: {state_info['dim']}
    action_horizon: 5
"""

    if arch == "oft":
        config += f"""    chunk_len: 5
    hidden_dim: 512
    num_layers: 3
    dropout: 0.1
"""
    else:
        config += f"""    num_diffusion_steps: 100
    noise_scheduler_type: ddpm
"""

    config += f"""
# 状态管理器配置
state_manager:
  input_mode: {state_info['mode']}
  output_mode: {state_info['mode']}
  dt: 0.1
  horizon: 5

# 数据配置
datasets:
  vla_data:
    dataset_type: hf_uav
    data_dir: /media/user/APP/parquet_files/
    split: train
    streaming: false
    max_train_samples: null  # 使用全部682K帧
    max_val_samples: 1000
    batch_size: 1
    num_workers: 4

# 训练配置
trainer:
  max_train_steps: 50000
  num_warmup_steps: 1500
  save_interval: 2000  # 每2000步保存checkpoint
  eval_interval: 500
  logging_frequency: 10
  per_device_batch_size: 1
  gradient_accumulation_steps: 4
  learning_rate:
    base: 2e-4
    qwen_vl_interface: 2e-4
    action_model: 2e-4
  lr_scheduler_type: cosine_with_min_lr
  gradient_clipping: 1.0

  # Checkpoint配置
  save_total_limit: 5  # 最多保留5个checkpoint
  save_best_model: true  # 保存最佳模型
  metric_for_best_model: eval/ndtw_mean
  greater_is_better: true

# LoRA配置
lora:
  enabled: true
  r: 16
  alpha: 32
  dropout: 0.1
  target_modules:
    - q_proj
    - k_proj
    - v_proj
    - o_proj
    - gate_proj
    - up_proj
    - down_proj

# Depth Expert配置
depth_expert:
  enabled: {str(use_depth).lower()}
"""

    if use_depth:
        config += """  rgb_dim: 2048
  depth_dim: 512
  num_depth_tokens: 16
  num_codebook_entries: 512
  num_layers: 3
  num_heads: 8
  dropout: 0.1
  use_time_conditioning: false
  pretrained_encoder: null

depth_loss_scheduler:
  max_weight: 1.0
  min_weight: 0.1
  total_steps: 50000
  warmup_steps: 2000
"""

    config += f"""
# WandB配置
wandb:
  enabled: true
  project: uav-vla-phase6
  entity: amurbuaa
  name: {config_name}
  tags:
    - phase6
    - {vlm_key}
    - {arch}
    - {state_key}
"""

    if use_depth:
        config += "    - depth\n"

    return config_name, config

def generate_all_configs():
    """生成所有24个配置文件"""
    configs_dir = Path("/tmp/phase6_configs")
    configs_dir.mkdir(exist_ok=True)

    exp_list = []
    exp_id = 1

    for vlm_key in VLM_MODELS.keys():
        for arch in ARCHITECTURES:
            for state_key in STATE_MODES.keys():
                for use_depth in DEPTH_OPTIONS:
                    config_name, config_content = generate_config(
                        vlm_key, arch, state_key, use_depth, exp_id
                    )

                    # 保存配置文件
                    config_path = configs_dir / f"{config_name}.yaml"
                    with open(config_path, 'w') as f:
                        f.write(config_content)

                    exp_list.append({
                        'id': exp_id,
                        'name': config_name,
                        'vlm': vlm_key,
                        'arch': arch,
                        'state': state_key,
                        'depth': use_depth,
                        'config_path': str(config_path)
                    })

                    exp_id += 1

    print(f"✓ 生成了 {len(exp_list)} 个配置文件到: {configs_dir}")
    return exp_list, configs_dir

def generate_launch_script(exp_list, configs_dir):
    """生成批量启动脚本"""
    script = """#!/bin/bash
# Phase 6 实验批量启动脚本
# 用法: ./launch_phase6_experiments.sh [start_id] [end_id]
# 示例: ./launch_phase6_experiments.sh 1 24  # 启动所有实验
#       ./launch_phase6_experiments.sh 1 8   # 只启动前8个实验

START_ID=${1:-1}
END_ID=${2:-24}

echo "========================================="
echo "Phase 6 实验批量启动"
echo "启动实验: $START_ID 到 $END_ID"
echo "========================================="

# 激活conda环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate uav-vla

# 设置离线模式
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# 实验列表
"""

    for exp in exp_list:
        script += f"\n# {exp['id']}. {exp['name']}\n"

    script += """
# 启动函数
launch_experiment() {
    local exp_id=$1
    local config_path=$2
    local exp_name=$3

    if [ $exp_id -lt $START_ID ] || [ $exp_id -gt $END_ID ]; then
        return
    fi

    echo ""
    echo "========================================="
    echo "启动实验 $exp_id: $exp_name"
    echo "配置: $config_path"
    echo "========================================="

    # 创建日志目录
    log_dir="outputs/phase6_logs"
    mkdir -p $log_dir

    # 启动训练
    nohup python3 -m starVLA.training.train_uav_vla \\
        --config_yaml $config_path \\
        > $log_dir/${exp_name}.log 2>&1 &

    local pid=$!
    echo "✓ 实验已启动 (PID: $pid)"
    echo "日志文件: $log_dir/${exp_name}.log"

    # 等待30秒确保启动成功
    sleep 30
}

# 启动所有实验
"""

    for exp in exp_list:
        script += f'launch_experiment {exp["id"]} "{exp["config_path"]}" "{exp["name"]}"\n'

    script += """
echo ""
echo "========================================="
echo "所有实验已启动完成"
echo "========================================="
echo ""
echo "监控命令:"
echo "  - 查看所有进程: ps aux | grep train_uav_vla"
echo "  - 查看GPU状态: nvidia-smi"
echo "  - 查看日志: tail -f outputs/phase6_logs/<exp_name>.log"
echo ""
"""

    script_path = configs_dir / "launch_phase6_experiments.sh"
    with open(script_path, 'w') as f:
        f.write(script)

    os.chmod(script_path, 0o755)
    print(f"✓ 生成启动脚本: {script_path}")
    return script_path

def generate_readme(exp_list, configs_dir, script_path):
    """生成详细的README文档"""
    readme = """# Phase 6 实验部署指南

## 实验概述

**目标**: 系统对比不同VLM backbone、架构、状态表示和深度信息对UAV轨迹预测的影响

**实验数量**: 24个完整实验
**训练步数**: 50,000步/实验
**数据规模**: 682,550帧（完整数据集）
**预计总时间**: ~96小时（4天）

---

## 1. 环境准备

### 1.1 系统要求

- GPU: NVIDIA RTX 4090 (24GB) 或更高
- 内存: 64GB+ 推荐
- 存储: 500GB+ 可用空间
- 操作系统: Ubuntu 20.04/22.04

### 1.2 安装依赖

```bash
# 创建conda环境
conda create -n uav-vla python=3.10 -y
conda activate uav-vla

# 安装PyTorch (CUDA 11.8)
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu118

# 安装其他依赖
pip install transformers==4.36.0
pip install accelerate==0.25.0
pip install peft==0.7.1
pip install datasets==2.16.0
pip install wandb==0.16.1
pip install hydra-core==1.3.2
pip install omegaconf==2.3.0
pip install pillow==10.1.0
pip install numpy==1.24.3
pip install pandas==2.1.4
pip install scipy==1.11.4
pip install scikit-learn==1.3.2
pip install matplotlib==3.8.2
pip install seaborn==0.13.0
pip install tqdm==4.66.1
pip install pyarrow==14.0.1
```

---

## 2. 数据集准备

### 2.1 数据集下载

数据集位于HuggingFace: `AmurBear/uav-flow3`

**方法1: 使用HuggingFace CLI下载（推荐）**

```bash
# 安装HuggingFace CLI
pip install huggingface-hub[cli]

# 登录HuggingFace（如果是私有数据集）
huggingface-cli login

# 下载数据集到本地
huggingface-cli download AmurBear/uav-flow3 \\
    --repo-type dataset \\
    --local-dir /media/user/APP/parquet_files/ \\
    --local-dir-use-symlinks False
```

**方法2: 使用Python脚本下载**

```python
from datasets import load_dataset

# 下载并保存为parquet格式
dataset = load_dataset("AmurBear/uav-flow3", split="train")
dataset.save_to_disk("/media/user/APP/parquet_files/")
```

### 2.2 数据集验证

```bash
# 检查数据文件
ls -lh /media/user/APP/parquet_files/

# 应该看到34个parquet文件，总计约330GB
# 示例输出:
# -rw-r--r-- 1 user user 9.7G  data-00000-of-00034.parquet
# -rw-r--r-- 1 user user 9.7G  data-00001-of-00034.parquet
# ...
```

### 2.3 数据格式说明

每个parquet文件包含以下字段:
- `task_id`: 轨迹ID
- `frame_idx`: 帧索引
- `rgb_image`: RGB图像（bytes）
- `depth_image`: 深度图像（bytes）
- `json`: JSON字符串，包含:
  - `delta`: 位置和姿态的delta值
    - `position`: [Δx, Δy, Δz]
    - `euler`: [Δroll, Δpitch, Δyaw]
  - `trajectory`: 轨迹数据
    - `linvel`: 线速度 [vx, vy, vz]
    - `linacc`: 线加速度 [ax, ay, az]

---

## 3. 代码修改

### 3.1 StateManager修改

已修改 `starVLA/dataloader/uav/state_manager.py`:
- 添加PW和PWVA模式支持
- 更新SUPPORTED_MODES: `["P", "V", "A", "PV", "VA", "PVA", "PW", "PWVA"]`
- 更新MODE_DIMS: `{"PW": 6, "PWVA": 12}`

### 3.2 数据加载器修改

已修改 `starVLA/dataloader/hf_uav_dataset.py`:
- 支持从json的delta字段读取position_delta和euler_delta
- 支持从trajectory字段读取velocity和acceleration

---

## 4. 实验配置

### 4.1 实验矩阵

**组合维度**:
- VLM Backbone: 3种 (Qwen2.5-3B, Qwen3-4B, Qwen3-2B)
- 架构: 2种 (GR00T, OFT)
- 状态模式: 2种 (P+W 6D, P+W+VA 12D)
- 深度信息: 2种 (无, 有)

**总实验数**: 3 × 2 × 2 × 2 = 24个

### 4.2 实验列表

"""

    # 添加实验列表表格
    readme += "| ID | 实验名称 | VLM | 架构 | 状态 | Depth |\n"
    readme += "|----|---------|-----|------|------|-------|\n"

    for exp in exp_list:
        depth_mark = "✅" if exp['depth'] else "❌"
        readme += f"| {exp['id']} | {exp['name']} | {exp['vlm']} | {exp['arch'].upper()} | {exp['state'].upper()} | {depth_mark} |\n"

    readme += """
---

## 5. 启动实验

### 5.1 启动所有24个实验

```bash
cd /tmp/phase6_configs
./launch_phase6_experiments.sh 1 24
```

### 5.2 启动部分实验

```bash
# 只启动前8个实验（Qwen2.5-3B的所有配置）
./launch_phase6_experiments.sh 1 8

# 启动实验9-16（Qwen3-4B的所有配置）
./launch_phase6_experiments.sh 9 16

# 启动实验17-24（Qwen3-2B的所有配置）
./launch_phase6_experiments.sh 17 24
```

### 5.3 单独启动某个实验

```bash
# 激活环境
conda activate uav-vla

# 设置离线模式
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# 启动训练
python3 -m starVLA.training.train_uav_vla \\
    --config_yaml /tmp/phase6_configs/<config_name>.yaml \\
    > outputs/phase6_logs/<config_name>.log 2>&1 &
```

---

## 6. 监控实验

### 6.1 查看运行状态

```bash
# 查看所有训练进程
ps aux | grep train_uav_vla

# 查看GPU状态
nvidia-smi

# 查看GPU利用率（实时）
watch -n 1 nvidia-smi
```

### 6.2 查看训练日志

```bash
# 查看特定实验的日志
tail -f outputs/phase6_logs/<exp_name>.log

# 查看最新的训练进度
tail -100 outputs/phase6_logs/<exp_name>.log | grep "Step"

# 查看评估结果
grep "eval/ndtw_mean" outputs/phase6_logs/<exp_name>.log
```

### 6.3 WandB监控

所有实验会自动上传到WandB:
- Project: `uav-vla-phase6`
- Entity: `amurbuaa`

访问: https://wandb.ai/amurbuaa/uav-vla-phase6

---

## 7. Checkpoint管理

### 7.1 Checkpoint保存策略

- 每2000步保存一次checkpoint
- 最多保留5个最新checkpoint
- 自动保存最佳模型（基于eval/ndtw_mean）

### 7.2 Checkpoint位置

```
outputs/
└── <exp_name>/
    ├── checkpoint-2000/
    ├── checkpoint-4000/
    ├── checkpoint-6000/
    ├── checkpoint-8000/
    ├── checkpoint-10000/
    └── best_model/  # 最佳模型
```

### 7.3 恢复训练

如果训练中断，可以从checkpoint恢复:

```bash
python3 -m starVLA.training.train_uav_vla \\
    --config_yaml /tmp/phase6_configs/<config_name>.yaml \\
    --resume_from_checkpoint outputs/<exp_name>/checkpoint-<step>
```

---

## 8. 结果提取

### 8.1 提取所有实验结果

```bash
python3 scripts/extract_phase6_results.py
```

输出: `outputs/phase6_results.json`

### 8.2 生成结果表格

```bash
python3 scripts/generate_phase6_tables.py
```

输出:
- `outputs/phase6_results_table.md`
- `paper/tables/phase6_results.tex`

---

## 9. 常见问题

### 9.1 GPU内存不足

如果遇到OOM错误:
1. 减小batch size（已设为1）
2. 减小gradient_accumulation_steps（当前为4）
3. 使用更小的VLM模型（Qwen3-2B）

### 9.2 数据加载慢

如果数据加载慢:
1. 增加num_workers（当前为4）
2. 确保数据在SSD上
3. 使用streaming=false（已设置）

### 9.3 训练中断

如果训练意外中断:
1. 检查日志文件找出原因
2. 使用--resume_from_checkpoint恢复
3. 如果checkpoint损坏，从上一个checkpoint恢复

---

## 10. 预期结果

### 10.1 训练时间

- 单个实验: ~4小时（50K步，~3.5 it/s）
- 24个实验串行: ~96小时（4天）
- 建议: 分批运行，每批8个实验

### 10.2 性能预期

基于Phase 5结果:
- OFT架构 > GR00T架构（预计提升15-20%）
- P+W+VA > P+W（预计提升10-15%）
- 有Depth > 无Depth（预计提升1-2%）
- Qwen3-4B可能表现最佳

### 10.3 最佳配置预测

预计最佳配置:
- VLM: Qwen3-VL-4B
- 架构: OFT
- 状态: P+W+VA (12D)
- Depth: 启用

预期NDTW: 0.90+

---

## 11. 联系方式

如有问题，请联系:
- Email: amurbear@example.com
- GitHub: https://github.com/AmurBear/uav-vla

---

**祝实验顺利！🚀**
"""

    readme_path = configs_dir / "README.md"
    with open(readme_path, 'w') as f:
        f.write(readme)

    print(f"✓ 生成README文档: {readme_path}")
    return readme_path

def main():
    print("="*60)
    print("Phase 6 实验部署包生成器")
    print("="*60)
    print()

    # 生成所有配置文件
    exp_list, configs_dir = generate_all_configs()
    print()

    # 生成启动脚本
    script_path = generate_launch_script(exp_list, configs_dir)
    print()

    # 生成README文档
    readme_path = generate_readme(exp_list, configs_dir, script_path)
    print()

    print("="*60)
    print("✓ 部署包生成完成！")
    print("="*60)
    print()
    print(f"配置文件目录: {configs_dir}")
    print(f"启动脚本: {script_path}")
    print(f"README文档: {readme_path}")
    print()
    print("下一步:")
    print("1. 将整个目录复制到目标机器")
    print("2. 按照README.md的说明准备环境和数据")
    print("3. 运行启动脚本开始实验")
    print()

if __name__ == "__main__":
    main()

# 旧实验配置归档 (2026-02-18)

本目录包含2026年2月18日之前的实验配置文件，已被新的实验矩阵系统取代。

## 归档原因

为了系统性地评估UAV-VLA模型的不同组合，我们设计了新的实验矩阵系统（24个实验），涵盖：
- 3种VLM模型（Qwen3-2B, Qwen3-4B, Qwen2.5-3B）
- 2种Depth-Expert配置（使用/不使用）
- 2种动作头（GR00T, OFT）
- 2种动作模式（PW, PWVA）

旧的实验配置文件已完成其历史使命，现归档于此以供参考。

## 归档文件列表

### 消融实验 (Ablation Experiments)
- `ablation_base_only.yaml` - 仅使用基础损失
- `ablation_no_delta.yaml` - 不使用delta量
- `ablation_no_depth.yaml` - 不使用深度图

### 全数据训练 (Full Data Training)
- `fulldata_pw_10k.yaml` - PW模式全数据训练（10K步）
- `fulldata_pwva_10k.yaml` - PWVA模式全数据训练（10K步）

### 超参数搜索 (Hyperparameter Search)
- `hp_lr_1.5e-4.yaml` - 学习率1.5e-4
- `hp_lr_3e-4.yaml` - 学习率3e-4
- `hp_warmup_200.yaml` - Warmup步数200
- `hp_search_1.yaml` - 超参数搜索配置1
- `hp_search_2.yaml` - 超参数搜索配置2

### 损失函数优化 (Loss Function Optimization)
- `loss_base_2.0.yaml` - 基础损失权重2.0
- `loss_endpoint_1.0.yaml` - 终点损失权重1.0
- `loss_physics_0.5.yaml` - 物理一致性损失权重0.5

### UAV-VLA基础配置 (UAV-VLA Base Configurations)
- `uav_vla_delta_baseline.yaml` - Delta量基线配置
- `uav_vla_delta_depth.yaml` - Delta量+深度图配置
- `uav_vla_delta_pos.yaml` - Delta量+位置配置
- `uav_vla_delta_with_att.yaml` - Delta量+姿态配置
- `uav_vla_fulldata.yaml` - 全数据配置
- `uav_vla_hf.yaml` - HuggingFace数据集配置
- `uav_vla_memory.yaml` - 记忆增强配置
- `uav_vla_oft.yaml` - OFT动作头配置
- `baseline_full_training.yaml` - 完整基线训练配置

## 实验结果参考

### 最佳超参数（来自超参数搜索）
- **学习率**: 1.5e-4 (NDTW=0.7406, +3.4% vs baseline)
- **Warmup步数**: 200 (NDTW=0.7303, +1.9% vs baseline)

### 最佳损失权重（来自损失搜索）
- **lambda_endpoint**: 0.5
- **lambda_smoothness**: 0.20
- **lambda_physics**: 0.2
- **lambda_directional**: 0.1

### 全数据训练结果
- **fulldata_pw_10k**: NDTW=0.7169 @ step 2000 (最佳)
- **fulldata_pwva_10k**: 训练中

## 新实验矩阵

新的实验配置位于：`starVLA/config/training/experiment_matrix_2026/`

查看新实验矩阵：
```bash
cat starVLA/config/training/experiment_matrix_2026/README.md
```

执行新实验：
```bash
bash scripts/run_experiment_matrix.sh list  # 列出所有实验
bash scripts/run_experiment_matrix.sh 1     # 执行Priority 1实验
bash scripts/run_experiment_matrix.sh exp001  # 执行单个实验
```

## 归档日期

2026-02-18

## 相关文档

- 新实验矩阵设计：`CLAUDE.md` (搜索"完整实验矩阵设计")
- 实验配置目录：`starVLA/config/training/experiment_matrix_2026/`
- 批量执行脚本：`scripts/run_experiment_matrix.sh`

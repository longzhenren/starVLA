# UAV-VLA 实验方案与分析报告

> **项目**: UAV-VLA 具身智能实验室
> **日期**: 2026-02-12
> **状态**: GR00T基线已完成 · OFT变体已完成 (5000/5000)
> **WandB**: [uav-vla-trajectory](https://wandb.ai/amurbuaa/uav-vla-trajectory)

---

## 目录

1. [评价指标定义与含义](#1-评价指标定义与含义)
2. [主实验方案](#2-主实验方案)
3. [消融实验方案](#3-消融实验方案)
4. [训练启动入口与自动化脚本](#4-训练启动入口与自动化脚本)
5. [当前实验结果与分析](#5-当前实验结果与分析)
6. [LaTeX论文表格](#6-latex论文表格)
7. [结论与下一步计划](#7-结论与下一步计划)

---

## 1. 评价指标定义与含义

### 1.1 轨迹评价指标

| 指标 | 全称 | 范围 | 方向 | 单位 | 公式 |
|------|------|------|------|------|------|
| **NDTW** | 归一化动态时间规整 | [0, 1] | **越高越好** ↑ | 无量纲 | `exp(-DTW / (τ × L))` |
| **DTW** | 动态时间规整距离 | [0, +∞) | **越低越好** ↓ | 米 | 最优时间对齐下的累积距离 |
| **ATE** | 绝对轨迹误差 | [0, +∞) | **越低越好** ↓ | 米 | `mean(‖p_pred[t] - p_gt[t]‖₂)` |
| **FDE** | 终点位移误差 | [0, +∞) | **越低越好** ↓ | 米 | `‖p_pred[H] - p_gt[H]‖₂` |

#### 各指标详细说明

**NDTW（归一化动态时间规整，主指标）**
- 衡量预测轨迹与真实轨迹的整体形状相似度
- 通过动态时间规整算法允许时间轴上的弹性对齐，容许速度差异
- 归一化到 [0, 1] 区间：1.0 表示完美匹配，0.0 表示完全不相似
- **选为主指标的原因**：同时捕捉空间精度和时序顺序，且有界、可跨实验比较

**DTW（动态时间规整距离）**
- NDTW 的原始距离版本，未做归一化
- 通过寻找两条轨迹之间的最优点对点映射来计算总欧式距离
- 允许不同长度和速度的轨迹进行比较

**ATE（绝对轨迹误差）**
- 逐时间步计算预测位置与真实位置的欧式距离，然后取平均
- 反映整体空间偏移程度——高 ATE 意味着预测轨迹系统性偏离真实轨迹
- 不考虑时间对齐，要求预测和真值严格按时间索引对应

**FDE（终点位移误差）**
- 只关注轨迹最后一个时间步的预测误差
- 对导航任务至关重要——UAV 是否到达正确的目标位置
- 高 FDE 意味着累积误差导致终点偏离

### 1.2 训练损失指标

| 指标 | 说明 | 方向 |
|------|------|------|
| **action_loss** | 动作预测损失（GR00T: 流匹配MSE / OFT: L1回归） | **越低越好** ↓ |
| **total_loss** | 加权总损失（含 endpoint, smoothness, physics 等） | **越低越好** ↓ |

**注意**：GR00T 和 OFT 的训练损失数值**不可直接比较**，因为损失函数定义不同。

---

## 2. 主实验方案

### 2.1 实验目标

验证不同动作头（Action Head）架构在 UAV 轨迹预测任务上的性能差异，找到最优方案。

### 2.2 Baseline 对比列表

| 实验ID | 框架名称 | 动作头类型 | VLM骨干 | 训练模式 | 说明 |
|--------|----------|-----------|---------|----------|------|
| **E1** | QwenGR00T | FlowMatching (DiT扩散) | Qwen2.5-VL-3B | LoRA | 基线方案：流匹配生成式动作头 |
| **E2** | QwenOFT | MLP L1回归 | Qwen2.5-VL-3B | LoRA | 动作Token + MLP确定性回归 |
| **E3** | QwenGR00T | FlowMatching | Qwen2.5-VL-3B | SFT全参微调 | 对比 LoRA vs SFT 训练效率 |
| **E4** | QwenOFT | MLP L1回归 | Qwen2.5-VL-3B | SFT全参微调 | OFT 的 SFT 版本 |

### 2.3 主实验评价指标

| 指标类别 | 具体指标 | 主/辅 | 说明 |
|----------|----------|-------|------|
| 轨迹形状 | NDTW ↑ | **主指标** | 归一化轨迹相似度 |
| 轨迹距离 | DTW ↓ | 辅助 | 原始DTW距离 |
| 空间精度 | ATE ↓ | 辅助 | 平均位置误差 |
| 终点精度 | FDE ↓ | 辅助 | 终点位移误差 |
| 推理一致性 | NDTW_std ↓ | 辅助 | 多次推理标准差（评估稳定性） |
| 训练效率 | 收敛步数 ↓ | 辅助 | 达到阈值NDTW所需步数 |

### 2.4 主实验配置矩阵

```yaml
# 各实验的关键配置差异
E1_GR00T_LoRA:
  framework.name: QwenGR00T
  framework.action_model.action_model_type: FlowMatching
  training_mode: lora
  trainer.learning_rate.qwen_vl_interface: 1e-05
  trainer.learning_rate.action_model: 1e-04
  datasets.vla_data.per_device_batch_size: 1
  trainer.gradient_accumulation_steps: 4

E2_OFT_LoRA:
  framework.name: QwenOFT
  framework.action_model.action_model_type: MLP
  training_mode: lora
  trainer.learning_rate.qwen_vl_interface: 5e-06
  trainer.learning_rate.action_model: 5e-04
  datasets.vla_data.per_device_batch_size: 2
  trainer.gradient_accumulation_steps: 2

E3_GR00T_SFT:
  framework.name: QwenGR00T
  training_mode: sft
  trainer.learning_rate.base: 5e-06  # SFT需更低学习率

E4_OFT_SFT:
  framework.name: QwenOFT
  training_mode: sft
  trainer.learning_rate.base: 5e-06
```

---

## 3. 消融实验方案

### 3.1 核心组件识别

UAV-VLA 系统的核心组件分为以下三层：

```
┌─────────────────────────────────────────────┐
│            完整 UAV-VLA 系统                 │
├─────────────┬───────────────┬───────────────┤
│  视觉编码器  │   动作头      │   损失函数     │
│  (Vision)   │  (Action)    │   (Loss)      │
├─────────────┼───────────────┼───────────────┤
│ Qwen2.5-VL  │ FlowMatching │ Huber基础损失  │
│ LoRA适配    │ MLP回归       │ Endpoint损失  │
│ 梯度检查点  │               │ Smoothness损失 │
│             │               │ Physics损失   │
│             │               │ Directional损失│
└─────────────┴───────────────┴───────────────┘
```

### 3.2 消融实验组合表

#### A. 动作头消融（固定 VLM + LoRA + 全部损失）

| 消融ID | 动作头 | 说明 |
|--------|--------|------|
| A1 | FlowMatching (DiT) | 完整基线 = E1 |
| A2 | MLP L1回归 | 完整OFT = E2 |

#### B. 损失函数消融（固定 QwenGR00T + LoRA）

| 消融ID | Base | Endpoint | Smoothness | Physics | 说明 |
|--------|------|----------|------------|---------|------|
| B0 | ✓ Huber | ✓ | ✓ | ✓ | 完整损失 = E1 |
| B1 | ✓ Huber | ✗ | ✓ | ✓ | 去掉 Endpoint 损失 |
| B2 | ✓ Huber | ✓ | ✗ | ✓ | 去掉 Smoothness 损失 |
| B3 | ✓ Huber | ✓ | ✓ | ✗ | 去掉 Physics 损失 |
| B4 | ✓ L1 | ✓ | ✓ | ✓ | 替换基础损失为 L1 |
| B5 | ✓ MSE | ✓ | ✓ | ✓ | 替换基础损失为 MSE |
| B6 | ✓ Huber | ✗ | ✗ | ✗ | 仅基础损失（最小配置）|

#### C. LoRA参数消融（固定 QwenGR00T + FlowMatching + 全部损失）

| 消融ID | LoRA rank | LoRA alpha | 说明 |
|--------|-----------|------------|------|
| C0 | 8 | 16 | 默认配置 = E1 |
| C1 | 4 | 8 | 更小 rank |
| C2 | 16 | 32 | 更大 rank |
| C3 | 32 | 64 | 最大 rank |

#### D. 训练策略消融

| 消融ID | 训练模式 | 冻结VLM | 说明 |
|--------|----------|---------|------|
| D0 | LoRA | 否 | 默认 = E1 |
| D1 | SFT全参 | 否 | 全参微调 = E3 |
| D2 | LoRA | 是(冻结VLM) | 仅训练动作头 |

### 3.3 消融实验优先级

```
优先级 1（必做）：A1, A2, B0, B6         → 动作头对比 + 损失函数最小vs完整
优先级 2（重要）：B1, B2, B3, D2          → 单项损失消融 + 冻结VLM
优先级 3（可选）：B4, B5, C1, C2, C3, D1  → 损失类型 + LoRA参数 + SFT
```

---

## 4. 训练启动入口与自动化脚本

### 4.1 当前训练入口说明

**启动脚本**: `starVLA/training/train_uav_vla.py`

```
执行流程：
┌──────────────────────┐
│  argparse 解析参数     │  --config_yaml + CLI覆盖
├──────────────────────┤
│  OmegaConf 加载YAML   │  支持 dotlist 合并
├──────────────────────┤
│  setup_directories()  │  创建输出目录
├──────────────────────┤
│  build_model()        │  build_framework(cfg) 根据 framework.name
├──────────────────────┤
│  prepare_data()       │  HF流式数据集 / 本地UAV数据集
├──────────────────────┤
│  setup_optimizer()    │  AdamW + cosine_with_min_lr
├──────────────────────┤
│  UAVVLATrainer()      │  初始化 LossManager + Metrics
├──────────────────────┤
│  trainer.train()      │  训练循环（eval + checkpoint + WandB）
└──────────────────────┘
```

**配置驱动方式**：

```bash
# 方式1：纯YAML配置
python -m starVLA.training.train_uav_vla \
    --config_yaml starVLA/config/training/uav_vla_hf.yaml

# 方式2：YAML + CLI参数覆盖（dotlist格式）
python -m starVLA.training.train_uav_vla \
    --config_yaml starVLA/config/training/uav_vla_hf.yaml \
    run_id=my_experiment \
    framework.name=QwenOFT \
    trainer.max_train_steps=3000 \
    loss.enable_physics=false
```

**日志记录**：
- **JSONL**：`outputs/{run_root_dir}/{run_id}/training_log.jsonl` — 每N步记录所有指标
- **WandB**：实时上传到 wandb 项目
- **检查点**：`outputs/{run_root_dir}/{run_id}/checkpoints/step_XXX/` + `best_model/`
- **最终模型**：`outputs/{run_root_dir}/{run_id}/final_model/`

### 4.2 全自动消融实验脚本

以下脚本实现**循环执行、异常捕获、结果汇总**：

**脚本**: `scripts/run_all_experiments.py`

```python
# 使用方式
python scripts/run_all_experiments.py \
    --config experiments.yaml \
    --base_config starVLA/config/training/uav_vla_hf.yaml \
    --gpu 0 \
    --priority 1        # 仅运行优先级1的实验
    --skip_completed     # 跳过已完成的实验
```

**核心功能**：

| 功能 | 实现方式 |
|------|----------|
| **配置驱动** | 从 `experiments.yaml` 读取所有实验定义，每个实验指定 CLI 覆盖参数 |
| **循环执行** | 遍历实验列表，逐个启动 `train_uav_vla.py` 子进程 |
| **日志隔离** | 每个实验自动创建独立目录：`outputs/ablation/{exp_id}/` |
| **OOM处理** | 捕获 `RuntimeError: CUDA out of memory`，记录错误并跳到下一组实验 |
| **结果汇总** | 运行结束后自动读取所有 `training_log.jsonl`，合并生成 `results_summary.csv` |
| **断点续传** | `--skip_completed` 检测已有 `best_info.json`，跳过已完成的实验 |

**实验配置文件**: `starVLA/config/training/experiments.yaml`

```yaml
# experiments.yaml 结构示例
experiments:
  - id: E1_GR00T_LoRA
    priority: 1
    base_config: starVLA/config/training/uav_vla_hf.yaml
    overrides:
      run_id: E1_GR00T_LoRA
      framework.name: QwenGR00T

  - id: B1_no_endpoint
    priority: 2
    base_config: starVLA/config/training/uav_vla_hf.yaml
    overrides:
      run_id: B1_no_endpoint
      loss.enable_endpoint: false

  - id: B6_base_only
    priority: 1
    base_config: starVLA/config/training/uav_vla_hf.yaml
    overrides:
      run_id: B6_base_only
      loss.enable_endpoint: false
      loss.enable_smoothness: false
      loss.enable_physics: false
```

**执行流程**：

```
┌──────────────────────────────────────────────────┐
│  1. 加载 experiments.yaml                         │
│  2. 按 priority 筛选 & 排序                        │
│  3. FOR each experiment:                          │
│     ├── 检查是否已完成 (--skip_completed)           │
│     ├── 构建 CLI 命令: python -m ... + overrides   │
│     ├── TRY: subprocess.run(cmd, timeout=3h)      │
│     │   ├── 成功 → 记录 best_info.json 到汇总表    │
│     │   └── 失败 → 检查是否 OOM                    │
│     │       ├── OOM → 记录错误, 清理GPU缓存, 继续  │
│     │       └── 其他 → 记录错误, 继续               │
│     └── 记录耗时到 experiment_log.csv              │
│  4. 汇总所有结果到 results_summary.csv             │
│  5. 调用 generate_latex_tables.py                 │
│  6. 调用 plot_ablation_charts.py                  │
└──────────────────────────────────────────────────┘
```

### 4.3 结果分析脚本

**LaTeX表格生成**: `scripts/generate_latex_tables.py`
- 读取所有实验的 `best_info.json` 和 `training_log.jsonl`
- 生成主实验对比表（E1-E4）
- 生成消融实验对比表（B0-B6, C0-C3, D0-D2）
- 输出符合论文发表标准的 LaTeX 格式

**消融柱状图**: `scripts/plot_ablation_charts.py`
- 以完整模型（B0）为基准
- 绘制去掉各组件后 NDTW 的下降幅度
- 输出高分辨率 PDF/PNG 文件

---

## 5. 当前实验结果与分析

### 5.1 GR00T 基线 v3（已完成 — 5000/5000 步）

**最佳检查点**: 第 200 步，NDTW = 0.7628

#### 完整评估历史

| 步数 | NDTW | DTW | ATE | FDE | 训练损失 |
|-----:|-----:|----:|----:|----:|---------:|
| 100 | 0.4836 | 22.29 | 4.458 | 4.670 | 1.347 |
| 200 | **0.7628** | **8.20** | **1.640** | **1.763** | 0.642 |
| 300 | 0.3132 | 35.45 | 7.091 | 6.856 | 0.749 |
| 400 | 0.4242 | 25.80 | 5.159 | 5.059 | 0.768 |
| 500 | 0.6788 | 11.81 | 2.361 | 2.362 | 0.670 |
| 600 | 0.2820 | 38.06 | 7.612 | 7.647 | 0.566 |
| 700 | 0.7166 | 10.21 | 2.043 | 2.146 | 0.958 |
| 800 | 0.3601 | 30.88 | 6.177 | 5.903 | 0.906 |
| 900 | 0.4159 | 26.37 | 5.274 | 5.566 | 0.568 |
| 1000 | 0.3900 | 28.30 | 5.659 | 5.611 | 0.545 |
| 1500 | 0.4738 | 22.48 | 4.497 | 4.280 | 1.390 |
| 2000 | 0.5293 | 19.15 | 3.831 | 4.046 | 1.832 |
| 2500 | 0.2026 | 47.97 | 9.594 | 9.433 | 0.724 |
| 2800 | **0.7252** | **9.69** | **1.938** | **1.952** | 0.680 |
| 3000 | 0.5278 | 19.62 | 3.925 | 3.744 | 0.758 |
| 3500 | 0.4656 | 23.06 | 4.612 | 4.674 | 2.857 |
| 3900 | 0.7366 | 9.30 | 1.861 | 1.819 | 2.947 |
| 4000 | 0.7110 | 10.48 | 2.097 | 2.079 | 1.197 |
| 4500 | 0.5807 | 16.71 | 3.341 | 3.600 | 1.538 |
| 5000 | 0.5514 | 18.32 | 3.665 | 3.899 | 1.379 |

#### 汇总统计

| 指标 | 最佳值 | 均值 | 标准差 | 最差值 | 末10次均值 |
|------|--------|------|--------|--------|-----------|
| NDTW | 0.7628 (步200) | 0.5182 | 0.1478 | 0.1929 | 0.5636 |
| DTW | 8.20 (步200) | 21.45 | 10.06 | 49.56 | 17.14 |
| ATE | 1.640 (步200) | 4.289 | 2.012 | 9.912 | 3.528 |
| FDE | 1.763 (步200) | 4.322 | 2.032 | 9.956 | 3.598 |

### 5.2 OFT v1（已完成 — 5000/5000 步）

**最佳检查点**: 第 2700 步，NDTW = 0.7014

#### 完整评估历史

| 步数 | NDTW | DTW | ATE | FDE | 训练损失 |
|-----:|-----:|----:|----:|----:|---------:|
| 100 | 0.4484 | 25.71 | 5.143 | 5.299 | 0.597 |
| 200 | 0.3766 | 29.51 | 5.903 | 5.940 | 0.182 |
| 300 | 0.2984 | 36.37 | 7.275 | 7.311 | 0.187 |
| 400 | 0.4210 | 26.33 | 5.266 | 5.226 | 0.232 |
| 500 | 0.3733 | 29.89 | 5.979 | 6.050 | 0.165 |
| 600 | 0.2196 | 45.70 | 9.140 | 9.167 | 0.107 |
| 700 | 0.2993 | 37.44 | 7.488 | 7.423 | 0.191 |
| 800 | 0.3476 | 31.74 | 6.349 | 6.365 | 1.428 |
| 900 | 0.4161 | 26.55 | 5.311 | 5.260 | 1.331 |
| 1000 | 0.4017 | 27.49 | 5.498 | 5.519 | 0.967 |
| 1100 | 0.6541 | 13.85 | 2.771 | 2.692 | 1.166 |
| 1200 | 0.4962 | 21.20 | 4.240 | 4.269 | 0.646 |
| 1300 | 0.4959 | 21.16 | 4.233 | 4.255 | 0.321 |
| 1400 | 0.6775 | 12.55 | 2.511 | 2.579 | 0.271 |
| 1500 | 0.6515 | 13.10 | 2.619 | 2.614 | 0.523 |
| 1600 | 0.4621 | 23.25 | 4.651 | 4.665 | 0.867 |
| 1700 | 0.5592 | 18.50 | 3.701 | 3.794 | 0.426 |
| 1800 | 0.5944 | 16.24 | 3.249 | 3.319 | 0.315 |
| 1900 | 0.6056 | 16.54 | 3.307 | 3.417 | 0.779 |
| 2000 | 0.3589 | 32.73 | 6.546 | 6.687 | 0.743 |
| 2100 | 0.3539 | 33.39 | 6.677 | 6.825 | 0.343 |
| 2200 | 0.2300 | 46.23 | 9.246 | 9.391 | 0.960 |
| 2300 | 0.2474 | 43.80 | 8.759 | 8.896 | 1.109 |
| 2400 | 0.3371 | 34.86 | 6.971 | 7.120 | 1.031 |
| 2500 | 0.3325 | 34.27 | 6.853 | 6.965 | 1.173 |
| 2600 | 0.5841 | 16.39 | 3.277 | 3.306 | 0.680 |
| 2700 | **0.7014** | **11.03** | **2.205** | **2.206** | 0.788 |
| 2800 | 0.4072 | 27.04 | 5.408 | 5.418 | 0.456 |
| 2900 | 0.5074 | 20.46 | 4.092 | 4.068 | 0.521 |
| 3000 | 0.4874 | 22.12 | 4.425 | 4.489 | 0.529 |
| 3200 | 0.5240 | 19.68 | 3.936 | 3.887 | 0.817 |
| 3300 | 0.4309 | 25.30 | 5.060 | 5.054 | 1.307 |
| 3400 | 0.5537 | 17.91 | 3.581 | 3.602 | 1.074 |
| 3500 | 0.5674 | 17.31 | 3.463 | 3.501 | 0.474 |
| 3600 | 0.6500 | 13.18 | 2.636 | 2.652 | 0.812 |
| 3700 | 0.5518 | 18.13 | 3.627 | 3.665 | 0.561 |
| 3800 | 0.5057 | 20.66 | 4.133 | 4.164 | 0.483 |
| 3900 | 0.6025 | 15.44 | 3.089 | 3.115 | 0.312 |
| 4000 | 0.6209 | 14.52 | 2.904 | 2.922 | 0.690 |
| 4100 | 0.6160 | 14.78 | 2.956 | 2.980 | 0.649 |
| 4200 | 0.5766 | 16.94 | 3.387 | 3.436 | 0.403 |
| 4300 | 0.5766 | 16.93 | 3.386 | 3.435 | 0.493 |
| 4400 | 0.5733 | 17.16 | 3.431 | 3.485 | 1.047 |
| 4500 | 0.6124 | 15.45 | 3.090 | 3.160 | 0.731 |
| 4600 | 0.6040 | 16.12 | 3.225 | 3.311 | 1.204 |
| 4700 | 0.6005 | 16.53 | 3.305 | 3.403 | 0.939 |
| 4800 | 0.6074 | 16.38 | 3.276 | 3.383 | 0.435 |
| 4900 | 0.5958 | 17.12 | 3.423 | 3.538 | 0.467 |
| 5000 | 0.6062 | 16.76 | 3.351 | 3.472 | 0.301 |

#### 汇总统计

| 指标 | 最佳值 | 均值 | 标准差 | 最差值 | 末10次均值 |
|------|--------|------|--------|--------|-----------|
| NDTW | 0.7014 (步2700) | 0.4949 | 0.1275 | 0.2196 | 0.5969 |
| DTW | 11.03 (步2700) | 22.41 | 8.72 | 46.23 | 16.42 |
| ATE | 2.205 (步2700) | 4.483 | 1.744 | 9.246 | 3.283 |
| FDE | 2.206 (步2700) | 4.536 | 1.762 | 9.391 | 3.360 |

### 5.3 逐步对比分析

#### GR00T vs OFT 同步对比（前1600步共有数据）

| 步数 | GR00T NDTW | OFT NDTW | 胜者 |
|-----:|----------:|----------:|------|
| 100 | 0.4836 | 0.4484 | GR00T |
| 200 | **0.7628** | 0.3766 | GR00T |
| 500 | **0.6788** | 0.3733 | GR00T |
| 700 | **0.7166** | 0.2993 | GR00T |
| 1000 | 0.3900 | 0.4017 | OFT |
| 1100 | 0.5443 | **0.6541** | OFT |
| 1400 | 0.2248 | **0.6775** | OFT |
| 1500 | 0.4738 | **0.6515** | OFT |

**关键发现**：
- **GR00T** 前期（<1000步）表现更优，峰值 NDTW=0.76 出现在极早期（步200）
- **OFT** 存在模式崩塌期（步0-800），之后逐步恢复并在步1000后反超
- GR00T 的随机推理导致评估方差极大（标准差 0.148 vs OFT 的 0.128）

#### 全程对比（5000步均已完成）

| 指标 | GR00T | OFT | 胜者 |
|------|-------|-----|------|
| 最佳 NDTW ↑ | **0.7628** | 0.7014 | GR00T (+8.8%) |
| 均值 NDTW ↑ | 0.5182 | 0.4949 | GR00T (+4.7%) |
| 末10次均值 ↑ | 0.5636 | **0.5969** | OFT (+5.9%) |
| NDTW 标准差 ↓ | 0.1478 | **0.1275** | OFT (更稳定) |
| 最佳 ATE ↓ | **1.640** | 2.205 | GR00T (-25.6%) |
| 最佳 FDE ↓ | **1.763** | 2.206 | GR00T (-20.1%) |
| 推理方式 | 随机（不确定） | **确定性** | OFT |
| 训练损失稳定性 | 大幅波动 | **相对平稳** | OFT |

### 5.4 训练动态分析

#### GR00T（流匹配）

- **损失轨迹**：训练损失从 ~1.3 下降到 ~0.5，但在步1500后出现周期性大幅波动（5-18倍），这是流匹配训练中不同噪声水平导致的特征行为
- **NDTW 双峰分布**：评估结果呈双峰分布——要么成功（NDTW > 0.65），要么失败（NDTW < 0.35），中间值较少
- **后期不稳定**：步3000-5000的训练损失均值从 ~0.7 上升到 ~2.3，表明可能过拟合或学习率调度问题

#### OFT（MLP 回归）

- **模式崩塌期**（步0-800）：MLP 学习输出"平均轨迹"以最小化 L1 损失，但 NDTW 反而下降（0.45→0.22），这是确定性回归头的已知问题
- **恢复期**（步800-1400）：LoRA 适配后的 VLM 特征逐渐具有判别性，NDTW 从 0.40 跳跃到 0.65+
- **稳定期**（步1400-5000）：NDTW 在 0.50-0.70 之间波动，末期稳定在 ~0.60
- **后期退化**（步4300+）：训练损失开始上升，可能是学习率过低导致训练不稳定

---

## 6. LaTeX 论文表格

### 6.1 主实验对比表

```latex
\begin{table}[htbp]
\centering
\caption{Main Experiment Results: Action Head Architecture Comparison}
\label{tab:main_results}
\begin{tabular}{lcccccc}
\toprule
\textbf{Method} & \textbf{Action Head} & \textbf{NDTW}$\uparrow$ & \textbf{DTW}$\downarrow$ & \textbf{ATE}$\downarrow$ & \textbf{FDE}$\downarrow$ & \textbf{Inference} \\
\midrule
QwenGR00T (E1) & FlowMatching & \textbf{0.7628} & \textbf{8.20} & \textbf{1.640} & \textbf{1.763} & Stochastic \\
QwenOFT (E2)   & MLP L1       & 0.7014          & 11.03          & 2.205          & 2.206          & Deterministic \\
\bottomrule
\end{tabular}
\vspace{2mm}
\footnotesize{Both models use Qwen2.5-VL-3B backbone with LoRA (r=8, $\alpha$=16). \\
Best values reported from 5000 training steps with evaluation every 100 steps.}
\end{table}
```

### 6.2 训练稳定性对比表

```latex
\begin{table}[htbp]
\centering
\caption{Training Stability Comparison}
\label{tab:stability}
\begin{tabular}{lccccc}
\toprule
\textbf{Method} & \textbf{NDTW Mean} & \textbf{NDTW Std}$\downarrow$ & \textbf{NDTW Range} & \textbf{Last-10 Avg}$\uparrow$ & \textbf{Best Step} \\
\midrule
QwenGR00T & 0.5182 & 0.1478 & 0.57 & 0.5636 & 200 \\
QwenOFT   & 0.4949 & \textbf{0.1275} & \textbf{0.48} & \textbf{0.5969} & 2700 \\
\bottomrule
\end{tabular}
\end{table}
```

### 6.3 消融实验表格模板

```latex
\begin{table}[htbp]
\centering
\caption{Loss Function Ablation Study (QwenGR00T + LoRA)}
\label{tab:loss_ablation}
\begin{tabular}{lcccccc}
\toprule
\textbf{ID} & \textbf{Base} & \textbf{Endpoint} & \textbf{Smooth} & \textbf{Physics} & \textbf{NDTW}$\uparrow$ & \textbf{$\Delta$NDTW} \\
\midrule
B0 (Full)      & Huber & \cmark & \cmark & \cmark & 0.7628 & --- \\
B1 (-Endpoint) & Huber & \xmark & \cmark & \cmark & ---    & --- \\
B2 (-Smooth)   & Huber & \cmark & \xmark & \cmark & ---    & --- \\
B3 (-Physics)  & Huber & \cmark & \cmark & \xmark & ---    & --- \\
B6 (Base only) & Huber & \xmark & \xmark & \xmark & ---    & --- \\
\midrule
B4 (L1 base)   & L1    & \cmark & \cmark & \cmark & ---    & --- \\
B5 (MSE base)  & MSE   & \cmark & \cmark & \cmark & ---    & --- \\
\bottomrule
\end{tabular}
\vspace{2mm}
\footnotesize{$\Delta$NDTW = NDTW$_\text{ablated}$ - NDTW$_\text{B0}$. Negative values indicate performance drop.}
\end{table>
```

---

## 7. 结论与下一步计划

### 7.1 当前结论

1. **GR00T（流匹配）** 达到最高峰值 NDTW（0.76），但评估方差极大。随机推理使其在部署时不够可靠，除非进行多次推理取平均。

2. **OFT（MLP回归）** 峰值较低（NDTW=0.70），但末期表现更稳定（末10次均值 0.60 vs GR00T 的 0.56），确定性推理对实时 UAV 控制更有优势。

3. **训练效率**：OFT 使用 batch_size=2（vs GR00T 的 1），单位时间处理更多数据。但 OFT 存在明显的模式崩塌期（步0-800），需要更长的预热。

4. **最佳单次评估**：GR00T 步200 (NDTW=0.7628, ATE=1.64m, FDE=1.76m)
5. **最佳稳定表现**：OFT 步2600-2700 (NDTW=0.58-0.70, ATE=2.2-3.3m)

### 7.2 局限性

- **小数据集**：AmurBear/uav-flow3 流式数据集，训练样本仅 5000
- **单一种子**：仅使用 seed=42，结果可能不具代表性
- **小验证集**：最多 50 个评估批次，引入较高评估噪声
- **无测试集**：所有评估在验证集上进行，无独立测试集
- **消融实验未完成**：损失函数消融、LoRA参数消融、训练策略消融均待执行

### 7.3 下一步计划

```
优先级 1（立即执行）：
  □ 运行消融实验 B0, B6  → 验证完整损失 vs 仅基础损失的差异
  □ 运行消融实验 D2      → 冻结VLM，仅训练动作头
  □ 多次推理取平均       → GR00T 进行 5-10 次随机采样后取平均

优先级 2（本周内）：
  □ 运行消融实验 B1-B3   → 单项损失消融
  □ 增大验证集           → 从 50 批次增加到 200 批次
  □ 学习率调查           → GR00T 后期不稳定可能需要更低的 min_lr

优先级 3（论文前）：
  □ 运行消融实验 B4, B5   → 基础损失类型对比
  □ 运行消融实验 C1-C3    → LoRA rank 敏感性
  □ 运行 SFT 实验 E3, E4  → LoRA vs 全参微调
  □ 多种子实验            → 至少 3 个不同种子
```

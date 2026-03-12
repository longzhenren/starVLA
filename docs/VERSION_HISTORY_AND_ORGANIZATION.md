# starVLA/UAV-VLA 代码版本历史与整理方案

> **创建时间**: 2026-03-06
> **目的**: 梳理项目从上游 StarVLA 框架到 UAV-VLA 定制化开发的全部版本脉络，以及散落在各处的代码副本和文档的对应关系

---

## 目录

1. [版本总览](#1-版本总览)
2. [版本详细说明](#2-版本详细说明)
3. [代码副本与快照分析](#3-代码副本与快照分析)
4. [文档清单与问题](#4-文档清单与问题)
5. [配置文件版本对应关系](#5-配置文件版本对应关系)
6. [整理建议方案](#6-整理建议方案)

---

## 1. 版本总览

项目经历了 **8 个主要版本阶段**，时间跨度从 2025-10 到 2026-03：

| 版本 | 时间范围 | 代号 | 核心变更 | 关键标志 |
|------|----------|------|----------|----------|
| **V0** | 2025-10 ~ 2026-01-21 | 上游 StarVLA | 原始开源框架 | 文件时间戳 `2026-01-07 15:34` |
| **V1** | 2026-01-22 ~ 2026-01-26 | UAV-VLA 初始化 | 首次 UAV 定制 | 3 个本地 git commit |
| **V2** | 2026-02-11 ~ 2026-02-12 | HF 集成 & 核心训练 | HuggingFace 数据集 + LoRA + Memory | `hf_uav_dataset.py` 出现 |
| **V3** | 2026-02-13 ~ 2026-02-14 | Loss 搜索 & 实验框架 | 24 组 Loss 搜索 + 实验矩阵 | `experiments.yaml` 出现 |
| **V4** | 2026-02-15 ~ 2026-02-16 | 8 小时流水线 & Delta | Delta 增量 + Phase 1-5 | `delta_*.yaml` 系列出现 |
| **V5** | 2026-02-17 ~ 2026-02-18 | 集群迁移 & 24 实验矩阵 | 坐标系修复 + 24 实验 | `cluster_migration/` 出现 |
| **V6** | 2026-02-19 ~ 2026-02-20 | V2 架构（History Actions） | 历史动作 + 时序积分 | `eval_system/starVLA-4B/` |
| **V7** | 2026-02-23 ~ 2026-03-03 | 评估系统生产化 | 并行评估 + 统计 | `eval_system/` 活跃开发 |

### 版本时间线图

```
2025-10                2026-01-07  01-22  01-26  02-11  02-13  02-15  02-17  02-19  02-23  03-03
  │                        │        │      │      │      │      │      │      │      │      │
  ├── V0: 上游StarVLA ─────┤        │      │      │      │      │      │      │      │      │
  │                                 ├─ V1 ─┤      │      │      │      │      │      │      │
  │                                               ├─ V2 ─┤      │      │      │      │      │
  │                                                      ├─ V3 ─┤      │      │      │      │
  │                                                             ├─ V4 ─┤      │      │      │
  │                                                                    ├─ V5 ─┤      │      │
  │                                                                           ├─ V6 ─┤      │
  │                                                                                  ├─ V7 ─┤
  │
  └── 快照: cluster_migration (V5时刻)
           cluster_migration_v2 (V5时刻)
           archive_eval (V6时刻)
           eval_system_backup (V7早期)
           eval_system/starVLA-4B (V6-V7, 独立演化)
```

---

## 2. 版本详细说明

### V0: 上游 StarVLA 框架 (2025-10 ~ 2026-01-21)

**来源**: GitHub `starVLA/starVLA` 仓库

**Git 提交记录** (50 条，由远及近)：
- `2025-10-25`: LIBERO 基准 + 检查点
- `2025-11-12`: Florence-2 小型 VLM 支持
- `2025-12-09`: train_vlm / train_vla / cotrain_vlm 三合一训练
- `2025-12-13`: LeRobot v3.0 数据集格式支持
- `2025-12-19`: VLA-Adapter, RoboCasa, Behavior-1K, RoboTwin 基准
- `2025-12-25`: RoboCasa 评估，Qwen3OFT 结果
- `2026-01-07`: WeChat 群二维码更新, RoboTwin 2.0 结果
- `2026-01-14`: 多进程数据集加载修复
- `2026-01-16`: release 1.2 更新
- `2026-01-20`: Beta 分布时间采样修复
- `2026-01-21`: Cosmos2 VLM 支持

**核心文件**（修改时间 `2026-01-07 15:34`，即 git clone 时间）：
- `starVLA/training/train_starvla.py` — 原始 VLA 训练器
- `starVLA/training/train_starvla_cotrain.py` — VLM 联合训练
- `starVLA/training/train_starvlm.py` — VLM 单独训练
- `starVLA/model/framework/` — QwenFast, QwenPI, QwenDual, QwenAdapter, M1, base_framework
- `starVLA/model/modules/vlm/QWen3.py`, `Florence2.py`
- `starVLA/model/modules/action_model/` — fast, MLP, LayerwiseFM, DiT, VLA_Adapter
- `starVLA/dataloader/` — lerobot_datasets.py, vlm_datasets.py, gr00t_lerobot/
- `starVLA/config/training/starvla_*.yaml` (3个)
- `scripts/run_scripts/` — LeRobot 训练脚本 (5个)
- `examples/` — LIBERO, SimplerEnv, Behavior, Robotwin, Robocasa, CoTrainVLM

**对应文档**：
- `README.md` — 项目主 README（上游 StarVLA 介绍）

---

### V1: UAV-VLA 初始化 (2026-01-22 ~ 2026-01-26)

**Git 提交** (3 条本地提交，未推送)：
- `5f15c0d` (2026-01-26 14:27): Add UAV-VLA Hydra configuration system and training utilities
- `eb7a698` (2026-01-26 14:36): Add environment setup script with model download support
- `dae453a` (2026-01-26 14:49): Add Qwen3-VL pretrained checkpoint support for fine-tuning

**新增模块**：

| 目录/文件 | 修改时间 | 说明 |
|-----------|----------|------|
| `starVLA/dataloader/uav/instruction_loader.py` | 01-22 19:15 | JSON 指令加载器 |
| `starVLA/dataloader/uav_datasets.py` | 01-22 20:12 | UAV 数据集入口 |
| `starVLA/losses/rmse.py` | 01-22 19:19 | RMSE 损失 |
| `starVLA/metrics/__init__.py` | 01-22 19:20 | 指标模块初始化 |
| `starVLA/utils/visualization.py` | 01-22 20:23 | 轨迹可视化 |
| `starVLA/utils/checkpoint_manager.py` | 01-22 20:24 | 检查点管理 |
| `starVLA/config/data/uav_p.yaml` | 01-26 14:13 | P 模式 (3D) |
| `starVLA/config/data/uav_pv.yaml` | 01-26 14:13 | PV 模式 (6D) |
| `starVLA/config/data/uav_pva.yaml` | 01-26 14:13 | PVA 模式 (9D) |
| `starVLA/config/loss/` (3 个) | 01-26 14:26 | balanced, minimal, physics_heavy |
| `starVLA/config/metrics/default.yaml` | 01-26 14:14 | 评价指标配置 |
| `starVLA/config/model/` (4 个) | 01-26 14:13~48 | gr00t, oft, qwen3_gr00t, qwen3_oft |
| `starVLA/config/uav_vla_hydra.yaml` | 01-26 | Hydra 主配置 |
| `starVLA/config/training/uav_vla.yaml` | 01-22 20:10 | 基础 UAV-VLA 训练配置 |
| `starVLA/training/checkpoint_loader.py` | 01-26 14:49 | 检查点加载器 |
| `scripts/setup_env.sh`, `run_uav_vla.sh`, `finetune_from_pretrained.sh` | 01-26 | 环境和训练脚本 |

**对应文档**：
- `CLAUDE.md` — 创建于 01-22，项目审计日志
- `docs/CONFIG_OPTIONS.md` — 01-26, 配置选项参考
- `docs/remote_setup_guide.md` — 01-26, 远程设置指南

---

### V2: HF 集成 & 核心训练 (2026-02-11 ~ 2026-02-12)

**核心变更**: 从本地 CSV 数据加载转向 HuggingFace 数据集 + 完整训练管线

| 文件 | 修改时间 | 说明 |
|------|----------|------|
| `starVLA/dataloader/hf_uav_dataset.py` | 02-11~18 (持续更新) | HF 数据集加载器（V1） |
| `starVLA/dataloader/hf_uav_dataset_memory.py` | 02-12 02:21 | Memory-Context 变体 |
| `starVLA/dataloader/uav/__init__.py` | 02-11 23:21 | UAV 模块初始化 |
| `starVLA/losses/__init__.py` | 02-11 23:21 | Loss 模块初始化 |
| `starVLA/training/train_uav_vla.py` | 02-11~17 (持续更新) | UAV-VLA 训练器 |
| `starVLA/training/lora_utils.py` | 02-11~13 | LoRA 集成工具 |
| `starVLA/model/framework/QwenOFT.py` | 02-12 21:35 | OFT 框架修改 |
| `starVLA/model/framework/QwenGR00TMemory.py` | 02-12 02:22 | Memory-Context 框架 |
| `starVLA/config/training/uav_vla_hf.yaml` | 02-12 13:16 | HF 数据集训练配置 |
| `starVLA/config/training/uav_vla_oft.yaml` | 02-12 21:35 | OFT 训练配置 |
| `starVLA/config/training/uav_vla_memory.yaml` | 02-12 02:21 | Memory 训练配置 |

**对应文档**：
- `docs/EXPERIMENT_ANALYSIS.md` — 02-12, 实验分析报告
- `docs/EXPERIMENT_COMPARISON.md` — 02-12, Baseline vs Memory 对比
- `docs/EXPERIMENT_PLAN_CN.md` — 02-12~13, 中文实验方案
- `docs/TRAINING_SETUP.md` — 02-11, 训练环境设置

---

### V3: Loss 搜索 & 实验框架 (2026-02-13 ~ 2026-02-14)

**核心变更**: 损失函数模块完善 + 24 组 Loss 搜索 + 实验矩阵设计

| 文件 | 修改时间 | 说明 |
|------|----------|------|
| `starVLA/losses/base_regression.py` | 02-13 13:35 | Huber/L1/MSE 损失 |
| `starVLA/losses/endpoint.py` | 02-13 13:35 | 终点损失 |
| `starVLA/losses/smoothness.py` | 02-13 13:35 | 平滑性 + Jerk 损失 |
| `starVLA/losses/physics_consistency.py` | 02-13 13:35 | 物理一致性损失 |
| `starVLA/losses/directional_intent.py` | 02-13 13:35 | 方向意图损失 |
| `starVLA/losses/loss_manager.py` | 02-13 13:35 | Loss 管理器 |
| `starVLA/dataloader/uav/local_frame.py` | 02-13 13:35 | 局部坐标系变换 |
| `starVLA/model/modules/action_model/GR00T_ActionHeader.py` | 02-13 13:36 | FlowMatching 动作头 |
| `starVLA/metrics/trajectory_metrics.py` | 02-13 23:04 | DTW/NDTW/ATE/FDE |
| `starVLA/config/training/experiments.yaml` | 02-13 07:00 | 实验矩阵 (E1-E4, B1-B6) |
| `starVLA/config/training/uav_vla_fulldata.yaml` | 02-14 09:44 | 全量数据训练配置 |

**脚本**：
- `scripts/depth_ablation.py` (02-13) — RGB vs RGB+Depth 消融
- `scripts/generate_latex_tables.py` (02-13) — LaTeX 表格生成
- `scripts/run_all_experiments.py` (02-13) — 消融实验执行
- `scripts/check_experiment_status.py` (02-14) — 实验状态检查

**对应文档**：
- `docs/tables/hp_search_summary.md` — 超参搜索汇总表

---

### V4: 8 小时流水线 & Delta 增量 (2026-02-15 ~ 2026-02-16)

**核心变更**: Delta 增量表示 + 8 小时自动实验流水线 + Phase 1-5 执行

| 文件 | 修改时间 | 说明 |
|------|----------|------|
| `starVLA/config/training/uav_vla_delta_baseline.yaml` | 02-15 16:52 | Delta 基线 |
| `starVLA/config/training/uav_vla_delta_pos.yaml` | 02-15 16:52 | 位置 Delta |
| `starVLA/config/training/uav_vla_delta_with_att.yaml` | 02-15 16:52 | Delta + 姿态 (12D) |
| `starVLA/config/training/uav_vla_delta_depth.yaml` | 02-15 21:58 | Delta + 深度 |
| `starVLA/config/training/hp_*.yaml` (5 个) | 02-15 22:24~23:25 | 超参搜索配置 |
| `starVLA/config/training/loss_*.yaml` (3 个) | 02-15 23:25 | Loss 权重实验 |
| `starVLA/config/training/ablation_*.yaml` (3 个) | 02-15~16 | 消融实验 |
| `starVLA/config/training/baseline_full_training.yaml` | 02-16 00:41 | 完整基线训练 |
| `starVLA/model/modules/depth_expert.py` | 02-16 12:27 | 深度专家模块 |
| `starVLA/model/modules/depth_expert_training.py` | 02-16 12:10 | 深度专家训练 |
| `starVLA/training/depth_expert_integration.py` | 02-16 13:14 | 深度专家集成 |

**脚本** (大量，按用途分组)：
- 8 小时流水线: `run_8hour_*.sh/py`, `run_remaining_*.py/sh`
- Phase 3-5: `phase3_*.py`, `phase4_*.py`, `phase5_*.py`
- 分析: `analyze_phase1_results.py`, `analyze_best_config.py`
- Mode B 评估: `run_mode_b_evaluation.sh`, `mode_b_closed_loop_eval.py`
- 论文更新: `update_paper_with_results.py`, `auto_update_paper.sh`

**对应文档**：
- `scripts/EVAL_ENVIRONMENT_SUMMARY.md` — Mode B 评估环境
- `scripts/TRAINING_EVAL_ALIGNMENT.md` — 训练-评估对齐
- `scripts/LOCKSTEP_EVAL_README.md` — Lockstep 评估说明
- `mode_b_verification/` — Mode B 验证结果

---

### V5: 集群迁移 & 24 实验矩阵 (2026-02-17 ~ 2026-02-18)

**核心变更**: 坐标系修复 + 24 实验矩阵设计 + 集群迁移包

| 文件 | 修改时间 | 说明 |
|------|----------|------|
| `starVLA/dataloader/uav/state_manager.py` | 02-17 00:33 | StateManager (PVA 组合) |
| `starVLA/dataloader/uav/uav_dataset.py` | 02-18 16:40 | UAV 数据集 |
| `starVLA/training/train_uav_vla_hydra.py` | 02-18 16:23 | Hydra 训练器 |
| `starVLA/model/framework/QwenGR00T.py` | 02-17 03:07 | GR00T 框架修改 |
| `starVLA/model/framework/__init__.py` | 02-17 01:48 | 框架注册表 |
| `starVLA/model/modules/vlm/QWen2_5.py` | 02-17 05:41 | Qwen2.5 VLM |
| `starVLA/model/modules/vlm/__init__.py` | 02-17 01:07 | VLM 注册表 |
| `starVLA/evaluation/` (全部) | 02-15~17 | 评估系统模块 |
| `starVLA/config/data/uav_pw.yaml` | 02-18 16:33 | PW 模式 (6D) |
| `starVLA/config/data/uav_pwva.yaml` | 02-18 15:21 | PWVA 模式 (12D) |
| `starVLA/config/model/gr00t.yaml` | 02-18 15:39 | GR00T 模型配置更新 |
| `starVLA/config/training/fulldata_pw_10k.yaml` | 02-18 15:17 | PW 全量训练 |
| `starVLA/config/training/fulldata_pwva_10k.yaml` | 02-18 15:17 | PWVA 全量训练 |
| `starVLA/config/training/experiment_matrix_2026/` (24 个) | 02-18 22:30 | 24 实验矩阵 |

**快照产物**：
- `cluster_migration/` — 02-18 22:05, 5 个实验脚本
- `cluster_migration_v2_20260218_223417/` — 02-18 22:34, 24 实验完整包

**对应文档**：
- `DEPLOYMENT_README.md` — 集群部署指南
- `docs/EXPERIMENT_MATRIX_2026_SUMMARY.md` — 24 实验矩阵总结
- `starVLA/config/training/experiment_matrix_2026/README.md` — 实验矩阵配置说明
- `docs/archive_old_experiments/README.md` — 旧实验归档

---

### V6: V2 架构 — History Actions (2026-02-19 ~ 2026-02-20)

**开发位置**: 主要在 `eval_system/starVLA-4B/` 目录中独立演化

**核心变更**:

| 变更点 | V1 | V2 |
|--------|----|----|
| Horizon | 10 帧 | 16 帧 (+60%) |
| 历史窗口 | 无 | K=4 帧 |
| 尾部填充 | 丢弃 | Padding + Mask |
| 全局归一化 | 无 | vel/acc 归一化 |
| 推理模式 | 无状态 | 有状态 + 时序积分 |

**新增文件** (位于 `eval_system/starVLA-4B/`)：
- `starVLA/dataloader/hf_uav_dataset_v2.py` — V2 数据加载器
- `starVLA/inference/stateful_predictor.py` — 有状态推理
- `starVLA/model/adapters/history_actions_adapter.py` — 历史动作适配器
- `docs/UAV_VLA_V2_README.md` — V2 完整文档
- `docs/V2_IMPLEMENTATION_SUMMARY.md` — V2 实现总结
- `docs/HISTORY_ACTIONS_MIGRATION_GUIDE.md` — V1→V2 迁移指南

**Bug 修复**：
- Tensor 序列化错误（eval 失败）
- 可训练权重保存（action_model 参数缺失）
- 内存泄漏（PIL Image 未释放、训练循环变量累积）

**对应文档** (在 `eval_system/starVLA-4B/` 内)：
- `CLAUDE.md` — 52KB, 独立的项目上下文（包含 V6 特有信息）
- `CHECKPOINT_EVALUATION_GUIDE.md` — 检查点评估指南
- `PAPER_ABSTRACT.md` — 论文摘要
- `OPENVLA_INTEGRATION_PLAN.md` / `OPENVLA_INTEGRATION_SUMMARY.md` — OpenVLA 集成
- `ABLATION_EXPERIMENTS_4B_PLAN.md` / `ABLATION_EXPERIMENTS_SUMMARY.md` — 4B 消融实验

---

### V7: 评估系统生产化 (2026-02-23 ~ 2026-03-03)

**开发位置**: `eval_system/` 根目录

| 文件 | 修改时间 | 说明 |
|------|----------|------|
| `eval_system/run_parallel_eval_save.py` | 03-03 20:13 | 并行评估（保存版） |
| `eval_system/run_parallel_eval.py` | 03-02 14:13 | 并行评估 |
| `eval_system/run_batch_eval.py` | 02-28 14:49 | 批量评估 |
| `eval_system/search.py` | 03-03 19:18 | 搜索/分析工具 |
| `eval_system/calc_stat.py` | 03-03 19:37 | 统计计算 |
| `eval_system/eval_json_gen.py` | 03-03 15:55 | 评估 JSON 生成 |
| `eval_system/json_check.py` | 03-03 15:39 | JSON 校验 |
| `eval_system/run_all_8_parallel_save.sh` | 03-02 14:27 | 8 实验并行保存 |
| `eval_system/run_all_8_parallel.sh` | 02-28 18:31 | 8 实验并行 |
| `eval_system/run_all_8_exps.sh` | 02-28 14:59 | 8 实验串行 |

**快照/备份**：
- `archive_eval/eval_system_mock_20260223_214311/` — 02-23, Mock 评估系统
- `eval_system_backup_20260227/` — 02-27, 评估系统 V2 备份

---

## 3. 代码副本与快照分析

项目中存在 **6 个代码副本/快照**，以下是其状态和关系：

### 3.1 主代码库 (`starVLA/`)

**状态**: 活跃开发中
**版本**: V5 (2026-02-18 为最后大规模修改)
**特点**: 所有 V0-V5 的变更都在此目录

### 3.2 `cluster_migration/` — V5 快照 (简版)

| 属性 | 值 |
|------|-----|
| 创建时间 | 2026-02-18 22:05 |
| 大小 | 约 2.7 MB |
| 内容 | starVLA 代码 + 5 个实验脚本 (exp001-005) |
| 文档 | README, CLAUDE_CONTEXT, DEPLOYMENT_README, 传输指南 |
| 与主代码库差异 | V5 时刻的精简快照 |
| **建议**: | **归档到 `archive/` 或删除** |

### 3.3 `cluster_migration_v2_20260218_223417/` — V5 快照 (完整版)

| 属性 | 值 |
|------|-----|
| 创建时间 | 2026-02-18 22:34 |
| 内容 | starVLA 代码 + 完整 24 实验矩阵脚本 |
| 文档 | README (41KB), CLAUDE_CONTEXT, QUICKSTART, 传输指南 |
| 与前者差异 | 比 cluster_migration/ 多了 24 实验矩阵和 QUICKSTART |
| **建议**: | **归档到 `archive/` 或删除** |

### 3.4 `archive_eval/eval_system_mock_20260223_214311/` — V6 早期快照

| 属性 | 值 |
|------|-----|
| 创建时间 | 2026-02-23 |
| 内容 | Mock 评估系统 |
| **建议**: | **保留为 eval 开发历史参考** |

### 3.5 `eval_system_backup_20260227/` — V7 早期备份

| 属性 | 值 |
|------|-----|
| 创建时间 | 2026-02-27 23:21 |
| 内容 | 评估系统 V2 完整备份（main_evaluator, inference, physics, render） |
| 文档 | V2_SUMMARY, FINAL_STATUS_REPORT |
| **建议**: | **归档或删除（eval_system/ 已是最新版）** |

### 3.6 `eval_system/starVLA-4B/` — V6 独立分支

| 属性 | 值 |
|------|-----|
| 最后修改 | 2026-03-02 18:49 |
| 内容 | **完整的独立代码库**（52KB CLAUDE.md, 独立 training/model/dataloader/evaluation） |
| 特有功能 | V2 Architecture (history actions), OpenVLA 集成, 4B 消融实验 |
| 与主代码库关系 | **已显著分叉**，包含 V6 特有的大量修改 |
| **建议**: | **需要决定是否合并回主代码库或维持为独立分支** |

### 快照对比矩阵

| 特性 | 主代码库 | cluster_v1 | cluster_v2 | starVLA-4B | eval_backup |
|------|---------|------------|------------|------------|-------------|
| 基准版本 | V5 | V5 | V5 | V6+ | V7早期 |
| V2 DataLoader | ❌ | ❌ | ❌ | ✅ | ✅ |
| History Actions | ❌ | ❌ | ❌ | ✅ | 部分 |
| Stateful Inference | ❌ | ❌ | ❌ | ✅ | 部分 |
| OpenVLA 集成 | ❌ | ❌ | ❌ | ✅ | ❌ |
| 24 实验矩阵 | ✅ | 5 个 | ✅ | ✅ | ❌ |
| 并行评估 | ❌ | ❌ | ❌ | ❌ | ✅ |

---

## 4. 文档清单与问题

### 4.1 有效文档 (内容正确的 .md 文件)

#### 根目录
| 文件 | 版本 | 内容 |
|------|------|------|
| `CLAUDE.md` | V0-V5 | 项目主上下文日志 (~38KB) |
| `README.md` | V0 | 上游 StarVLA README + UAV-VLA 追加内容 |
| `DEPLOYMENT_README.md` | V5 | 集群部署指南 |

#### docs/
| 文件 | 版本 | 内容 |
|------|------|------|
| `EXPERIMENT_ANALYSIS.md` | V2 | 实验分析报告 (英文) |
| `EXPERIMENT_COMPARISON.md` | V2 | Baseline vs Memory 对比 |
| `EXPERIMENT_PLAN_CN.md` | V2-V3 | 实验方案 (中文，最完整) |
| `EXPERIMENT_MATRIX_2026_SUMMARY.md` | V5 | 24 实验矩阵总结 |
| `TRAINING_SETUP.md` | V2 | 训练环境设置 |
| `CONFIG_OPTIONS.md` | V1 | 配置选项参考 |
| `remote_setup_guide.md` | V1 | 远程设置指南 |
| `tables/hp_search_summary.md` | V3 | 超参搜索表格 |

#### scripts/
| 文件 | 版本 | 内容 |
|------|------|------|
| `EVAL_ENVIRONMENT_SUMMARY.md` | V4-V5 | Mode B 评估环境 |
| `TRAINING_EVAL_ALIGNMENT.md` | V4 | 训练-评估对齐 |
| `LOCKSTEP_EVAL_README.md` | V4 | Lockstep 评估 |
| `ALIGNMENT_ISSUES.txt` | V4 | 对齐问题记录 |
| `eval_with_gt/README.md` | V4-V5 | GT 评估说明 |
| `eval_with_gt/sim_env/README.md` | V5 | 仿真环境说明 |

#### eval_system/starVLA-4B/ (独立)
| 文件 | 版本 | 内容 |
|------|------|------|
| `CLAUDE.md` | V6 | 独立项目上下文 (52KB) |
| `docs/V2_IMPLEMENTATION_SUMMARY.md` | V6 | V2 架构实现总结 |
| `docs/UAV_VLA_V2_README.md` | V6 | V2 完整文档 |
| `docs/HISTORY_ACTIONS_MIGRATION_GUIDE.md` | V6 | V1→V2 迁移指南 |
| `CHECKPOINT_EVALUATION_GUIDE.md` | V6 | 检查点评估指南 |
| `PAPER_ABSTRACT.md` | V6 | 论文摘要 |

### 4.2 问题文档 (扩展名为 .md 但内容是代码)

以下 `.md` 文件实际包含 Python/YAML/Bash 代码，而非 Markdown 文档：

| 文件路径 | 实际内容 |
|----------|----------|
| `deployment/readme-deployment.md` | Shell 脚本（数据集下载） |
| `deployment/model_server/README.md` | Python 脚本（Phase 5.1 实验） |
| `paper/README.md` | Python 脚本（更新论文结果） |
| `assets/intro_v1.md` | Python 脚本 |
| `cluster_migration/README.md` | Python 脚本 |
| `cluster_migration/DEPLOYMENT_README.md` | Python 脚本 |
| `cluster_migration_v2_20260218_223417/README.md` | Python 脚本 |
| `cluster_migration_v2_20260218_223417/QUICKSTART.md` | Python 脚本 |
| `eval_system/README.md` | YAML 配置 |
| `eval_system/starVLA-4B/README.md` | Python 脚本（24 实验生成器） |
| `eval_system/starVLA-4B/CLAUDE.md` | Bash 脚本 |
| `eval_system_backup_20260227/README.md` | YAML 配置 |
| `eval_system_backup_20260227/EVALUATION_SYSTEM_V2_SUMMARY.md` | Python 脚本 |
| `eval_system_backup_20260227/FINAL_STATUS_REPORT.md` | Python 脚本 |
| `archive_eval/eval_system_mock_20260223_214311/README.md` | YAML 配置 |

**问题原因**: 这些文件很可能是被自动化脚本错误覆盖，或在打包过程中被其他内容替换。

---

## 5. 配置文件版本对应关系

### 5.1 训练配置演化

```
V0: starvla_cotrain_libero.yaml, starvla_cotrain_oxe.yaml, starvla_train_adapter.yaml
     │
V1: └── uav_vla.yaml (基础 UAV 配置)
     │
V2: ├── uav_vla_hf.yaml (HuggingFace 数据)
    ├── uav_vla_oft.yaml (OFT 动作头)
    └── uav_vla_memory.yaml (Memory-Context)
     │
V3: ├── experiments.yaml (实验矩阵 E1-E4, B1-B6)
    └── uav_vla_fulldata.yaml (全量数据)
     │
V4: ├── uav_vla_delta_*.yaml (4个 Delta 变体)
    ├── hp_*.yaml (5个超参搜索)
    ├── loss_*.yaml (3个损失实验)
    ├── ablation_*.yaml (3个消融实验)
    └── baseline_full_training.yaml (完整基线)
     │
V5: ├── fulldata_pw_10k.yaml (PW 模式)
    ├── fulldata_pwva_10k.yaml (PWVA 模式)
    └── experiment_matrix_2026/exp001-024.yaml (24个实验)
```

### 5.2 数据模式演化

```
V1: P (3D) → PV (6D) → PVA (9D)
     │
V4: + Delta 增量表示 (Δpos, Δatt)
     │
V5: + PW (6D: Δx,Δy,Δz,Δroll,Δpitch,Δyaw)
    + PWVA (12D: PW + vx,vy,vz,ax,ay,az)
     │
V6: + History Actions (K=4), Horizon 10→16, Tail Padding
```

### 5.3 模型框架演化

```
V0: QwenFast, QwenPI, QwenDual, QwenAdapter, M1 (原始)
     │
V0: QwenGR00T, QwenOFT (上游已有)
     │
V2: QwenGR00TMemory (Memory-Context 变体)
     │
V5: QwenGR00T 修改 (UAV 适配), QwenOFT 修改
     │
V6: + HistoryActionsAdapter 包装器 (V2 架构)
```

---

## 6. 整理建议方案

### 6.1 目录结构整理

**建议创建 `archive/` 目录统一管理历史快照：**

```
archive/
├── cluster_migration_v1_20260218/      ← 原 cluster_migration/
├── cluster_migration_v2_20260218/      ← 原 cluster_migration_v2_20260218_223417/
├── eval_system_mock_20260223/          ← 原 archive_eval/eval_system_mock_...
├── eval_system_backup_20260227/        ← 原 eval_system_backup_20260227/
└── README.md                           ← 每个快照的说明和时间点
```

### 6.2 eval_system/starVLA-4B 处理

此目录是一个**独立演化的代码库** (V6)，与主代码库 (`starVLA/`) 已有显著差异。建议：

1. **方案 A（推荐）**: 将 V6 的关键改进合并回主代码库
   - `hf_uav_dataset_v2.py` → `starVLA/dataloader/`
   - `stateful_predictor.py` → `starVLA/inference/`
   - `history_actions_adapter.py` → `starVLA/model/adapters/`
   - 合并后删除 `eval_system/starVLA-4B/` 中的代码副本

2. **方案 B**: 将 `eval_system/starVLA-4B/` 转为独立 git 分支
   - 创建 `train-4b` 分支
   - 保持两个版本的独立发展

### 6.3 文档整理

#### 修复问题文档
- 对 4.2 节中列出的 15 个"伪 .md"文件，应恢复其正确内容或重命名为正确扩展名

#### 整合重复文档
- `CLAUDE.md` (根目录) 和 `eval_system/starVLA-4B/CLAUDE.md` 有大量重复
- `DEPLOYMENT_README.md` 在 3 个位置存在副本
- 建议只保留根目录的权威版本，其他位置用符号链接或引用

#### 建议的文档结构
```
docs/
├── README.md                           ← 文档索引
├── architecture/
│   ├── V1_BASELINE.md                  ← V1 基线架构
│   └── V2_HISTORY_ACTIONS.md           ← V2 历史动作架构
├── experiments/
│   ├── EXPERIMENT_PLAN_CN.md           ← 实验方案 (已有)
│   ├── EXPERIMENT_MATRIX_2026.md       ← 24 实验矩阵 (已有)
│   └── RESULTS_SUMMARY.md             ← 实验结果汇总
├── evaluation/
│   ├── MODE_A_GUIDE.md                 ← Mode A 评估
│   ├── MODE_B_GUIDE.md                 ← Mode B 评估
│   └── EVAL_SYSTEM_SETUP.md            ← 评估系统配置
├── deployment/
│   ├── CLUSTER_MIGRATION.md            ← 集群迁移指南
│   └── TRAINING_SETUP.md              ← 训练环境 (已有)
├── figures/                            ← 图表 (已有)
├── tables/                             ← 表格 (已有)
└── archive/                            ← 旧文档归档
    ├── EXPERIMENT_ANALYSIS.md
    └── EXPERIMENT_COMPARISON.md
```

### 6.4 scripts/ 整理

`scripts/` 目录包含 **90+ 个脚本文件**，建议按功能分组：

```
scripts/
├── training/                   ← 训练启动脚本
│   ├── train_hf_uav.sh
│   ├── train_baseline_full.sh
│   └── ...
├── evaluation/                 ← 评估脚本
│   ├── eval_with_gt/          ← 已有
│   ├── mode_b_*.py
│   └── ...
├── experiments/                ← 实验管理
│   ├── run_experiment_matrix.sh
│   ├── generate_experiment_configs.py
│   └── ...
├── analysis/                   ← 分析和报告
│   ├── analyze_*.py
│   ├── extract_*.py
│   └── generate_*.py
├── infrastructure/             ← 基础设施
│   ├── setup_env.sh
│   ├── download_full_dataset.sh
│   └── ...
└── legacy/                     ← 已过时的脚本
    ├── run_scripts/           ← 原始 LeRobot 脚本
    └── ...
```

### 6.5 配置文件整理

`starVLA/config/training/` 包含 35 个 YAML 文件，建议分组：

```
starVLA/config/training/
├── base/                      ← 基础配置
│   ├── uav_vla.yaml
│   ├── uav_vla_hf.yaml
│   └── uav_vla_fulldata.yaml
├── variants/                  ← 模型变体
│   ├── uav_vla_oft.yaml
│   ├── uav_vla_memory.yaml
│   └── uav_vla_delta_*.yaml
├── hp_search/                 ← 超参搜索（可归档）
│   └── hp_*.yaml
├── loss_search/               ← 损失搜索（可归档）
│   └── loss_*.yaml
├── ablation/                  ← 消融实验（可归档）
│   └── ablation_*.yaml
├── experiment_matrix_2026/    ← 24 实验矩阵（已有）
│   └── exp001-024.yaml
└── starvla_original/          ← 上游原始配置
    └── starvla_*.yaml
```

### 6.6 优先级排序

| 优先级 | 任务 | 工作量 | 风险 |
|--------|------|--------|------|
| **P0** | 修复 15 个伪 .md 文件 | 低 | 低 |
| **P1** | 创建 `archive/` 整理历史快照 | 中 | 低 |
| **P1** | 决定 `eval_system/starVLA-4B` 的去留（合并或分支） | 高 | 中 |
| **P2** | 整理 `scripts/` 目录结构 | 中 | 低 |
| **P2** | 整理 `config/training/` 目录 | 低 | 低 |
| **P3** | 重组 `docs/` 目录 | 中 | 低 |
| **P3** | 消除文档重复 | 低 | 低 |

---

## 附录 A: 关键文件修改时间线

按最后修改时间倒序排列的核心源代码文件：

```
2026-03-03  eval_system/run_parallel_eval_save.py           (V7)
2026-03-02  eval_system/starVLA-4B/ (整个目录)               (V6)
2026-02-28  eval_system/run_batch_eval.py                    (V7)
2026-02-25  scripts/eval_with_gt/gt_loader_fixed.py          (V7)
2026-02-23  scripts/mode_b_lockstep_eval_complete.py          (V6)
2026-02-18  starVLA/dataloader/hf_uav_dataset.py             (V5)
2026-02-18  starVLA/dataloader/uav/uav_dataset.py            (V5)
2026-02-18  starVLA/training/train_uav_vla_hydra.py          (V5)
2026-02-17  starVLA/training/train_uav_vla.py                (V5)
2026-02-17  starVLA/dataloader/uav/state_manager.py          (V5)
2026-02-17  starVLA/model/framework/QwenGR00T.py             (V5)
2026-02-17  starVLA/model/modules/vlm/QWen2_5.py             (V5)
2026-02-17  starVLA/evaluation/ (全部)                        (V5)
2026-02-16  starVLA/model/modules/depth_expert.py            (V4)
2026-02-16  starVLA/training/depth_expert_integration.py      (V4)
2026-02-13  starVLA/losses/ (6个文件)                         (V3)
2026-02-13  starVLA/model/modules/action_model/GR00T_*.py    (V3)
2026-02-13  starVLA/dataloader/uav/local_frame.py            (V3)
2026-02-13  starVLA/metrics/trajectory_metrics.py             (V3)
2026-02-13  starVLA/training/lora_utils.py                   (V3)
2026-02-12  starVLA/model/framework/QwenOFT.py               (V2)
2026-02-12  starVLA/model/framework/QwenGR00TMemory.py       (V2)
2026-02-12  starVLA/dataloader/hf_uav_dataset_memory.py      (V2)
2026-01-26  starVLA/training/checkpoint_loader.py             (V1)
2026-01-22  starVLA/utils/ (2个文件)                          (V1)
2026-01-22  starVLA/losses/rmse.py                           (V1)
2026-01-22  starVLA/dataloader/uav/instruction_loader.py      (V1)
2026-01-07  starVLA/training/train_starvla*.py (3个)          (V0)
2026-01-07  starVLA/model/framework/ (6个原始文件)             (V0)
2026-01-07  starVLA/model/modules/ (大部分原始文件)            (V0)
2026-01-07  starVLA/dataloader/lerobot_datasets.py           (V0)
2026-01-07  starVLA/dataloader/vlm_datasets.py               (V0)
```

## 附录 B: Git 提交与本地修改的关系

**Git 已提交** (远程 origin): 50 条 commit，全部来自上游 StarVLA (2025-10 ~ 2026-01-26)

**本地修改** (未提交): 30 个已跟踪文件 + 100+ 个未跟踪文件/目录
- 已跟踪的修改 = V1 ~ V5 的核心代码变更
- 未跟踪的文件 = V1 ~ V7 新增的所有文件

**建议**: 创建一个新的 git 分支 (`uav-vla-dev`) 提交所有本地修改，以便后续版本管理。

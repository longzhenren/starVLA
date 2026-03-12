# starVLA 代码库整理方案

> **创建时间**: 2026-03-06
> **目标**: 以 `eval_system/starVLA-4B/` 为基准重建主分支，归档历史代码
> **原则**: 只保留 exp009-016 (8个 Qwen3-4B 实验) + V2 数据加载器

---

## 目录

1. [当前状态总览](#1-当前状态总览)
2. [目标状态](#2-目标状态)
3. [执行步骤](#3-执行步骤)
4. [文件清单：新 main 分支应包含的内容](#4-文件清单新-main-分支应包含的内容)
5. [文件清单：应排除/归档的内容](#5-文件清单应排除归档的内容)
6. [.gitignore 更新](#6-gitignore-更新)
7. [风险与回滚](#7-风险与回滚)

---

## 1. 当前状态总览

### Git 状态

| 项目 | 值 |
|------|-----|
| 当前分支 | `starVLA` (跟踪 `origin/starVLA`) |
| 远程仓库 | `https://github.com/longzhenren/starVLA.git` |
| 远程分支 | `origin/starVLA`, `origin/starVLA_dev`, `origin/train` |
| 已修改未提交 | 30 个跟踪文件 |
| 未跟踪文件 | 100+ 个文件/目录 |
| HEAD commit | `dae453a` (2026-01-26) |

### 磁盘占用

| 目录 | 大小 | 处理方式 |
|------|------|----------|
| `eval_system/` | **974 MB** | 提取 starVLA-4B 和 eval 脚本 → 新 main |
| `scripts/` | 118 MB | 用 starVLA-4B/scripts/ 替换 |
| `docs/` | 4.3 MB | 合并 starVLA-4B/docs/ |
| `starVLA/` (当前) | 2.8 MB | 被 starVLA-4B/starVLA/ 替换 |
| `cluster_migration/` | 2.7 MB | → 本地 archive/ |
| `cluster_migration_v2_.../` | 2.6 MB | → 本地 archive/ |
| `archive_eval/` | 184 KB | → 本地 archive/ |
| `eval_system_backup_20260227/` | 1.3 MB | → archive 分支 |
| `eval_system.tar` | 952 MB | 删除 |
| `eval_system1.tar` | 968 MB | 删除 |
| `logs/` | 31 MB | 不提交 git |
| `paper/` + `paper-template-Latest/` | 1.8 MB | → archive 分支 |

---

## 2. 目标状态

### 新 main 分支目录结构

```
starVLA/                              ← 项目根
├── starVLA/                          ← 核心代码 (来自 starVLA-4B/starVLA/)
│   ├── config/
│   │   ├── data/                     ← uav_p, pv, pva, pw, pwva
│   │   ├── deepseeds/                ← DeepSpeed 配置
│   │   ├── lora/                     ← default, qlora, disabled
│   │   ├── loss/                     ← balanced, minimal, physics_heavy
│   │   ├── metrics/                  ← default
│   │   ├── model/                    ← gr00t, oft, qwen3_gr00t, qwen3_oft
│   │   ├── training/
│   │   │   ├── experiment_matrix_2026/
│   │   │   │   ├── exp009.yaml ~ exp016.yaml   ← 8 个实验 (仅 Qwen3-4B)
│   │   │   │   └── README.md
│   │   │   ├── uav_vla.yaml          ← 基础配置
│   │   │   ├── uav_vla_hf.yaml       ← HF 数据集配置
│   │   │   └── uav_vla_fulldata.yaml  ← 全量数据配置
│   │   └── uav_vla_hydra.yaml        ← Hydra 主配置
│   ├── dataloader/
│   │   ├── uav/                      ← state_manager, local_frame, etc.
│   │   ├── hf_uav_dataset.py         ← V1 数据加载器 (保留兼容)
│   │   ├── hf_uav_dataset_v2.py      ← V2 数据加载器 ★
│   │   ├── uav_datasets.py
│   │   ├── vlm_datasets.py
│   │   └── qwenvl_llavajson/
│   ├── evaluation/                   ← 评估系统
│   │   ├── interfaces/
│   │   ├── gateway/
│   │   ├── evaluator/
│   │   ├── tests/
│   │   ├── mode_a_evaluator.py
│   │   ├── mode_b_evaluator.py
│   │   ├── model_inference.py
│   │   └── metrics.py
│   ├── inference/
│   │   └── stateful_predictor.py     ← V2 有状态推理 ★
│   ├── losses/                       ← 7 种损失函数
│   ├── metrics/                      ← DTW, NDTW, ATE, FDE
│   ├── model/
│   │   ├── framework/                ← QwenGR00T, QwenOFT, OpenVLA, etc.
│   │   ├── modules/
│   │   │   ├── action_model/         ← GR00T, MLP, DiT, etc.
│   │   │   ├── vlm/                  ← Qwen2.5, Qwen3, Florence2, Cosmos2
│   │   │   ├── projector/
│   │   │   ├── dino_model/
│   │   │   ├── depth_expert.py
│   │   │   └── depth_expert_training.py
│   │   ├── adapters/
│   │   │   └── history_actions_adapter.py  ← V2 历史动作适配 ★
│   │   └── tools.py
│   ├── training/
│   │   ├── train_uav_vla.py          ← 主训练器 (73KB, V6 最新)
│   │   ├── train_uav_vla_hydra.py
│   │   ├── train_starvla.py          ← 原始训练器 (保留兼容)
│   │   ├── train_starvla_cotrain.py
│   │   ├── train_starvlm.py
│   │   ├── lora_utils.py
│   │   ├── depth_expert_integration.py
│   │   ├── checkpoint_loader.py
│   │   └── trainer_utils/
│   └── utils/
├── eval_system/                      ← 生产评估系统 (来自 eval_system/ 根)
│   ├── run_parallel_eval_save.py     ← 并行评估 (最新)
│   ├── run_parallel_eval.py
│   ├── run_batch_eval.py
│   ├── run_full_eval.py
│   ├── run_all_8_parallel_save.sh
│   ├── run_all_8_parallel.sh
│   ├── run_all_8_exps.sh
│   ├── calc_stat.py
│   ├── search.py
│   ├── eval_json_gen.py
│   ├── json_check.py
│   ├── mock_run.py
│   ├── server/                       ← 仿真服务器
│   └── eval_json_data/               ← 273 个评估 JSON
├── scripts/                          ← 来自 starVLA-4B/scripts/
│   └── eval_with_gt/                 ← GT 评估
├── docs/                             ← 来自 starVLA-4B/docs/
│   ├── V2_IMPLEMENTATION_SUMMARY.md
│   ├── UAV_VLA_V2_README.md
│   ├── HISTORY_ACTIONS_MIGRATION_GUIDE.md
│   ├── EXPERIMENT_PLAN_CN.md
│   ├── EXPERIMENT_MATRIX_2026_SUMMARY.md
│   ├── EXPERIMENT_ANALYSIS.md
│   ├── TRAINING_SETUP.md
│   ├── CONFIG_OPTIONS.md
│   ├── VERSION_HISTORY_AND_ORGANIZATION.md
│   └── REORGANIZATION_PLAN.md        ← 本文档
├── deployment/                       ← 来自 starVLA-4B/deployment/
├── openvla/                          ← OpenVLA 集成 (来自 starVLA-4B/)
├── examples/                         ← 保留原始 examples/
├── assets/                           ← 保留原始 assets/
├── CLAUDE.md                         ← 更新为 V6 版本
├── README.md
├── pyproject.toml                    ← 来自 starVLA-4B/
├── Makefile                          ← 来自 starVLA-4B/
├── requirements.txt
├── .gitignore                        ← 更新
└── archive/                          ← 本地归档 (不提交 git)
    ├── cluster_migration_v1/
    ├── cluster_migration_v2/
    └── eval_system_mock_20260223/
```

---

## 3. 执行步骤

### Phase 0: 安全备份 (必须先做)

```bash
# 1. 创建完整的本地备份 (tar，不进 git)
cd /home/user/vla
tar cf starVLA_full_backup_20260306.tar starVLA/

# 2. 验证备份完整性
ls -lh starVLA_full_backup_20260306.tar
```

**预计时间**: 5-10 分钟（取决于磁盘速度）
**磁盘需求**: 约 2-3 GB

---

### Phase 1: 创建归档分支 `archive-v5-local-dev`

保存当前工作树状态（V0-V5 全部本地修改）到一个 git 分支。

```bash
cd /home/user/vla/starVLA

# 1. 创建并切换到归档分支
git checkout -b archive-v5-local-dev

# 2. 添加所有已修改的跟踪文件
git add -u

# 3. 添加关键的未跟踪文件 (不包括大文件和临时文件)
git add \
  DEPLOYMENT_README.md \
  docs/ \
  starVLA/config/training/experiment_matrix_2026/ \
  starVLA/config/training/ablation_*.yaml \
  starVLA/config/training/hp_*.yaml \
  starVLA/config/training/loss_*.yaml \
  starVLA/config/training/baseline_full_training.yaml \
  starVLA/config/training/fulldata_*.yaml \
  starVLA/config/training/uav_vla_delta_*.yaml \
  starVLA/config/training/uav_vla_hf.yaml \
  starVLA/config/training/uav_vla_oft.yaml \
  starVLA/config/training/uav_vla_memory.yaml \
  starVLA/config/training/uav_vla_fulldata.yaml \
  starVLA/dataloader/hf_uav_dataset.py \
  starVLA/dataloader/hf_uav_dataset_memory.py \
  starVLA/evaluation/ \
  starVLA/model/framework/QwenGR00TMemory.py \
  starVLA/model/modules/depth_expert.py \
  starVLA/model/modules/depth_expert_training.py \
  starVLA/training/depth_expert_integration.py

# 4. 提交
git commit -m "archive: V5 local development state (2026-01-22 ~ 2026-02-18)

Includes:
- V1-V5 UAV-VLA customizations
- HF dataset integration, LoRA, Memory-Context
- Loss search (24 configs), Delta representation
- 8-hour experiment pipeline, Phase 1-5
- 24-experiment matrix design
- Mode B evaluation, coordinate system fix
- All training configs and experiment scripts"

# 5. 切回 starVLA 分支
git checkout starVLA
```

---

### Phase 2: 创建归档分支 `archive-eval-backup-20260227`

```bash
cd /home/user/vla/starVLA

# 1. 创建临时分支
git checkout -b archive-eval-backup-20260227

# 2. 添加 eval_system_backup 内容
git add eval_system_backup_20260227/

# 3. 提交
git commit -m "archive: Evaluation system V2 backup (2026-02-27)

Contains:
- main_evaluator.py
- Inference, physics, render modules
- V2 summary and final status report"

# 4. 切回
git checkout starVLA
```

---

### Phase 3: 创建归档分支 `archive-paper-draft`

```bash
cd /home/user/vla/starVLA

# 1. 创建分支
git checkout -b archive-paper-draft

# 2. 添加论文相关文件
git add paper/ paper-template-Latest/

# 3. 提交
git commit -m "archive: Paper draft and ECCV 2026 template"

# 4. 切回
git checkout starVLA
```

---

### Phase 4: 移动到本地 archive/ (不进 git)

```bash
cd /home/user/vla/starVLA

# 1. 创建本地归档目录
mkdir -p archive

# 2. 移动 (不是复制，释放空间)
mv cluster_migration/ archive/cluster_migration_v1/
mv cluster_migration_v2_20260218_223417/ archive/cluster_migration_v2/
mv archive_eval/ archive/eval_system_mock_20260223/

# 3. 也移动这些到 archive/
mv eval_system_backup_20260227/ archive/
mv mode_b_verification/ archive/
mv verification_results/ archive/

# 4. 创建归档说明
cat > archive/README.md << 'EOF'
# 本地归档目录

此目录不提交到 git，仅保存在本地。

| 目录 | 来源 | 时间 | 说明 |
|------|------|------|------|
| cluster_migration_v1/ | cluster_migration/ | 2026-02-18 | 集群迁移包 V1 (5个实验) |
| cluster_migration_v2/ | cluster_migration_v2_20260218_223417/ | 2026-02-18 | 集群迁移包 V2 (24个实验) |
| eval_system_mock_20260223/ | archive_eval/ | 2026-02-23 | Mock 评估系统快照 |
| eval_system_backup_20260227/ | eval_system_backup_20260227/ | 2026-02-27 | 评估系统 V2 备份 |
| mode_b_verification/ | mode_b_verification/ | 2026-02-15 | Mode B 验证结果 |
| verification_results/ | verification_results/ | 2026-02-15 | 验证结果 |
| eval_system.tar | (根目录) | 2026-03-02 | eval_system 目录打包 (952MB) |
| eval_system1.tar | (根目录) | 2026-03-03 | eval_system 目录打包 (968MB) |
| uav-vla-training_*.tar.gz | (根目录) | 2026-02-18 | 训练代码旧打包 (555KB) |
EOF
```

---

### Phase 5: 清理大文件和临时文件

```bash
cd /home/user/vla/starVLA

# 1. 将 tar 包移到本地 archive/ (不删除，保留备份)
mv eval_system.tar archive/
mv eval_system1.tar archive/
mv uav-vla-training_20260218_203758.tar.gz archive/

# 2. 删除临时/缓存文件
rm -rf hf_cache/
rm -f test_reset_fix.py
rm -f environment_full.yml

# 3. 清理 __pycache__
find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null
find . -name "*.pyc" -delete 2>/dev/null
find . -name ".ipynb_checkpoints" -type d -exec rm -rf {} + 2>/dev/null
```

---

### Phase 6: 重建 starVLA/ 核心代码

**这是最关键的步骤：用 starVLA-4B 的代码替换当前 starVLA/ 目录。**

```bash
cd /home/user/vla/starVLA

# =========================================
# 6.1 备份当前 starVLA/ (以防万一)
# =========================================
mv starVLA/ starVLA_old/

# =========================================
# 6.2 复制 starVLA-4B 的核心代码
# =========================================
cp -r eval_system/starVLA-4B/starVLA/ starVLA/

# =========================================
# 6.3 清理实验配置：只保留 exp009-016
# =========================================
cd starVLA/config/training/experiment_matrix_2026/

# 删除 exp001-008 (Qwen3-2B 实验)
rm -f exp001.yaml exp002.yaml exp003.yaml exp004.yaml
rm -f exp005.yaml exp006.yaml exp007.yaml exp008.yaml

# 删除 exp017-024 (Qwen2.5-3B 实验)
rm -f exp017.yaml exp018.yaml exp019.yaml exp020.yaml
rm -f exp021.yaml exp022.yaml exp023.yaml exp024.yaml

# 删除 OpenVLA baseline 和 V2 example (可选保留)
rm -f exp_openvla_baseline.yaml

# 保留: exp009-016.yaml + exp_v2_example.yaml + README.md
cd /home/user/vla/starVLA

# =========================================
# 6.4 清理不需要的旧训练配置
# =========================================
cd starVLA/config/training/

# 删除已归档的超参搜索配置 (已在 archive 分支中保存)
rm -f hp_lr_1.5e-4.yaml hp_lr_3e-4.yaml hp_warmup_200.yaml
rm -f hp_search_1.yaml hp_search_2.yaml

# 删除已归档的 Loss 搜索配置
rm -f loss_base_2.0.yaml loss_endpoint_1.0.yaml loss_physics_0.5.yaml

# 删除旧的消融配置 (4B 版本已有新的 ablation_experiments/)
rm -f ablation_base_only.yaml ablation_no_delta.yaml ablation_no_depth.yaml

# 删除旧的 delta 实验配置
rm -f uav_vla_delta_baseline.yaml uav_vla_delta_pos.yaml
rm -f uav_vla_delta_with_att.yaml uav_vla_delta_depth.yaml

# 删除 baseline 和 memory 配置 (归档)
rm -f baseline_full_training.yaml uav_vla_memory.yaml

cd /home/user/vla/starVLA

# =========================================
# 6.5 清理 V2 数据加载器备份文件
# =========================================
rm -f starVLA/dataloader/hf_uav_dataset_v2.bak
rm -rf starVLA/dataloader/.ipynb_checkpoints/
rm -rf starVLA/training/trainer_utils/.ipynb_checkpoints/

# =========================================
# 6.6 清理 ablation backup 文件
# =========================================
rm -f starVLA/config/training/ablation_experiments/*.backup

# =========================================
# 6.7 验证结果
# =========================================
echo "=== 实验配置 ==="
ls starVLA/config/training/experiment_matrix_2026/
echo ""
echo "=== V2 数据加载器 ==="
ls starVLA/dataloader/hf_uav_dataset_v2.py
echo ""
echo "=== V2 推理 ==="
ls starVLA/inference/stateful_predictor.py
echo ""
echo "=== V2 适配器 ==="
ls starVLA/model/adapters/history_actions_adapter.py
```

---

### Phase 7: 重建项目根目录

```bash
cd /home/user/vla/starVLA

# =========================================
# 7.1 复制 starVLA-4B 的根文件
# =========================================
cp eval_system/starVLA-4B/pyproject.toml .
cp eval_system/starVLA-4B/Makefile .
cp eval_system/starVLA-4B/pyrightconfig.json .
cp eval_system/starVLA-4B/global_stats.json .
cp eval_system/starVLA-4B/depth_expert_config_example.yaml .
cp eval_system/starVLA-4B/test_checkpoint_inference.py .
cp eval_system/starVLA-4B/run_4experiments_simple.sh .

# =========================================
# 7.2 复制 starVLA-4B 的 CLAUDE.md (更完整的 V6 版本)
# =========================================
cp eval_system/starVLA-4B/CLAUDE.md CLAUDE.md

# =========================================
# 7.3 替换 scripts/ 目录
# =========================================
mv scripts/ scripts_old/
cp -r eval_system/starVLA-4B/scripts/ scripts/

# =========================================
# 7.4 替换 docs/ 目录
# =========================================
# 保留我们新建的文档
cp docs/VERSION_HISTORY_AND_ORGANIZATION.md /tmp/
cp docs/REORGANIZATION_PLAN.md /tmp/
mv docs/ docs_old/
cp -r eval_system/starVLA-4B/docs/ docs/
cp /tmp/VERSION_HISTORY_AND_ORGANIZATION.md docs/
cp /tmp/REORGANIZATION_PLAN.md docs/

# =========================================
# 7.5 替换 deployment/ 目录
# =========================================
mv deployment/ deployment_old/ 2>/dev/null
cp -r eval_system/starVLA-4B/deployment/ deployment/

# =========================================
# 7.6 复制 openvla/ (如需要)
# =========================================
cp -r eval_system/starVLA-4B/openvla/ openvla/

# =========================================
# 7.7 设置生产评估系统
# =========================================
# 将 eval_system/ 根级脚本整理到 eval_system/ (保留原位)
# 先保存需要的文件列表
mkdir -p eval_system_new/server
mkdir -p eval_system_new/eval_json_data
mkdir -p eval_system_new/stats
mkdir -p eval_system_new/new_asset

# 复制生产评估脚本
cp eval_system/run_parallel_eval_save.py eval_system_new/
cp eval_system/run_parallel_eval.py eval_system_new/
cp eval_system/run_batch_eval.py eval_system_new/
cp eval_system/run_full_eval.py eval_system_new/
cp eval_system/run_all_8_parallel_save.sh eval_system_new/
cp eval_system/run_all_8_parallel.sh eval_system_new/
cp eval_system/run_all_8_exps.sh eval_system_new/
cp eval_system/calc_stat.py eval_system_new/
cp eval_system/search.py eval_system_new/
cp eval_system/eval_json_gen.py eval_system_new/
cp eval_system/json_check.py eval_system_new/
cp eval_system/mock_run.py eval_system_new/
cp eval_system/test_data.json eval_system_new/

# 复制服务器脚本
cp eval_system/server/*.py eval_system_new/server/

# 复制评估 JSON 数据
cp -r eval_system/eval_json_data/* eval_system_new/eval_json_data/

# 复制统计数据
cp eval_system/stats/*.json eval_system_new/stats/ 2>/dev/null

# 复制 USD 资产 (如果需要提交到 git，视大小决定)
cp -r eval_system/new_asset/* eval_system_new/new_asset/

# 替换
rm -rf eval_system/
mv eval_system_new/ eval_system/
```

---

### Phase 8: 清理旧目录

```bash
cd /home/user/vla/starVLA

# 确认新代码正确后，删除旧备份
# ⚠️ 先验证新代码结构完整，再执行!

# 验证
echo "=== 新代码结构 ==="
ls starVLA/
echo ""
echo "=== 新脚本 ==="
ls scripts/ | head -20
echo ""
echo "=== 新文档 ==="
ls docs/

# 确认无误后删除
rm -rf starVLA_old/
rm -rf scripts_old/
rm -rf docs_old/
rm -rf deployment_old/

# 删除不需要进 git 的文件
rm -rf logs/
rm -rf px4_logs/
rm -rf paper/
rm -rf paper-template-Latest/
```

---

### Phase 9: 更新 .gitignore

```bash
cd /home/user/vla/starVLA

# 在现有 .gitignore 末尾追加 UAV-VLA 特定规则
cat >> .gitignore << 'GITIGNORE_EOF'

# ============================================
# UAV-VLA Project Specific
# ============================================

# Local archive (not tracked)
archive/

# Training outputs and checkpoints
outputs/
checkpoints/
wandb/

# Large data files
*.tar
*.tar.gz
*.parquet
data/

# Logs
logs/
px4_logs/
*.log

# Evaluation results (generated, not source)
eval_system/results/
eval_system/benchmark_output/

# Cache
hf_cache/

# Paper drafts (archived in separate branch)
paper/
paper-template-Latest/

# Environment files
environment_full.yml

# USD assets (large binary, manage separately)
# eval_system/new_asset/

# Temporary files
*.bak
test_reset_fix.py
GITIGNORE_EOF
```

---

### Phase 10: 提交新 main

```bash
cd /home/user/vla/starVLA

# 1. 重置暂存区 (从干净状态开始)
git reset HEAD

# 2. 添加所有新文件
git add \
  CLAUDE.md \
  README.md \
  DEPLOYMENT_README.md \
  Makefile \
  pyproject.toml \
  pyrightconfig.json \
  requirements.txt \
  .gitignore \
  global_stats.json \
  depth_expert_config_example.yaml \
  run_4experiments_simple.sh \
  test_checkpoint_inference.py \
  starVLA/ \
  scripts/ \
  docs/ \
  deployment/ \
  examples/ \
  assets/ \
  eval_system/ \
  openvla/

# 3. 检查暂存内容
git status
git diff --cached --stat

# 4. 提交
git commit -m "refactor: Rebuild main branch based on starVLA-4B (V6 architecture)

Major changes:
- Use starVLA-4B as the authoritative codebase
- Only keep exp009-016 (8 Qwen3-4B experiments)
- V2 data loader with history actions (K=4, H=16)
- Stateful inference with temporal integration
- History actions adapter for model wrapping
- OpenVLA integration
- Production evaluation system (parallel eval)
- Updated CLAUDE.md to V6 context

Archived in separate branches:
- archive-v5-local-dev: V1-V5 development history
- archive-eval-backup-20260227: Eval system V2 backup
- archive-paper-draft: Paper and ECCV template

Local archive (not in git):
- cluster_migration_v1, v2
- eval_system_mock_20260223"
```

---

## 4. 文件清单：新 main 分支应包含的内容

### 核心代码 (来自 starVLA-4B/starVLA/)

| 模块 | 关键文件 | 版本 |
|------|----------|------|
| **数据加载** | `hf_uav_dataset_v2.py` (V2), `hf_uav_dataset.py` (V1 兼容) | V6 |
| **数据加载/UAV** | state_manager.py, local_frame.py, uav_dataset.py, instruction_loader.py | V6 |
| **训练** | `train_uav_vla.py` (73KB 主训练器) | V6 |
| **模型框架** | QwenGR00T, QwenOFT, OpenVLA, QwenGR00TMemory + 6 个原始 | V6 |
| **模型适配** | `adapters/history_actions_adapter.py` | V6 ★ |
| **推理** | `inference/stateful_predictor.py` | V6 ★ |
| **损失** | 7 种损失函数 (loss_manager 24KB) | V6 |
| **指标** | trajectory_metrics.py (DTW/NDTW/ATE/FDE) | V6 |
| **评估** | Mode A + Mode B evaluators, gateway, interfaces | V6 |
| **深度专家** | depth_expert.py (22KB), depth_expert_training.py | V6 |

### 实验配置 (只保留 8 个)

| 配置 | VLM | Depth | Action Head | Mode |
|------|-----|-------|-------------|------|
| exp009 | Qwen3-4B | ✓ | GR00T | PWVA (12D) |
| exp010 | Qwen3-4B | ✓ | GR00T | PW (6D) |
| exp011 | Qwen3-4B | ✓ | OFT | PWVA (12D) |
| exp012 | Qwen3-4B | ✓ | OFT | PW (6D) |
| exp013 | Qwen3-4B | ✗ | GR00T | PWVA (12D) |
| exp014 | Qwen3-4B | ✗ | GR00T | PW (6D) |
| exp015 | Qwen3-4B | ✗ | OFT | PWVA (12D) |
| exp016 | Qwen3-4B | ✗ | OFT | PW (6D) |

### 保留的其他训练配置

| 文件 | 用途 | 保留理由 |
|------|------|----------|
| `uav_vla.yaml` | 基础 UAV-VLA 配置 | 根配置文件 |
| `uav_vla_hf.yaml` | HF 数据集配置 | 常用 |
| `uav_vla_fulldata.yaml` | 全量数据配置 | 常用 |
| `uav_vla_oft.yaml` | OFT 配置 | 需要 |
| `experiments.yaml` | 实验矩阵总定义 | 参考 |
| `fulldata_pw_10k.yaml` | PW 全量训练 | 需要 |
| `fulldata_pwva_10k.yaml` | PWVA 全量训练 | 需要 |
| `starvla_*.yaml` (3个) | 原始 StarVLA 配置 | 上游兼容 |
| `exp_v2_example.yaml` | V2 示例配置 | 参考 |
| `ablation_experiments/` (4个) | 4B 消融实验 | 需要 |

---

## 5. 文件清单：应排除/归档的内容

### 归档到 git 分支

| 内容 | 归档分支 |
|------|----------|
| 当前工作树全部本地修改 (V5) | `archive-v5-local-dev` |
| eval_system_backup_20260227/ | `archive-eval-backup-20260227` |
| paper/ + paper-template-Latest/ | `archive-paper-draft` |

### 移动到本地 archive/ (不进 git)

| 目录 | 原位置 |
|------|--------|
| cluster_migration_v1/ | cluster_migration/ |
| cluster_migration_v2/ | cluster_migration_v2_20260218_223417/ |
| eval_system_mock_20260223/ | archive_eval/ |
| eval_system_backup_20260227/ | eval_system_backup_20260227/ |
| mode_b_verification/ | mode_b_verification/ |
| verification_results/ | verification_results/ |

### 移动到本地 archive/ (大文件备份)

| 文件 | 大小 | 说明 |
|------|------|------|
| eval_system.tar | 952 MB | eval_system 目录打包 (2026-03-02) |
| eval_system1.tar | 968 MB | eval_system 目录打包 (2026-03-03) |
| uav-vla-training_20260218_203758.tar.gz | 555 KB | 训练代码旧打包 |

### 直接删除

| 文件/目录 | 大小 | 理由 |
|-----------|------|------|
| hf_cache/ | 44 KB | 缓存 |
| logs/ | 31 MB | 日志不入库 |
| px4_logs/ | 3.6 MB | 日志不入库 |
| test_reset_fix.py | - | 临时测试 |
| environment_full.yml | - | 环境快照 |
| `**/__pycache__/` | - | Python 缓存 |
| `**/.ipynb_checkpoints/` | - | Jupyter 缓存 |
| `**/*.bak` | - | 备份文件 |

### 从实验配置中删除

| 配置文件 | 理由 |
|----------|------|
| exp001-008.yaml | Qwen3-2B 实验，不保留 |
| exp017-024.yaml | Qwen2.5-3B 实验，不保留 |
| exp_openvla_baseline.yaml | OpenVLA 基线，可选删除 |
| hp_*.yaml (5个) | 超参搜索，已归档 |
| loss_*.yaml (3个) | Loss 搜索，已归档 |
| ablation_base_only/no_delta/no_depth.yaml | 旧消融，被 4B 版本替代 |
| uav_vla_delta_*.yaml (4个) | Delta 实验，已归档 |
| baseline_full_training.yaml | 旧基线，已归档 |
| uav_vla_memory.yaml | Memory 实验，已归档 |

---

## 6. .gitignore 更新

在现有 .gitignore 末尾追加以下规则：

```gitignore
# UAV-VLA Project Specific
archive/
outputs/
checkpoints/
wandb/
*.tar
*.tar.gz
*.parquet
logs/
px4_logs/
eval_system/results/
eval_system/benchmark_output/
hf_cache/
paper/
paper-template-Latest/
environment_full.yml
*.bak
test_reset_fix.py
```

---

## 7. 风险与回滚

### 风险评估

| 风险 | 级别 | 缓解措施 |
|------|------|----------|
| 代码丢失 | 高 | Phase 0 全量 tar 备份 |
| 分支操作失误 | 中 | 归档分支先创建再操作主分支 |
| 文件遗漏 | 中 | 逐步验证，保留 _old 目录到最后 |
| 依赖缺失 | 低 | starVLA-4B 已验证可运行 |

### 回滚方案

```bash
# 如果任何步骤出错，从备份恢复：
cd /home/user/vla
rm -rf starVLA/
tar xf starVLA_full_backup_20260306.tar
```

### 验证清单

- [ ] `starVLA/dataloader/hf_uav_dataset_v2.py` 存在且内容正确
- [ ] `starVLA/inference/stateful_predictor.py` 存在
- [ ] `starVLA/model/adapters/history_actions_adapter.py` 存在
- [ ] `starVLA/config/training/experiment_matrix_2026/` 只有 exp009-016 + README + example
- [ ] `starVLA/training/train_uav_vla.py` 来自 4B (约 73KB)
- [ ] `eval_system/run_parallel_eval_save.py` 存在
- [ ] `eval_system/eval_json_data/` 包含 273 个 JSON
- [ ] `git log` 显示归档分支已创建
- [ ] `archive/` 目录包含 cluster_migration 等
- [ ] `.gitignore` 包含新规则
- [ ] 无 `__pycache__`、`.ipynb_checkpoints`、`.bak` 文件

---

## 附录：分支总览

操作完成后，git 分支状态：

| 分支 | 类型 | 内容 |
|------|------|------|
| `starVLA` | **主分支** | 基于 starVLA-4B 的 V6 代码，exp009-016 + V2 |
| `archive-v5-local-dev` | 归档 | V0-V5 全部本地开发历史 |
| `archive-eval-backup-20260227` | 归档 | 评估系统 V2 备份 |
| `archive-paper-draft` | 归档 | 论文草稿和 ECCV 模板 |
| `origin/starVLA` | 远程 | 上游 StarVLA 原始代码 |
| `origin/starVLA_dev` | 远程 | 上游开发分支 |
| `origin/train` | 远程 | 训练分支 |

### 执行顺序总结

```
Phase 0: tar 备份                     ← 安全网
Phase 1: 创建 archive-v5-local-dev    ← 保存当前代码
Phase 2: 创建 archive-eval-backup     ← 保存 eval 备份
Phase 3: 创建 archive-paper-draft     ← 保存论文
Phase 4: 移动到本地 archive/          ← cluster_migration 等
Phase 5: 删除大文件/临时文件           ← 释放空间
Phase 6: 重建 starVLA/ 核心代码       ← 最关键步骤
Phase 7: 重建项目根目录               ← scripts, docs, etc.
Phase 8: 清理旧目录                   ← 删除 _old 备份
Phase 9: 更新 .gitignore              ← 配置忽略规则
Phase 10: 提交新 main                 ← 完成
```

**预计总耗时**: 30-60 分钟（含验证时间）

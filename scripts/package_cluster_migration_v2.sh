#!/bin/bash
# 集群迁移包生成脚本 v2.0
# Cluster Migration Package Generator v2.0
#
# 包含24实验矩阵配置
# Includes 24-experiment matrix configurations

set -e

PACKAGE_NAME="cluster_migration_v2"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTPUT_DIR="${PACKAGE_NAME}_${TIMESTAMP}"

echo "=========================================="
echo "生成集群迁移包 v2.0"
echo "Generating Cluster Migration Package v2.0"
echo "=========================================="

# 创建输出目录
mkdir -p "$OUTPUT_DIR"

# 1. 复制核心代码
echo "[1/8] 复制核心代码..."
mkdir -p "$OUTPUT_DIR/starVLA"
cp -r starVLA/config "$OUTPUT_DIR/starVLA/"
cp -r starVLA/dataloader "$OUTPUT_DIR/starVLA/"
cp -r starVLA/losses "$OUTPUT_DIR/starVLA/"
cp -r starVLA/metrics "$OUTPUT_DIR/starVLA/"
cp -r starVLA/model "$OUTPUT_DIR/starVLA/"
cp -r starVLA/training "$OUTPUT_DIR/starVLA/"
cp -r starVLA/utils "$OUTPUT_DIR/starVLA/"
cp starVLA/__init__.py "$OUTPUT_DIR/starVLA/" 2>/dev/null || true

# 2. 复制实验矩阵配置
echo "[2/8] 复制实验矩阵配置..."
# 已经包含在 starVLA/config 中

# 3. 复制执行脚本
echo "[3/8] 复制执行脚本..."
mkdir -p "$OUTPUT_DIR/scripts"
cp scripts/run_experiment_matrix.sh "$OUTPUT_DIR/scripts/"
cp scripts/generate_experiment_configs.py "$OUTPUT_DIR/scripts/"
chmod +x "$OUTPUT_DIR/scripts/run_experiment_matrix.sh"

# 4. 复制文档
echo "[4/8] 复制文档..."
cp CLAUDE.md "$OUTPUT_DIR/CLAUDE_CONTEXT.md"
cp README.md "$OUTPUT_DIR/" 2>/dev/null || true
cp DEPLOYMENT_README.md "$OUTPUT_DIR/" 2>/dev/null || true

# 5. 创建快速开始指南
echo "[5/8] 创建快速开始指南..."
cat > "$OUTPUT_DIR/QUICKSTART.md" << 'EOF'
# 快速开始指南 - 实验矩阵 v2.0

## 环境准备

```bash
# 1. 创建conda环境
conda create -n uav-vla python=3.10 -y
conda activate uav-vla

# 2. 安装依赖
pip install torch torchvision torchaudio
pip install transformers accelerate peft datasets wandb
pip install hydra-core omegaconf pillow numpy pandas scipy

# 3. 设置数据路径
export DATA_PATH=/path/to/parquet_files/
```

## 实验执行

### 查看实验列表
```bash
bash scripts/run_experiment_matrix.sh list
```

### 执行单个实验
```bash
# 执行exp001 (Qwen3-2B + Depth + GR00T + PWVA)
bash scripts/run_experiment_matrix.sh exp001
```

### 按优先级执行
```bash
# 执行Priority 1实验 (4个关键基线)
bash scripts/run_experiment_matrix.sh 1

# 执行Priority 2实验 (7个重要对比)
bash scripts/run_experiment_matrix.sh 2

# 执行Priority 3实验 (13个全面覆盖)
bash scripts/run_experiment_matrix.sh 3
```

### 执行所有实验
```bash
bash scripts/run_experiment_matrix.sh all
```

## 实验矩阵

### 维度说明
- **VLM模型** (3种): Qwen3-2B, Qwen3-4B, Qwen2.5-3B
- **Depth-Expert** (2种): 使用/不使用
- **动作头** (2种): GR00T (FlowMatching), OFT (MLP)
- **动作模式** (2种): PW (6D), PWVA (12D)

### Priority 1 实验 (⭐⭐⭐)
- exp001: Qwen3-2B + Depth + GR00T + PWVA
- exp009: Qwen3-4B + Depth + GR00T + PWVA
- exp017: Qwen2.5-3B + Depth + GR00T + PWVA
- exp022: Qwen2.5-3B + NoDepth + GR00T + PW

### 完整实验列表
查看 `starVLA/config/training/experiment_matrix_2026/README.md`

## 日志和结果

- **训练日志**: `logs/experiment_matrix_2026/`
- **模型输出**: `outputs/experiment_matrix_2026/`
- **WandB项目**: `uav-vla-experiment-matrix-2026`

## 故障排除

### 数据路径错误
```bash
# 确保DATA_PATH正确设置
export DATA_PATH=/correct/path/to/parquet_files/
bash scripts/run_experiment_matrix.sh exp001
```

### GPU内存不足
```bash
# 减小batch size或使用gradient accumulation
# 编辑配置文件中的 per_device_batch_size 和 gradient_accumulation_steps
```

### 依赖缺失
```bash
pip install -r requirements.txt  # 如果提供了requirements.txt
```

## 更多信息

- 详细上下文: `CLAUDE_CONTEXT.md`
- 部署指南: `DEPLOYMENT_README.md`
- 实验配置: `starVLA/config/training/experiment_matrix_2026/`
EOF

# 6. 创建传输指南
echo "[6/8] 创建传输指南..."
cat > "$OUTPUT_DIR/TRANSFER_GUIDE.txt" << EOF
集群迁移包 v2.0 传输指南
Cluster Migration Package v2.0 Transfer Guide

========================================
包内容 / Package Contents
========================================

1. starVLA/                    - 完整训练代码
   ├── config/                 - 配置文件（包含24实验矩阵）
   ├── dataloader/             - 数据加载器
   ├── losses/                 - 损失函数
   ├── metrics/                - 评估指标
   ├── model/                  - 模型定义
   ├── training/               - 训练脚本
   └── utils/                  - 工具函数

2. scripts/                    - 执行脚本
   ├── run_experiment_matrix.sh        - 批量执行脚本
   └── generate_experiment_configs.py  - 配置生成脚本

3. 文档
   ├── QUICKSTART.md           - 快速开始指南
   ├── CLAUDE_CONTEXT.md       - 完整项目上下文
   ├── DEPLOYMENT_README.md    - 部署指南
   └── TRANSFER_GUIDE.txt      - 本文件

========================================
传输方法 / Transfer Methods
========================================

方法1: scp (简单直接)
--------------------
scp -r ${OUTPUT_DIR} user@cluster:/path/to/destination/

方法2: rsync (推荐，支持断点续传)
--------------------------------
rsync -avz --progress ${OUTPUT_DIR}/ user@cluster:/path/to/destination/${OUTPUT_DIR}/

方法3: tar压缩后传输 (适合慢速网络)
----------------------------------
tar czf ${OUTPUT_DIR}.tar.gz ${OUTPUT_DIR}/
scp ${OUTPUT_DIR}.tar.gz user@cluster:/path/to/destination/
# 在集群上解压
ssh user@cluster "cd /path/to/destination && tar xzf ${OUTPUT_DIR}.tar.gz"

========================================
集群使用 / Cluster Usage
========================================

1. SSH到集群
   ssh user@cluster
   cd /path/to/destination/${OUTPUT_DIR}

2. 设置数据路径
   export DATA_PATH=/your/cluster/path/to/parquet_files/

3. 查看实验列表
   bash scripts/run_experiment_matrix.sh list

4. 执行实验
   # Priority 1实验（推荐先执行）
   bash scripts/run_experiment_matrix.sh 1

   # 单个实验
   bash scripts/run_experiment_matrix.sh exp001

   # 所有实验
   bash scripts/run_experiment_matrix.sh all

========================================
数据要求 / Data Requirements
========================================

- 数据格式: Parquet files
- 预期大小: ~330GB (32 files)
- HuggingFace数据集: AmurBear/uav-flow3
- 本地路径: 设置 DATA_PATH 环境变量

========================================
预期结果 / Expected Results
========================================

- 训练步数: 10000 steps per experiment
- 评估间隔: 每2000步
- 最佳模型: 自动保存到 outputs/experiment_matrix_2026/{exp_id}/checkpoints/best_model/
- WandB日志: 项目名 uav-vla-experiment-matrix-2026

========================================
包大小 / Package Size
========================================

$(du -sh "$OUTPUT_DIR" 2>/dev/null || echo "计算中...")

生成时间: $TIMESTAMP
EOF

# 7. 创建ClaudeCode使用指南
echo "[7/8] 创建ClaudeCode使用指南..."
cat > "$OUTPUT_DIR/CLAUDECODE_GUIDE.txt" << 'EOF'
ClaudeCode 集群使用指南
ClaudeCode Cluster Usage Guide

========================================
在集群上使用ClaudeCode
========================================

1. 启动ClaudeCode
   cd /path/to/cluster_migration_v2_*/
   claude

2. 在ClaudeCode中执行命令

   示例1: 执行单个实验
   ----------------------------------------
   用户: 请帮我执行 exp001 实验，数据路径是 /data/parquet_files/

   ClaudeCode会自动:
   - 设置DATA_PATH环境变量
   - 执行 bash scripts/run_experiment_matrix.sh exp001
   - 监控训练进度
   - 报告结果

   示例2: 执行Priority 1实验
   ----------------------------------------
   用户: 执行所有Priority 1实验

   ClaudeCode会:
   - 执行4个Priority 1实验
   - 按顺序运行: exp001, exp009, exp017, exp022
   - 记录每个实验的结果

   示例3: 查看实验状态
   ----------------------------------------
   用户: 检查实验进度

   ClaudeCode会:
   - 检查日志文件
   - 报告当前步数和指标
   - 显示预计完成时间

   示例4: 分析结果
   ----------------------------------------
   用户: 分析exp001的训练结果

   ClaudeCode会:
   - 读取训练日志
   - 提取关键指标 (NDTW, ATE, FDE)
   - 生成可视化图表
   - 与baseline对比

========================================
常用命令模板
========================================

# 执行实验
bash scripts/run_experiment_matrix.sh exp001

# 查看实验列表
bash scripts/run_experiment_matrix.sh list

# 监控训练
tail -f logs/experiment_matrix_2026/exp001_*.log

# 检查GPU状态
nvidia-smi

# 查看WandB日志
# 访问 https://wandb.ai/your-entity/uav-vla-experiment-matrix-2026

========================================
故障排除
========================================

问题1: 数据路径错误
解决: export DATA_PATH=/correct/path/

问题2: GPU内存不足
解决: 编辑配置文件，减小batch_size或增加gradient_accumulation_steps

问题3: 依赖缺失
解决: pip install <missing-package>

问题4: 训练中断
解决: 重新运行相同命令，会从最近的checkpoint恢复

========================================
最佳实践
========================================

1. 先执行Priority 1实验，验证环境配置正确
2. 使用screen或tmux保持会话持久化
3. 定期检查WandB日志
4. 保存重要的checkpoint
5. 记录实验参数和结果

========================================
更多帮助
========================================

- 快速开始: QUICKSTART.md
- 完整上下文: CLAUDE_CONTEXT.md
- 部署指南: DEPLOYMENT_README.md
- 实验配置: starVLA/config/training/experiment_matrix_2026/README.md
EOF

# 8. 生成包信息摘要
echo "[8/8] 生成包信息摘要..."
cat > "$OUTPUT_DIR/PACKAGE_INFO.txt" << EOF
========================================
集群迁移包 v2.0 信息
Cluster Migration Package v2.0 Info
========================================

生成时间: $TIMESTAMP
包名称: ${OUTPUT_DIR}

========================================
包含内容
========================================

✓ 完整训练代码 (starVLA/)
✓ 24个实验配置文件
✓ 批量执行脚本
✓ 完整项目文档
✓ 快速开始指南
✓ ClaudeCode使用指南

========================================
实验矩阵
========================================

总实验数: 24
- Priority 1: 4个 (关键基线)
- Priority 2: 7个 (重要对比)
- Priority 3: 13个 (全面覆盖)

维度:
- VLM模型: 3种 (Qwen3-2B, Qwen3-4B, Qwen2.5-3B)
- Depth-Expert: 2种 (使用/不使用)
- 动作头: 2种 (GR00T, OFT)
- 动作模式: 2种 (PW, PWVA)

========================================
使用步骤
========================================

1. 传输到集群
   rsync -avz --progress ${OUTPUT_DIR}/ user@cluster:/path/

2. 设置环境
   conda create -n uav-vla python=3.10
   conda activate uav-vla
   pip install torch transformers accelerate peft datasets wandb hydra-core

3. 设置数据路径
   export DATA_PATH=/path/to/parquet_files/

4. 执行实验
   bash scripts/run_experiment_matrix.sh 1  # Priority 1

========================================
文件清单
========================================

$(find "$OUTPUT_DIR" -type f | wc -l) 个文件
$(find "$OUTPUT_DIR" -type d | wc -l) 个目录

主要文件:
- starVLA/config/training/experiment_matrix_2026/*.yaml (24个配置)
- scripts/run_experiment_matrix.sh (批量执行)
- QUICKSTART.md (快速开始)
- CLAUDE_CONTEXT.md (完整上下文)

========================================
预期结果
========================================

每个实验:
- 训练步数: 10000
- 评估间隔: 2000步
- 保存间隔: 2000步
- 预计时间: ~2-3小时/实验 (取决于GPU)

最佳配置预期:
- NDTW: 0.75-0.80
- ATE: <2.0m
- FDE: <2.5m

========================================
更多信息
========================================

查看 QUICKSTART.md 开始使用
查看 CLAUDECODE_GUIDE.txt 了解ClaudeCode用法
查看 CLAUDE_CONTEXT.md 了解完整项目背景
EOF

# 完成
echo ""
echo "=========================================="
echo "✓ 集群迁移包生成完成！"
echo "✓ Cluster Migration Package Generated!"
echo "=========================================="
echo ""
echo "包位置: $OUTPUT_DIR"
echo "包大小: $(du -sh "$OUTPUT_DIR" | cut -f1)"
echo ""
echo "下一步:"
echo "1. 传输到集群:"
echo "   rsync -avz --progress ${OUTPUT_DIR}/ user@cluster:/path/"
echo ""
echo "2. 在集群上使用:"
echo "   cd /path/${OUTPUT_DIR}"
echo "   bash scripts/run_experiment_matrix.sh list"
echo ""
echo "查看 ${OUTPUT_DIR}/QUICKSTART.md 了解更多"
echo "=========================================="

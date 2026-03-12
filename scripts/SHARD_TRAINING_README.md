# 数据集分片训练系统

将大型数据集（494GB）分成3个分片，每个分片约165GB，可以独立加载到/dev/shm进行训练。

## 系统架构

```
494GB数据集
    ↓ (打乱+分片)
┌─────────────┬─────────────┬─────────────┐
│  Shard 1    │  Shard 2    │  Shard 3    │
│  164.75GB   │  165.01GB   │  165.18GB   │
│  24 files   │  25 files   │  25 files   │
└─────────────┴─────────────┴─────────────┘
    ↓             ↓             ↓
  训练1         训练2         训练3
  (顺序执行，自动清理缓存)
```

## 已创建的分片

分片配置保存在: `/root/starVLA/scripts/dataset_shards/`

- **shard_1_of_3.json**: 24个文件，164.75GB
- **shard_2_of_3.json**: 25个文件，165.01GB
- **shard_3_of_3.json**: 25个文件，165.18GB
- **shards_summary.json**: 总体配置

分片特点：
- ✅ 数据已打乱（seed=42）
- ✅ 分片大小均衡（标准差0.18GB）
- ✅ 每个分片 < 240GB（/dev/shm限制）

## 使用方法

### 方法1: 训练单个分片（测试用）

```bash
# 训练第1个分片
python scripts/train_shard.py \
    --config starVLA/config/training/experiment_matrix_2026/exp005.yaml \
    --shard-id shard_1_of_3

# 训练第2个分片
python scripts/train_shard.py \
    --config starVLA/config/training/experiment_matrix_2026/exp005.yaml \
    --shard-id shard_2_of_3

# 训练第3个分片
python scripts/train_shard.py \
    --config starVLA/config/training/experiment_matrix_2026/exp005.yaml \
    --shard-id shard_3_of_3
```

### 方法2: 顺序训练所有分片（推荐）

```bash
# 编辑脚本，设置你的配置文件
vim scripts/train_all_shards.sh

# 修改 CONFIG_FILE 变量：
CONFIG_FILE="starVLA/config/training/experiment_matrix_2026/exp005.yaml"

# 运行所有分片训练
bash scripts/train_all_shards.sh
```

### 方法3: 并行训练多个分片（如果有多个GPU）

```bash
# GPU 0: 训练分片1
CUDA_VISIBLE_DEVICES=0 python scripts/train_shard.py \
    --config exp005.yaml \
    --shard-id shard_1_of_3 &

# GPU 1: 训练分片2
CUDA_VISIBLE_DEVICES=1 python scripts/train_shard.py \
    --config exp006.yaml \
    --shard-id shard_2_of_3 &

# 等待所有训练完成
wait
```

## 工作流程

### 单个分片的训练流程

```
1. 读取分片配置
   └─ 获取该分片的文件列表（24-25个文件）

2. 等待内存可用
   └─ 检查系统内存 < 400GB

3. 复制分片到/dev/shm
   ├─ 只复制该分片的文件（约165GB）
   ├─ 显示复制进度
   └─ 验证缓存大小

4. 修改训练配置
   ├─ data_dir → /dev/shm/uav_parquet_cache/exp_xxx_shard_1_of_3
   └─ streaming → false

5. 启动训练
   └─ 使用修改后的配置

6. 训练完成后清理
   ├─ 删除/dev/shm中的缓存
   └─ 释放165GB内存
```

## 优势

### vs 一次性加载全部数据
- ✅ 不需要扩展/dev/shm（固定240GB即可）
- ✅ 避免内存不足问题
- ✅ 每个分片独立，失败不影响其他分片

### vs 直接从CephFS读取
- ✅ 读取速度快100倍（/dev/shm vs CephFS）
- ✅ 避免CephFS并发瓶颈
- ✅ 训练稳定性更好

### vs 分批加载（动态切换）
- ✅ 实现更简单
- ✅ 每个分片是完整的训练任务
- ✅ 可以并行训练多个分片（多GPU）

## 数据打乱

数据已在分片时打乱（seed=42）：
- 74个文件随机分配到3个分片
- 使用贪心算法确保分片大小均衡
- 每个分片包含不同的数据分布

如果需要重新打乱：
```bash
python scripts/create_dataset_shards.py \
    --num-shards 3 \
    --seed 123  # 使用不同的随机种子
```

## 监控

### 实时监控内存和缓存

```bash
# 监控内存使用
watch -n 5 'free -h && echo "---" && df -h /dev/shm'

# 监控缓存目录
watch -n 5 'du -sh /dev/shm/uav_parquet_cache/*'

# 监控训练日志
tail -f /root/exp/shard_training_logs/shard_1_of_3_*.log
```

### 检查分片状态

```bash
# 查看分片配置
cat scripts/dataset_shards/shards_summary.json

# 查看单个分片详情
cat scripts/dataset_shards/shard_1_of_3.json
```

## 故障恢复

### 单个分片训练失败

```bash
# 清理残留缓存
python scripts/cache_manager.py cleanup

# 重新训练失败的分片
python scripts/train_shard.py \
    --config exp005.yaml \
    --shard-id shard_2_of_3
```

### 从checkpoint恢复

```bash
# 修改配置文件中的 resume_from_checkpoint
# 然后重新运行该分片的训练
python scripts/train_shard.py \
    --config exp005.yaml \
    --shard-id shard_2_of_3
```

## 性能预期

### 单个分片训练时间
- 数据加载: ~2-3分钟（165GB @ 1GB/s）
- 训练时间: 取决于配置（epochs, steps等）
- 缓存清理: ~10秒

### 总训练时间
- 3个分片顺序训练
- 每个分片独立完整训练
- 总时间 = 单分片时间 × 3

### 内存使用
- 缓存: ~165GB（/dev/shm）
- 训练: ~20GB（模型+梯度）
- 总计: ~185GB < 240GB（安全）

## 高级用法

### 自定义分片数量

```bash
# 分成5个分片（每个约99GB）
python scripts/create_dataset_shards.py --num-shards 5

# 分成2个分片（每个约247GB，超出/dev/shm限制！）
python scripts/create_dataset_shards.py --num-shards 2  # 不推荐
```

### 不打乱数据

```bash
python scripts/create_dataset_shards.py --no-shuffle
```

### 保留缓存（调试用）

```bash
python scripts/train_shard.py \
    --config exp005.yaml \
    --shard-id shard_1_of_3 \
    --no-cleanup
```

## 注意事项

1. **分片顺序**: 数据已打乱，分片顺序不影响训练效果
2. **checkpoint管理**: 每个分片生成独立的checkpoint
3. **评估**: 建议在所有分片训练完成后统一评估
4. **合并模型**: 如果需要，可以合并3个分片的checkpoint（需要额外实现）

## 示例：运行exp005实验

```bash
# 1. 确认分片已创建
ls -lh scripts/dataset_shards/

# 2. 编辑训练脚本
vim scripts/train_all_shards.sh
# 设置 CONFIG_FILE="starVLA/config/training/experiment_matrix_2026/exp005.yaml"

# 3. 启动训练（后台运行）
nohup bash scripts/train_all_shards.sh > shard_training.log 2>&1 &

# 4. 监控进度
tail -f shard_training.log

# 5. 查看单个分片日志
tail -f /root/exp/shard_training_logs/shard_1_of_3_*.log
```

## 技术支持

如有问题，请检查：
1. 分片配置: `scripts/dataset_shards/shards_summary.json`
2. 缓存状态: `python scripts/cache_manager.py list`
3. 内存使用: `free -h`
4. /dev/shm状态: `df -h /dev/shm`
5. 训练日志: `/root/exp/shard_training_logs/`

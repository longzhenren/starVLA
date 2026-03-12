# Parquet缓存管理系统

自动管理parquet文件在 `/dev/shm` 中的缓存，避免CephFS并发读取问题。

## 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                    实验队列管理器                              │
│              run_experiments_queue.sh                        │
│  - 管理多个实验的顺序执行                                       │
│  - 监控内存使用（限制400GB）                                    │
│  - 自动日志记录                                                │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│                  训练启动器（带缓存）                           │
│               train_with_cache.py                            │
│  - 自动预加载数据到/dev/shm                                    │
│  - 修改配置文件（关闭streaming）                                │
│  - 启动训练                                                    │
│  - 训练完成后自动清理                                           │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│                   缓存管理器                                   │
│                cache_manager.py                              │
│  - 检查内存和/dev/shm空间                                      │
│  - 复制parquet文件到/dev/shm                                  │
│  - 内存不足时等待                                              │
│  - 清理缓存                                                    │
└─────────────────────────────────────────────────────────────┘
```

## 核心功能

### 1. 自动缓存管理
- **预加载**: 训练前自动将parquet文件复制到 `/dev/shm`
- **内存监控**: 实时监控系统内存，超过400GB时等待
- **自动清理**: 训练完成后自动删除缓存，释放内存

### 2. 队列执行
- **顺序执行**: 多个实验按顺序执行，避免资源竞争
- **失败处理**: 单个实验失败不影响后续实验
- **日志记录**: 每个实验独立日志文件

### 3. 性能优化
- **关闭streaming**: 避免CephFS并发读取问题
- **内存文件系统**: `/dev/shm` 读取速度极快（内存速度）
- **空间检查**: 自动检查 `/dev/shm` 可用空间

## 使用方法

### 方法1: 单个实验（推荐用于测试）

```bash
# 基本使用
python scripts/train_with_cache.py \
    --config starVLA/config/training/experiment_matrix_2026/exp005.yaml

# 自定义内存限制
python scripts/train_with_cache.py \
    --config starVLA/config/training/experiment_matrix_2026/exp005.yaml \
    --max-memory 350

# 保留缓存（不自动清理）
python scripts/train_with_cache.py \
    --config starVLA/config/training/experiment_matrix_2026/exp005.yaml \
    --no-cleanup

# 仅测试缓存（不运行训练）
python scripts/train_with_cache.py \
    --config starVLA/config/training/experiment_matrix_2026/exp005.yaml \
    --dry-run
```

### 方法2: 批量实验队列（推荐用于生产）

```bash
# 1. 编辑队列脚本，添加你的实验配置
vim scripts/run_experiments_queue.sh

# 修改 EXPERIMENTS 数组：
EXPERIMENTS=(
    "/root/starVLA/starVLA/config/training/experiment_matrix_2026/exp005.yaml"
    "/root/starVLA/starVLA/config/training/experiment_matrix_2026/exp006.yaml"
    "/root/starVLA/starVLA/config/training/experiment_matrix_2026/exp007.yaml"
    "/root/starVLA/starVLA/config/training/experiment_matrix_2026/exp008.yaml"
)

# 2. 运行队列
bash scripts/run_experiments_queue.sh

# 3. 查看日志
tail -f /root/exp/queue_logs/exp005_*.log
```

### 方法3: 手动缓存管理

```bash
# 查看当前缓存
python scripts/cache_manager.py list

# 手动创建缓存
python scripts/cache_manager.py copy \
    --source /root/shared-nvme/zhangzhibo/uav-flow3/data \
    --cache-name my_cache

# 手动清理缓存
python scripts/cache_manager.py cleanup --cache-name my_cache

# 清理所有缓存
python scripts/cache_manager.py cleanup

# 测试内存状态
python scripts/cache_manager.py test
```

## 配置说明

### 实验配置文件要求

你的实验配置文件（如 `exp005.yaml`）需要包含：

```yaml
experiment:
  name: exp005  # 实验名称（用于缓存命名）

data:
  data_dir: /root/shared-nvme/zhangzhibo/uav-flow3/data  # 源数据目录
  streaming: true  # 会被自动改为false
  # ... 其他配置
```

### 内存限制配置

```bash
# 在 run_experiments_queue.sh 中修改
MAX_MEMORY_GB=400  # 最大内存使用（GB）

# 或在命令行指定
python scripts/train_with_cache.py --config xxx.yaml --max-memory 350
```

## 工作流程

### 单个实验的完整流程

```
1. 启动训练启动器
   ├─ 读取实验配置
   └─ 提取源数据路径

2. 缓存管理器检查
   ├─ 检查/dev/shm可用空间
   ├─ 检查系统内存使用
   └─ 等待内存可用（如果超过限制）

3. 复制数据到/dev/shm
   ├─ 复制所有.parquet文件
   ├─ 保持目录结构
   └─ 显示复制进度

4. 修改配置文件
   ├─ data.data_dir → /dev/shm/uav_parquet_cache/exp_xxx
   └─ data.streaming → false

5. 启动训练
   └─ 使用修改后的配置

6. 训练完成后清理
   ├─ 删除/dev/shm中的缓存
   └─ 释放内存
```

## 监控和调试

### 实时监控

```bash
# 监控内存使用
watch -n 5 'free -h && echo "---" && df -h /dev/shm'

# 监控缓存目录
watch -n 5 'du -sh /dev/shm/uav_parquet_cache/*'

# 监控训练日志
tail -f /root/exp/queue_logs/exp005_*.log

# 监控GPU使用
watch -n 5 nvidia-smi
```

### 调试模式

```bash
# 仅测试缓存创建（不运行训练）
python scripts/train_with_cache.py \
    --config exp005.yaml \
    --dry-run

# 查看详细日志
python scripts/train_with_cache.py \
    --config exp005.yaml \
    2>&1 | tee debug.log
```

### 常见问题排查

**问题1: /dev/shm空间不足**
```bash
# 检查/dev/shm大小
df -h /dev/shm

# 清理旧缓存
python scripts/cache_manager.py cleanup

# 增加/dev/shm大小（需要root权限）
sudo mount -o remount,size=500G /dev/shm
```

**问题2: 内存持续等待**
```bash
# 检查当前内存使用
free -h

# 查看哪些进程占用内存
ps aux --sort=-%mem | head -20

# 手动清理缓存
python scripts/cache_manager.py cleanup
```

**问题3: 训练失败但缓存未清理**
```bash
# 手动清理所有缓存
python scripts/cache_manager.py cleanup

# 或使用--no-cleanup保留缓存用于调试
python scripts/train_with_cache.py --config xxx.yaml --no-cleanup
```

## 性能对比

### CephFS直接读取 vs /dev/shm缓存

| 指标 | CephFS | /dev/shm | 提升 |
|------|--------|----------|------|
| 读取速度 | ~100 MB/s | ~10 GB/s | 100x |
| 并发读取 | 严重冲突 | 无冲突 | ∞ |
| 延迟 | 10-50ms | <1ms | 50x |
| 稳定性 | 不稳定 | 稳定 | ✓ |

### 内存使用

- **数据大小**: ~70GB (4个parquet文件)
- **缓存开销**: ~70GB (1:1)
- **训练内存**: ~20GB (模型+梯度)
- **总内存**: ~90GB per实验

## 最佳实践

### 1. 实验规划
- 每次运行4-5个实验（90GB × 4 = 360GB < 400GB）
- 大实验单独运行
- 使用队列脚本自动管理

### 2. 数据准备
- 确保源数据在CephFS上完整
- 定期检查parquet文件完整性
- 使用 `--dry-run` 测试缓存创建

### 3. 监控
- 使用 `watch` 命令实时监控
- 定期检查日志文件
- 设置内存告警（可选）

### 4. 清理
- 训练完成后自动清理（默认）
- 定期手动清理 `/dev/shm`
- 保留重要实验的缓存用于复现

## 示例：运行exp005-008实验

```bash
# 1. 确认配置文件存在
ls -lh starVLA/config/training/experiment_matrix_2026/exp00{5..8}.yaml

# 2. 编辑队列脚本
vim scripts/run_experiments_queue.sh
# 确认 EXPERIMENTS 数组包含 exp005-008

# 3. 启动队列（后台运行）
nohup bash scripts/run_experiments_queue.sh > queue.log 2>&1 &

# 4. 监控进度
tail -f queue.log

# 5. 查看单个实验日志
tail -f /root/exp/queue_logs/exp005_*.log

# 6. 监控资源使用
watch -n 10 'free -h && echo "---" && df -h /dev/shm && echo "---" && nvidia-smi'
```

## 注意事项

1. **内存限制**: 确保系统总内存 > 400GB
2. **/dev/shm大小**: 确保 `/dev/shm` 至少有100GB可用空间
3. **并发限制**: 不要同时运行多个队列脚本
4. **数据完整性**: 训练前验证源数据完整
5. **日志保留**: 定期清理旧日志文件

## 故障恢复

### 实验中断恢复

```bash
# 1. 清理残留缓存
python scripts/cache_manager.py cleanup

# 2. 检查checkpoint
ls -lh /root/exp/exp005_fixed/checkpoints/

# 3. 从checkpoint恢复训练
# 修改配置文件中的 resume_from_checkpoint 路径
# 然后重新运行
python scripts/train_with_cache.py --config exp005.yaml
```

### 系统重启后

```bash
# /dev/shm会被清空，需要重新创建缓存
# 直接运行训练脚本即可，会自动创建缓存
python scripts/train_with_cache.py --config exp005.yaml
```

## 技术支持

如有问题，请检查：
1. 日志文件: `/root/exp/queue_logs/`
2. 缓存状态: `python scripts/cache_manager.py list`
3. 内存使用: `free -h`
4. /dev/shm状态: `df -h /dev/shm`

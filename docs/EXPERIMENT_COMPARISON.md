# UAV-VLA实验对比：Baseline vs Memory-Context

## 实验组概览

| 实验组 | 配置文件 | 模型框架 | 数据加载器 | 核心特性 |
|--------|---------|---------|-----------|---------|
| **Baseline** | `uav_vla_hf.yaml` | `QwenGR00T` | `hf_uav_dataset.py` | 单帧无状态预测 |
| **Memory-Context** | `uav_vla_memory.yaml` | `QwenGR00TMemory` | `hf_uav_dataset_memory.py` | 多帧历史记忆 |

---

## 架构对比

### Baseline（当前运行中）

```
输入：单帧样本
├── image: [PIL.Image]           # 当前观测
├── lang: "Move to tree"         # 目标描述
├── state: [1, 9]                # 当前PVA状态
└── action: [horizon, 9]         # 未来动作标签

处理流程：
image + lang → VLM → hidden [B, L, 2048]
                        ↓
            hidden + state → FlowMatching → 预测动作 [B, 5, 9]

上下文来源：
✓ 当前state [1,9] - 唯一的"记忆"
✓ 视觉空间信息（单帧）
✓ 目标语义（instruction）
✗ 无历史帧
✗ 无历史动作
✗ 无进度信息
```

### Memory-Context（新实验组）

```
输入：带历史的样本
├── image: [PIL.Image]           # 当前观测
├── lang: "Move to tree"         # 目标描述
├── state: [1, 9]                # 当前状态
├── action: [horizon, 9]         # 未来动作标签
└── history:                     # 历史上下文（新增）
    ├── images: List[PIL.Image]  # 历史N帧图像
    ├── states: [N, 9]           # 历史状态序列
    ├── actions: [N-1, 9]        # 历史动作序列
    ├── relative_poses: [N, 4]   # 相对位姿 (dx,dy,dz,dyaw)
    └── length: int              # 实际历史长度

处理流程：
1. 当前帧编码：
   image + lang → VLM → current_hidden [B, L, 2048]

2. 历史帧编码：
   history_images[N] → VLM → history_features [B, N, 2048]
                                    ↓
   history_features + relative_poses → TemporalTransformer
                                    ↓
                            history_context [B, 2048]

3. 融合：
   fused = concat(current_hidden, history_context) → [B, L+1, 2048]

4. 预测：
   fused + state → FlowMatching → 预测动作 [B, 5, 9]

上下文来源：
✓ 当前state [1,9]
✓ 视觉空间信息（单帧）
✓ 目标语义（instruction）
✓ 历史N帧图像（新增）
✓ 历史状态序列（新增）
✓ 相对位姿编码（新增）
✓ 时序Transformer建模（新增）
```

---

## 关键组件对比

### 1. 数据加载器

| 特性 | Baseline | Memory-Context |
|------|----------|----------------|
| 类名 | `HFUAVDataset` | `HFUAVMemoryDataset` |
| 历史缓存 | ❌ 无 | ✅ `HistoryBuffer` |
| 相对位姿 | ❌ 无 | ✅ 自动计算 |
| 输出字段 | 6个 | 11个（+5个历史字段） |

### 2. 模型架构

| 组件 | Baseline | Memory-Context |
|------|----------|----------------|
| VLM | Qwen2.5-VL-3B | Qwen2.5-VL-3B |
| 历史编码器 | ❌ 无 | ✅ TemporalTransformer |
| 上下文融合 | ❌ 无 | ✅ Concat fusion |
| Action Model | FlowMatching | FlowMatching |

### 3. 训练配置

| 参数 | Baseline | Memory-Context |
|------|----------|----------------|
| Batch size | 1 | 1 |
| LoRA rank | 8 | 8 |
| Hidden dim | 512 | 512 |
| History length | - | 4 |
| 可训练参数 | ~84M | ~90M（+历史编码器） |

---

## HistoryBuffer机制

```python
class HistoryBuffer:
    """历史信息缓存器"""

    缓存内容：
    - images: deque[PIL.Image]      # 最近N帧图像
    - states: deque[np.ndarray]     # 最近N帧状态
    - actions: deque[np.ndarray]    # 最近N-1步动作
    - poses: deque[np.ndarray]      # 最近N帧位姿

    核心功能：
    1. add(image, state, action)    # 添加新帧
    2. get_relative_poses()         # 计算相对位姿
    3. get_history()                # 获取完整历史
    4. clear()                      # 清空缓存

    相对位姿计算：
    reference_pose = first_frame_pose  # 参考帧
    for each frame:
        dx = pose.x - reference.x
        dy = pose.y - reference.y
        dz = pose.z - reference.z
        dyaw = normalize_angle(pose.yaw - reference.yaw)
        relative_pose = [dx, dy, dz, dyaw]
```

---

## TemporalTransformer编码器

```python
class TemporalTransformerEncoder:
    """时序Transformer：处理历史帧序列"""

    输入：
    - history_features: [B, N, 2048]    # 历史帧VLM特征
    - relative_poses: [B, N, 4]         # 相对位姿
    - attention_mask: [B, N]            # 有效帧mask

    处理流程：
    1. input_proj: 2048 → 512
    2. pose_encoder: 4 → 512
    3. fusion: features + pose_emb
    4. transformer: 2层，8头
    5. pooling: mean pooling (考虑mask)
    6. output_proj: 512 → 2048

    输出：
    - history_context: [B, 2048]        # 聚合的历史上下文
```

---

## 使用方法

### 运行Baseline实验（当前）

```bash
# 已在运行中
python -m starVLA.training.train_uav_vla \
    --config_yaml starVLA/config/training/uav_vla_hf.yaml
```

### 运行Memory-Context实验（新）

```bash
# 启动带记忆的训练
python -m starVLA.training.train_uav_vla \
    --config_yaml starVLA/config/training/uav_vla_memory.yaml
```

---

## 预期效果对比

### Baseline优势
- ✅ 简单、快速、易训练
- ✅ 内存占用小
- ✅ 适合短期预测任务

### Memory-Context优势
- ✅ 利用历史信息，更好的长期规划
- ✅ 相对位姿编码，空间感知更强
- ✅ 时序建模，轨迹连贯性更好
- ✅ 适合复杂导航任务

### Memory-Context劣势
- ⚠️ 训练速度慢（需编码历史帧）
- ⚠️ 内存占用大（缓存历史）
- ⚠️ 冷启动问题（初始无历史）

---

## 后续改进方向

### 1. 相对位置和姿态提取（待完善）
```python
# 当前：简单的相对位姿 (dx, dy, dz, dyaw)
# 改进：
- 旋转矩阵变换（考虑完整的3D旋转）
- 速度方向对齐
- 加速度方向对齐
- 轨迹曲率特征
```

### 2. 历史知识融合（待完善）
```python
# 当前：简单的concat fusion
# 改进：
- Cross-attention fusion
- Gated fusion
- Hierarchical fusion (short-term + long-term)
```

### 3. 自适应历史长度
```python
# 当前：固定N=4帧
# 改进：
- 根据任务复杂度动态调整
- 根据轨迹阶段调整（起始/中间/结束）
```

---

## 文件清单

### Baseline实验
- 配置：`starVLA/config/training/uav_vla_hf.yaml`
- 模型：`starVLA/model/framework/QwenGR00T.py`
- 数据：`starVLA/dataloader/hf_uav_dataset.py`

### Memory-Context实验
- 配置：`starVLA/config/training/uav_vla_memory.yaml`
- 模型：`starVLA/model/framework/QwenGR00TMemory.py`
- 数据：`starVLA/dataloader/hf_uav_dataset_memory.py`

---

## 实验记录

| 实验ID | 配置 | 状态 | Loss | NDTW | 备注 |
|--------|------|------|------|------|------|
| baseline_exp001 | uav_vla_hf.yaml | 运行中 | 下降中 | - | 单帧baseline |
| memory_exp001 | uav_vla_memory.yaml | 待运行 | - | - | 4帧历史 |

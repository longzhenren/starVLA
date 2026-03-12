# UAV轨迹数据集构建与上传指南

## 概述

本文档说明如何使用 `build_frame_dataset.py` 脚本将UAV轨迹数据构建为帧级别的数据集，并直接上传到HuggingFace Hub。

## 数据集格式

### 新格式（帧级别）

每一帧作为独立样本，包含以下字段：

| 字段 | 类型 | 说明 |
|------|------|------|
| `task_id` | String | 轨迹名称（如 "2025-03-14_21-18-21_log"） |
| `frame_idx` | int32 | 帧索引（从0开始） |
| `rgb_image` | Image | RGB图像 |
| `depth_image` | Image | 深度图像 |
| `json` | String | JSON字符串，包含该帧的元数据 |

### JSON元数据结构

每一帧的JSON字段包含：

```json
{
  "trajectory_name": "轨迹名称",
  "instruction": "指令文本",
  "instruction_unified": "统一指令",
  "target_description": "目标描述",
  "timestamp": 0.0,
  "first_frame": {
    "time": 0.0,
    "pos": [x, y, z],
    "att": [w, x, y, z],
    "euler": [roll, yaw, pitch],
    "linvel": [vx, vy, vz],
    "angvel": [wx, wy, wz],
    "linacc": [ax, ay, az]
  },
  "trajectory": {
    "pos": [x, y, z],
    "att": [w, x, y, z],
    "euler": [roll, yaw, pitch],
    "linvel": [vx, vy, vz],
    "angvel": [wx, wy, wz],
    "linacc": [ax, ay, az]
  },
  "delta": {
    "pos": [dx, dy, dz],
    "att": [dw, dx, dy, dz],
    "euler": [droll, dyaw, dpitch],
    "linvel": [dvx, dvy, dvz],
    "angvel": [dwx, dwy, dwz],
    "linacc": [dax, day, daz]
  }
}
```

## 源数据结构

轨迹数据应该按以下结构组织：

```
source_dir/
├── 2025-03-14_21-18-21_log/
│   ├── 2025-03-14_21-18-21_log.json
│   └── offline_images/
│       ├── images/
│       │   ├── 0000.png
│       │   ├── 0001.png
│       │   └── ...
│       └── depths/
│           ├── 0000.png
│           ├── 0001.png
│           └── ...
├── 2025-03-14_21-21-25_log/
│   └── ...
└── ...
```

每个轨迹目录必须包含：
- `{trajectory_name}.json`：轨迹元数据文件
- `offline_images/images/`：RGB图像目录
- `offline_images/depths/`：深度图像目录（可选）

## 环境要求

### Python依赖

```bash
pip install datasets pillow huggingface_hub
```

### HuggingFace认证

需要先登录HuggingFace账号：

```bash
huggingface-cli login
```

或者设置环境变量：

```bash
export HF_TOKEN="your_token_here"
```

## 使用方法

### 脚本位置

脚本文件：`build_frame_dataset.py`

### 基本用法

```bash
python build_frame_dataset.py \
  --source-dir <源数据目录> \
  --repo-id <HF仓库ID> \
  --cache-dir <缓存目录>
```

### 参数说明

| 参数 | 必需 | 说明 |
|------|------|------|
| `--source-dir` | 是 | 源数据目录路径 |
| `--repo-id` | 是 | HuggingFace Hub仓库ID（如 "username/dataset-name"） |
| `--cache-dir` | 否 | 自定义缓存目录（推荐使用以避免冲突） |
| `--shard-config` | 否 | 分片配置文件路径（如果只处理部分轨迹） |
| `--max-trajectories` | 否 | 最大轨迹数量（0表示全部，用于测试） |
| `--private` | 否 | 创建私有数据集（默认为公开） |

### 示例命令

#### 1. 测试构建（处理10个轨迹）

```bash
python build_frame_dataset.py \
  --source-dir K:/collected_obj_020523 \
  --repo-id AmurBear/uav-flow3 \
  --cache-dir C:/tmp/hf_cache \
  --max-trajectories 10
```

#### 2. 完整构建（处理所有轨迹）

```bash
python build_frame_dataset.py \
  --source-dir K:/collected_obj_020523 \
  --repo-id AmurBear/uav-flow3 \
  --cache-dir C:/tmp/hf_cache
```

#### 3. 创建私有数据集

```bash
python build_frame_dataset.py \
  --source-dir K:/collected_obj_020523 \
  --repo-id AmurBear/uav-flow3-private \
  --cache-dir C:/tmp/hf_cache \
  --private
```

## 构建流程

脚本执行以下步骤：

1. **扫描轨迹目录**：遍历源目录，找到所有轨迹
2. **逐帧生成样本**：
   - 读取轨迹JSON元数据
   - 加载RGB图像和深度图像
   - 为每一帧创建独立样本
   - 构建JSON元数据字符串
3. **创建数据集**：使用生成器模式创建HuggingFace Dataset
4. **自动转换为Parquet**：数据集自动打包为Parquet格式
5. **直接上传到HF Hub**：使用 `push_to_hub` 方法上传

## 性能特点

- **内存效率**：使用生成器模式，逐帧处理，避免一次性加载所有数据
- **磁盘效率**：直接上传到HF Hub，最小化本地磁盘写入
- **压缩效率**：Parquet格式提供高效压缩，减少存储空间
- **上传速度**：测试显示上传速度约15-20MB/s

## 测试结果

### 测试配置
- 轨迹数量：10个
- 总帧数：568帧
- 数据集大小：242MB（Parquet压缩后）
- 构建时间：约1分钟
- 上传时间：约22秒

### 预估（全量数据）
- 轨迹数量：3004个
- 预估帧数：50-60万帧（假设平均每个轨迹约200帧）
- 预估大小：60-80GB（Parquet压缩后）

## 在另一台机器上使用

### 步骤1：准备环境

```bash
# 安装依赖
pip install datasets pillow huggingface_hub

# 登录HuggingFace
huggingface-cli login
```

### 步骤2：复制脚本

将 `build_frame_dataset.py` 复制到目标机器。

### 步骤3：准备数据

确保轨迹数据按照上述结构组织。

### 步骤4：运行构建

```bash
# 先测试少量轨迹
python build_frame_dataset.py \
  --source-dir /path/to/trajectories \
  --repo-id your-username/dataset-name \
  --cache-dir /tmp/hf_cache \
  --max-trajectories 10

# 确认测试成功后，处理所有轨迹
python build_frame_dataset.py \
  --source-dir /path/to/trajectories \
  --repo-id your-username/dataset-name \
  --cache-dir /tmp/hf_cache
```

## 常见问题

### Q1: 如何检查上传是否成功？

访问 HuggingFace Hub 页面：`https://huggingface.co/datasets/{repo-id}`

### Q2: 如何处理大量轨迹？

建议先用 `--max-trajectories 10` 测试，确认格式正确后再处理全部。

### Q3: 如何恢复中断的上传？

脚本会自动处理上传失败的情况。如果上传中断，重新运行脚本即可。

### Q4: 如何修改数据集格式？

编辑 `build_frame_dataset.py` 中的 `generate_frame_samples` 函数和 `features` 定义。

### Q5: 缓存目录有什么用？

缓存目录用于存储HuggingFace Datasets的临时文件，避免与其他项目冲突。

## 注意事项

1. **磁盘空间**：确保有足够的磁盘空间用于缓存（约为数据集大小的2-3倍）
2. **网络连接**：上传需要稳定的网络连接，建议在网络良好时进行
3. **HF Token**：确保HF Token有写入权限
4. **数据完整性**：上传前确认所有轨迹数据完整（JSON文件和图像文件都存在）
5. **格式一致性**：确保所有轨迹的JSON格式一致

## 脚本源码

脚本文件：`build_frame_dataset.py`

关键函数：
- `generate_frame_samples()`：生成器函数，逐帧yield样本
- `build_and_upload_dataset()`：构建数据集并上传到HF Hub

## 联系方式

如有问题，请参考：
- HuggingFace Datasets文档：https://huggingface.co/docs/datasets
- HuggingFace Hub文档：https://huggingface.co/docs/hub

## V2 Dataloader 训练数据构建 (推荐)

如果目标是构建 V2 Dataloader (`hf_uav_dataset_v2.py`) 所需的 `meta_10hz/` + `index_map` 格式，请使用以下流程：

### ⚠️ Euler 顺序约定

所有 euler 字段的维度顺序为 **[roll, yaw, pitch]**（不是标准的 [roll, pitch, yaw]），
这与训练数据和 V2 Dataloader 一致。详见 `docs/BUGFIX_V2_PIPELINE.md` 第 1.1 节。

### 构建流程

```bash
# 步骤 1: CSV → 轨迹 JSON (交换 pitch/yaw)
python datacollect0204/convert_v6_data.py <collected_dir> <source_csv_dir>

# 步骤 2: 轨迹 JSON → V2 Dataloader 格式
python datacollect0204/restructure_dataset.py \
  --input-dir <collected_dir> \
  --output-dir <training_data_dir> \
  --hz 10 \
  --history-window 4 \
  --future-horizon 16 \
  --link-images

# 步骤 3: 验证
python datacollect0204/verify_full_pipeline.py
```

### 输出结构

```
<training_data_dir>/
├── meta_10hz/                  # 每条轨迹一个 JSON
│   ├── 2025-03-14_14-46-22_log.json
│   └── ...
├── images/                     # 图像 (符号链接或拷贝)
│   ├── 2025-03-14_14-46-22_log/
│   │   ├── 000000.jpg
│   │   └── ...
│   └── ...
├── index_map_10hz.json         # 全局样本索引
└── stats_delta_10hz.json       # 归一化统计量
```

### Per-frame Meta 格式

```json
[
  {
    "frame_idx": 0,
    "timestamp": 9.9,
    "pos": [x, y, z],
    "att": [roll, yaw, pitch],
    "linvel": [vx, vy, vz],
    "linacc": [ax, ay, az]
  },
  ...
]
```

## 更新日志

- 2026-03-06：添加 V2 Dataloader 构建流程, restructure_dataset.py, euler 顺序修复
- 2026-03-06：修复 convert_v6_data.py euler 输出为 [roll, yaw, pitch]
- 2026-02-09：创建初始版本，实现帧级别数据集格式
- 测试构建成功：10个轨迹，568帧，242MB

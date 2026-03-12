# Mode B Evaluation with Ground Truth and Asset Support

完整的Mode B评估系统，集成验证集ground truth数据和动态asset加载功能。

## 功能特性

1. **Ground Truth数据加载**
   - 从验证集JSON自动加载任务配置
   - 自动处理delta和时间逻辑（局部坐标系转换）
   - 支持224个验证集任务

2. **动态Asset管理**
   - 基于v6的DynamicAssetManager逻辑
   - 从instruction自动解析asset类型（dog, car等）
   - 随机选择asset文件
   - 任务开始前加载，完成后自动清理

3. **nDTW评估**
   - 使用ground truth轨迹计算nDTW分数
   - 对齐UAV-Flow-Eval评估标准

4. **Lockstep控制**
   - 推理期间暂停仿真（严格时间对齐）
   - 支持direct和HTTP两种推理模式

## 目录结构

```
scripts/eval_with_gt/
├── gt_loader.py           # Ground truth数据加载器
├── asset_manager.py       # Asset管理器
├── eval_with_gt.py        # 集成评估器
├── run_gt_eval.sh         # 启动脚本
├── add_delete_usd.py      # USD工具（从v6复制）
└── new_asset/             # Asset资源目录
    └── new_asset/
        ├── car1-4.usd     # 车辆模型
        └── dog1-14.usd    # 人物/狗模型
```

## 使用方法

### 1. 单任务评估

```bash
bash scripts/eval_with_gt/run_gt_eval.sh \
    --checkpoint outputs/phase3_compare_6k/checkpoints/best_model \
    --task 2025-03-30_11-49-14
```

### 2. 批量评估（前10个任务）

```bash
bash scripts/eval_with_gt/run_gt_eval.sh \
    --checkpoint outputs/phase3_compare_6k/checkpoints/best_model \
    --batch \
    --max-tasks 10
```

### 3. 批量评估（全部224个任务）

```bash
bash scripts/eval_with_gt/run_gt_eval.sh \
    --checkpoint outputs/phase3_compare_6k/checkpoints/best_model \
    --batch
```

### 4. HTTP推理模式

```bash
bash scripts/eval_with_gt/run_gt_eval.sh \
    --server-url http://localhost:8000/predict \
    --task 2025-03-30_11-49-14
```

## 参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--checkpoint` | 模型checkpoint路径（direct inference） | - |
| `--server-url` | HTTP推理服务器URL（deployment mode） | - |
| `--task` | 单个任务名称（不含.json后缀） | - |
| `--batch` | 批量评估模式 | - |
| `--max-tasks` | 最大任务数量（0=全部） | 0 |
| `--max-steps` | 每个任务的最大控制步数 | 50 |
| `--disable-lockstep` | 禁用lockstep模式 | false |
| `--output` | 结果输出文件 | outputs/gt_evaluation/results.json |
| `--image-base` | PegasusSimulator HTTP地址 | http://127.0.0.1:8081 |

## 验证集数据格式

验证集JSON已拷贝到本地 `scripts/eval_with_gt/eval_json_data/`，包含224个任务。系统默认使用本地数据，无需外部依赖。

每个JSON文件格式：
```json
{
  "instruction": "Turn to the direction of the person.",
  "instruction_unified": "Turn to the direction of the person.",
  "use_obj": 1,
  "initial_pos": [-608.855, 1270.567, 128.141, 0.0, 61.389, 0.0],
  "end_pos": [-608.855, 1270.567, 128.141, 0, 31.704, 0],
  "target_pos": [-202.882, -1019.796, 128.141, 0.0, 0.0, 0.0],
  "reference": {
    "trajectory": [
      [-6.08855, -12.70567, 1.28141, 0.0, 0.0, -2.1107],
      ...
    ]
  }
}
```

字段说明：
- `instruction`: 任务指令
- `use_obj`: 是否需要物体（0/1）
- `initial_pos`: 初始位置 [x, y, z, roll, pitch, yaw]（厘米）
- `target_pos`: 目标位置（物体位置，如果use_obj=1）
- `reference.trajectory`: 参考轨迹 [[x, y, z, roll, pitch, yaw], ...]（米）

## Asset加载逻辑

对于 `use_obj=1` 的任务：

1. **解析asset类型**：从instruction提取关键词
   - "dog", "person", "human" → dog模型
   - "car", "vehicle", "automobile" → car模型

2. **随机选择asset**：从对应类型的USD文件中随机选择
   - dog: dog1.usd ~ dog14.usd
   - car: car1.usd ~ car4.usd

3. **加载asset**：在teleport之前通过HTTP API加载到场景
   - 位置：target_pos（物体位置）
   - z坐标：0.0（地面）

4. **清理asset**：任务完成后自动删除

## 评估结果

单任务评估输出：
```
EVALUATION RESULT
================================================================================
Task: 2025-03-30_11-49-14
Success: True
Final Distance: 0.35m
Steps: 25
nDTW Score: 0.7856
Use Object: 1
Asset Loaded: True
================================================================================
```

批量评估输出：
```
BATCH EVALUATION RESULTS
================================================================================
Total Tasks: 224
Successful: 180 (80.4%)
With Object: 112
Without Object: 112
Average nDTW: 0.7234
================================================================================

Results saved to: outputs/gt_evaluation/results.json
```

## 依赖要求

1. **PegasusSimulator-5.1** 运行在 `http://127.0.0.1:8081`
2. **PX4 SITL** 配置并ready
3. **模型checkpoint** 或 **HTTP推理服务器**
4. **验证集数据** 位于 `/home/user/code_workspace/eval_json_gh_0217/`

## 自动处理的逻辑

1. **Delta转换**：将initial_pos作为原点，自动计算相对位置
2. **单位转换**：initial_pos/target_pos从厘米转换为米
3. **局部坐标系**：reference.trajectory自动转换为局部坐标系
4. **Asset管理**：自动加载和清理，无需手动干预

## 故障排查

### Asset加载失败
- 检查PegasusSimulator HTTP API是否可用
- 检查asset文件是否存在：`ls scripts/eval_with_gt/new_asset/new_asset/`
- 查看日志中的asset类型解析结果

### Ground Truth加载失败
- 检查验证集目录：`ls /home/user/code_workspace/eval_json_gh_0217/`
- 验证JSON格式是否正确
- 查看日志中的错误信息

### nDTW计算失败
- 确保轨迹数据不为空
- 检查轨迹格式是否正确
- 查看日志中的详细错误信息

## 开发者信息

- **Ground Truth Loader**: `gt_loader.py` - 224个任务，自动delta转换
- **Asset Manager**: `asset_manager.py` - 基于v6逻辑，HTTP API通信
- **Integrated Evaluator**: `eval_with_gt.py` - 完整评估流程
- **Launch Script**: `run_gt_eval.sh` - 便捷启动脚本

---

# 中文详细操作指南

## 一、数据加载方式详解

### 1.1 Ground Truth数据加载

**数据来源**：本地 `scripts/eval_with_gt/eval_json_data/` 目录（224个验证集任务）

**加载流程**：
```python
# gt_loader.py 自动处理
from gt_loader import GroundTruthLoader

loader = GroundTruthLoader()  # 默认使用本地eval_json_data目录
task_data = loader.load_task("2025-03-30_11-49-14")
```

**自动处理逻辑**：
1. **单位转换**：initial_pos/target_pos从厘米转换为米
2. **坐标系转换**：以initial_pos为原点，转换为局部坐标系
3. **轨迹提取**：reference.trajectory自动转换为局部坐标系

**数据格式示例**：
```json
{
  "instruction": "Turn to the direction of the person.",
  "use_obj": 1,
  "initial_pos": [-608.855, 1270.567, 128.141, 0.0, 61.389, 0.0],
  "target_pos": [-202.882, -1019.796, 128.141, 0.0, 0.0, 0.0],
  "reference": {
    "trajectory": [
      [-6.08855, -12.70567, 1.28141, 0.0, 0.0, -2.1107],
      ...
    ]
  }
}
```

### 1.2 Asset资源加载

**资源位置**：`scripts/eval_with_gt/new_asset/new_asset/`

**可用模型**：
- dog1.usd ~ dog14.usd（人物/狗模型，14个）
- car1.usd ~ car4.usd（车辆模型，4个）

**加载逻辑**：
```python
# asset_manager.py 自动处理
from asset_manager import AssetManager

manager = AssetManager()
# 从instruction解析asset类型
asset_type = manager._parse_asset_type("Turn to the direction of the person.")
# 结果: "dog"

# 随机选择asset文件并加载到场景
success = manager.load_asset_for_task(instruction, position)
```

**关键词映射规则**：
- "dog", "person", "human" → dog模型
- "car", "vehicle", "automobile" → car模型

### 1.3 评估数据流

```
验证集JSON → GroundTruthLoader → 局部坐标系转换
                                    ↓
                            GTEvaluator.evaluate_task_with_gt()
                                    ↓
                    ┌───────────────┴───────────────┐
                    ↓                               ↓
            AssetManager                    LockstepEvaluator
         (加载/清理物体)                    (执行控制+推理)
                    ↓                               ↓
            HTTP API调用                      模型推理
         (add/delete asset)              (checkpoint或HTTP)
                    ↓                               ↓
                    └───────────────┬───────────────┘
                                    ↓
                            nDTW计算 + 结果输出
```

## 二、环境配置

### 2.1 启动PegasusSimulator

**默认配置**：
```bash
# PegasusSimulator默认运行在 http://127.0.0.1:8081
# 确保HTTP API可用
curl http://127.0.0.1:8081/health
```

**自定义地址**（使用`--image-base`参数）：
```bash
# 如果PegasusSimulator运行在其他地址
bash scripts/eval_with_gt/run_gt_eval.sh \
    --checkpoint $CHECKPOINT \
    --task 2025-03-30_11-49-14 \
    --image-base http://192.168.1.100:9000
```

### 2.2 启动PX4 SITL

```bash
# 配置PX4连接
# 默认端口：udpout:127.0.0.1:14580
```

### 2.3 准备模型

**方式1：使用本地checkpoint**
```bash
CHECKPOINT="outputs/phase3_compare_6k/checkpoints/best_model"
```

**方式2：启动HTTP推理服务器**
```bash
python -m starVLA.deployment.serve --checkpoint $CHECKPOINT --port 8000
```

## 三、评估操作详解

### 3.1 单任务评估

**基本命令**：
```bash
bash scripts/eval_with_gt/run_gt_eval.sh \
    --checkpoint outputs/phase3_compare_6k/checkpoints/best_model \
    --task 2025-03-30_11-49-14
```

**输出示例**：
```
================================================================================
EVALUATION RESULT
================================================================================
Task: 2025-03-30_11-49-14
Success: True
Final Distance: 0.35m
Steps: 25
nDTW Score: 0.7856
Use Object: 1
Asset Loaded: True
================================================================================
```

### 3.2 批量评估

**评估前10个任务**：
```bash
bash scripts/eval_with_gt/run_gt_eval.sh \
    --checkpoint outputs/phase3_compare_6k/checkpoints/best_model \
    --batch \
    --max-tasks 10
```

**评估全部224个任务**：
```bash
bash scripts/eval_with_gt/run_gt_eval.sh \
    --checkpoint outputs/phase3_compare_6k/checkpoints/best_model \
    --batch
```

**输出示例**：
```
================================================================================
BATCH EVALUATION RESULTS
================================================================================
Total Tasks: 224
Successful: 180 (80.4%)
With Object: 112
Without Object: 112
Average nDTW: 0.7234
================================================================================

Results saved to: outputs/gt_evaluation/results.json
```

### 3.3 HTTP推理模式

**步骤1：启动推理服务器**
```bash
python -m starVLA.deployment.serve --checkpoint $CHECKPOINT --port 8000
```

**步骤2：使用HTTP模式评估**
```bash
bash scripts/eval_with_gt/run_gt_eval.sh \
    --server-url http://localhost:8000/predict \
    --task 2025-03-30_11-49-14
```

### 3.4 自定义PegasusSimulator地址

**场景1：PegasusSimulator运行在远程服务器**
```bash
bash scripts/eval_with_gt/run_gt_eval.sh \
    --checkpoint $CHECKPOINT \
    --task 2025-03-30_11-49-14 \
    --image-base http://192.168.1.100:8081
```

**场景2：PegasusSimulator使用非标准端口**
```bash
bash scripts/eval_with_gt/run_gt_eval.sh \
    --checkpoint $CHECKPOINT \
    --batch \
    --max-tasks 10 \
    --image-base http://127.0.0.1:9000
```

**场景3：直接调用Python脚本**
```bash
python3 scripts/eval_with_gt/eval_with_gt.py \
    --checkpoint $CHECKPOINT \
    --task 2025-03-30_11-49-14 \
    --image-base http://192.168.1.100:9000
```

## 四、评估指标说明

### 4.1 nDTW (Normalized Dynamic Time Warping)

**计算方法**：
```python
# 1. 将预测轨迹和GT轨迹转换为6D向量
pred_vec = [x, y, z, cos(roll), cos(yaw), cos(pitch)]
gt_vec = [x, y, z, cos(roll), cos(yaw), cos(pitch)]

# 2. 计算DTW距离
dtw_dist = dtw_distance(gt_vecs, pred_vecs)

# 3. 计算GT路径长度
gt_len = sum(||gt_vecs[i+1] - gt_vecs[i]||)

# 4. 归一化
ndtw_score = exp(-dtw_dist / gt_len)
```

**分数解读**：
- **0.9+**：优秀（轨迹高度吻合）
- **0.7-0.9**：良好（轨迹基本吻合）
- **0.5-0.7**：一般（轨迹有偏差）
- **<0.5**：较差（轨迹偏差较大）

### 4.2 其他指标

- **Success Rate**：最终距离<0.5m的任务比例
- **Final Distance**：最终位置与目标位置的欧氏距离（米）
- **Steps**：完成任务所需的控制步数

## 五、故障排查指南

### 5.1 Asset加载失败

**症状**：日志显示 `Asset loading failed`

**排查步骤**：
```bash
# 1. 检查PegasusSimulator HTTP API
curl http://127.0.0.1:8081/health

# 2. 检查asset文件是否存在
ls scripts/eval_with_gt/new_asset/new_asset/

# 3. 测试asset manager
python3 scripts/eval_with_gt/asset_manager.py
```

**常见原因**：
- PegasusSimulator未启动或HTTP API不可用
- Asset文件路径错误
- Instruction中的关键词无法识别

### 5.2 Ground Truth加载失败

**症状**：日志显示 `Task not found: xxx`

**排查步骤**：
```bash
# 1. 检查验证集目录
ls scripts/eval_with_gt/eval_json_data/

# 2. 验证JSON格式
python3 -c "import json; print(json.load(open('scripts/eval_with_gt/eval_json_data/2025-03-30_11-49-14.json')))"

# 3. 测试ground truth loader
python3 scripts/eval_with_gt/gt_loader.py
```

**常见原因**：
- 任务名称拼写错误
- JSON文件不存在或格式错误
- 文件权限问题

### 5.3 PX4连接失败

**症状**：日志显示 `No heartbeat received from PX4`

**排查步骤**：
```bash
# 1. 检查PX4 SITL是否运行
ps aux | grep px4

# 2. 检查端口连接
netstat -an | grep 14580

# 3. 查看PX4日志
```

**常见原因**：
- PX4 SITL未启动
- 端口配置错误
- 防火墙阻止连接

### 5.4 nDTW计算失败

**症状**：日志显示 `nDTW calculation failed`

**排查步骤**：
```bash
# 1. 检查scipy是否安装
python3 -c "import scipy; print(scipy.__version__)"

# 2. 安装scipy（如果未安装）
pip install scipy

# 3. 查看详细错误信息
python3 scripts/eval_with_gt/eval_with_gt.py --task xxx 2>&1 | grep nDTW
```

**常见原因**：
- scipy未安装
- 轨迹数据为空
- 轨迹格式不正确

### 5.5 HTTP地址配置错误

**症状**：Asset加载或图像获取失败

**解决方法**：
```bash
# 检查PegasusSimulator实际运行地址
netstat -tlnp | grep 8081

# 使用正确的地址重新运行
bash scripts/eval_with_gt/run_gt_eval.sh \
    --checkpoint $CHECKPOINT \
    --task 2025-03-30_11-49-14 \
    --image-base http://正确的地址:端口
```

## 六、高级用法

### 6.1 自定义评估脚本

```python
from gt_loader import GroundTruthLoader
from asset_manager import AssetManager
from eval_with_gt import GTEvaluator

# 初始化评估器
evaluator = GTEvaluator(
    checkpoint_path="path/to/checkpoint",
    gt_dir=None,  # 使用默认本地目录
    image_base="http://192.168.1.100:9000",  # 自定义HTTP地址
    enable_lockstep=True
)

# 初始化
evaluator.initialize()

# 评估单个任务
result = evaluator.evaluate_task_with_gt("2025-03-30_11-49-14", max_steps=50)
print(f"nDTW Score: {result['ndtw_score']:.4f}")

# 批量评估
results = evaluator.evaluate_batch(max_tasks=10, max_steps=50)
```

### 6.2 结果分析

```python
import json
import numpy as np

# 加载结果
with open("outputs/gt_evaluation/results.json") as f:
    results = json.load(f)

# 统计分析
ndtw_scores = [r["ndtw_score"] for r in results if r.get("ndtw_score")]
print(f"Mean nDTW: {np.mean(ndtw_scores):.4f}")
print(f"Std nDTW: {np.std(ndtw_scores):.4f}")
print(f"Min nDTW: {np.min(ndtw_scores):.4f}")
print(f"Max nDTW: {np.max(ndtw_scores):.4f}")

# 按use_obj分组
with_obj = [r for r in results if r.get("use_obj") == 1]
without_obj = [r for r in results if r.get("use_obj") == 0]
print(f"With Object: {len(with_obj)} tasks, nDTW={np.mean([r['ndtw_score'] for r in with_obj]):.4f}")
print(f"Without Object: {len(without_obj)} tasks, nDTW={np.mean([r['ndtw_score'] for r in without_obj]):.4f}")
```

### 6.3 只评估特定类型任务

```python
# 只评估有物体的任务
loader = GroundTruthLoader()
all_tasks = loader.list_available_tasks()
with_obj_tasks = [t for t in all_tasks if loader.load_task(t)["use_obj"] == 1]

evaluator = GTEvaluator(checkpoint_path="path/to/checkpoint")
evaluator.initialize()
results = evaluator.evaluate_batch(task_names=with_obj_tasks, max_steps=50)
```

## 七、常见问题FAQ

**Q1: 如何更换PegasusSimulator地址？**

A: 使用`--image-base`参数指定新地址：
```bash
--image-base http://192.168.1.100:9000
```

**Q2: 如何只评估有物体的任务？**

A: 修改`eval_with_gt.py`中的`evaluate_batch()`方法，添加过滤条件：
```python
task_names = [t for t in task_names if self.gt_loader.load_task(t)["use_obj"] == 1]
```

**Q3: 如何调整成功判定阈值？**

A: 修改`mode_b_lockstep_eval_complete.py`中的`SUCCESS_THRESHOLD`常量（默认0.5m）

**Q4: 如何禁用lockstep模式？**

A: 添加`--disable-lockstep`参数，但可能导致时间对齐问题

**Q5: 如何查看详细的调试信息？**

A: 查看`ts_log()`输出，或修改代码添加更多日志

**Q6: 评估结果保存在哪里？**

A: 默认保存在`outputs/gt_evaluation/results.json`，可通过`--output`参数自定义

**Q7: 如何验证系统是否正常工作？**

A: 运行测试脚本：
```bash
# 测试ground truth loader
python3 scripts/eval_with_gt/gt_loader.py

# 测试asset manager
python3 scripts/eval_with_gt/asset_manager.py
```

## 八、系统架构

### 8.1 代码结构

```
scripts/eval_with_gt/
├── gt_loader.py           # Ground truth数据加载器
├── asset_manager.py       # Asset管理器
├── eval_with_gt.py        # 集成评估器
├── run_gt_eval.sh         # 启动脚本
├── add_delete_usd.py      # USD工具
├── README.md              # 本文档
├── eval_json_data/        # 验证集JSON数据（224个文件）
└── new_asset/             # Asset资源目录
    └── new_asset/
        ├── car1-4.usd     # 车辆模型
        └── dog1-14.usd    # 人物/狗模型
```

### 8.2 关键类

**GroundTruthLoader**：
- `load_task(task_name)`: 加载任务数据
- `get_task_for_evaluation(task_name)`: 获取评估配置
- `_convert_to_local_frame()`: 坐标系转换

**AssetManager**：
- `load_asset_for_task(instruction, position)`: 加载asset
- `clear_all_assets()`: 清理所有asset
- `_parse_asset_type(instruction)`: 解析asset类型

**GTEvaluator**：
- `evaluate_task_with_gt(task_name, max_steps)`: 评估单个任务
- `evaluate_batch(task_names, max_steps, max_tasks)`: 批量评估
- `_calculate_ndtw()`: 计算nDTW分数

## 九、更新日志

- **2026-02-17**: 添加`--image-base`参数支持自定义HTTP地址
- **2026-02-17**: 更新为使用本地JSON数据（无外部依赖）
- **2026-02-16**: 完成ground truth和asset集成
- **2026-02-16**: 实现lockstep评估和nDTW计算


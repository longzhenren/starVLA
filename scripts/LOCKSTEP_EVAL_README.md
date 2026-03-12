# Mode B Lockstep Evaluation

## 概述 (Overview)

严格锁步闭环评估系统，用于修复Mode B评估中的时间对齐和坐标系问题，确保达到0.5m成功阈值。

Strict lockstep closed-loop evaluation system designed to fix timing alignment and coordinate system issues in Mode B evaluation, ensuring 0.5m success threshold is met.

## 关键修复 (Key Fixes)

### 1. 严格锁步执行 (Strict Lockstep Execution)
- **问题**: 模型推理期间仿真继续运行，导致时间不对齐
- **解决方案**: 推理前暂停仿真，推理后恢复仿真
- **实现**: `SimulationController` 类提供 `pause()` / `resume()` / `step()` 方法

**Problem**: Simulation continues during model inference, causing time misalignment
**Solution**: Pause simulation before inference, resume after inference
**Implementation**: `SimulationController` class with `pause()` / `resume()` / `step()` methods

### 2. 坐标系一致性 (Coordinate System Consistency)
- **问题**: 训练使用局部坐标系（第一帧为原点），评估可能使用不同坐标系
- **解决方案**: 使用 `CoordinateTransformer` 确保评估时使用与训练一致的局部坐标系
- **实现**: `CoordinateTransformer` 类提供 `global_to_local()` / `local_to_global()` 方法

**Problem**: Training uses local coordinates (first frame as origin), evaluation may use different coordinate system
**Solution**: Use `CoordinateTransformer` to ensure evaluation uses same local coordinate system as training
**Implementation**: `CoordinateTransformer` class with `global_to_local()` / `local_to_global()` methods

### 3. 推理时间追踪 (Inference Time Tracking)
- **问题**: 未考虑模型推理时间，导致控制延迟
- **解决方案**: 追踪每次推理时间，暂停仿真期间进行推理
- **实现**: 记录 `total_inference_time` 和 `num_inferences`，计算平均推理时间

**Problem**: Model inference time not accounted for, causing control delays
**Solution**: Track inference time for each step, perform inference while simulation is paused
**Implementation**: Track `total_inference_time` and `num_inferences`, calculate average inference time

### 4. 详细调试日志 (Detailed Debug Logging)
- **问题**: 难以诊断评估失败原因
- **解决方案**: 每一步记录详细的状态、预测、距离信息
- **实现**: 使用 `ts_log()` 记录每个步骤的详细信息

**Problem**: Difficult to diagnose evaluation failures
**Solution**: Log detailed state, prediction, and distance information for each step
**Implementation**: Use `ts_log()` to record detailed information for each step

### 5. 成功阈值 (Success Threshold)
- **保持**: 0.5m 成功阈值（用户要求）
- **不放宽**: 通过修复底层问题来达到阈值，而非降低标准

**Maintained**: 0.5m success threshold (user requirement)
**Not relaxed**: Fix underlying issues to meet threshold, rather than lowering standards

## 架构 (Architecture)

```
LockstepEvaluator
├── SimulationController      # 仿真暂停/恢复控制
│   ├── pause()               # 暂停仿真
│   ├── resume()              # 恢复仿真
│   └── step(num_steps)       # 单步执行
├── CoordinateTransformer     # 坐标系转换
│   ├── global_to_local()     # 全局→局部
│   ├── local_to_global()     # 局部→全局
│   └── get_relative_target() # 获取相对目标
├── MavlinkSetpointSender     # MAVLink控制
│   └── send_pva()            # 发送PVA指令
└── ModelInference            # 模型推理
    └── predict()             # 预测动作
```

## 控制流程 (Control Flow)

```
for each control step:
    1. [Lockstep] Pause simulation
    2. Fetch camera image
    3. Convert to local coordinates
    4. Model inference (timed)
    5. [Lockstep] Resume simulation
    6. Send MAVLink PVA command
    7. Wait control period (dt=0.2s)
    8. Get new state
    9. Check success (distance < 0.5m)
```

## 使用方法 (Usage)

### 单模型评估 (Single Model Evaluation)

```bash
# 使用锁步模式（默认）
bash scripts/run_lockstep_eval.sh \
    --checkpoint outputs/phase3_compare_6k/phase3_compare_6k/checkpoints/best_model

# 禁用锁步模式（对比测试）
bash scripts/run_lockstep_eval.sh \
    --checkpoint outputs/phase3_compare_6k/phase3_compare_6k/checkpoints/best_model \
    --disable-lockstep

# 自定义任务
bash scripts/run_lockstep_eval.sh \
    --checkpoint outputs/phase3_compare_6k/phase3_compare_6k/checkpoints/best_model \
    --instruction "Fly to the tree" \
    --target-x 10.0 \
    --target-y 5.0 \
    --target-z 2.0 \
    --max-steps 100
```

### 批量评估 (Batch Evaluation)

```bash
# 评估所有4个模型
bash scripts/run_lockstep_eval.sh --batch

# 批量评估（禁用锁步）
bash scripts/run_lockstep_eval.sh --batch --disable-lockstep
```

### Python直接调用 (Direct Python Call)

```bash
# 单模型
python3 scripts/mode_b_lockstep_eval_complete.py \
    --checkpoint outputs/phase3_compare_6k/phase3_compare_6k/checkpoints/best_model \
    --instruction "Fly forward 5 meters" \
    --target-x 5.0 --target-y 0.0 --target-z 1.0 \
    --enable-lockstep \
    --max-steps 50

# 批量评估
python3 scripts/mode_b_lockstep_eval_complete.py --batch --enable-lockstep
```

## 命令行参数 (Command-Line Arguments)

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--checkpoint` | str | None | 模型检查点路径 |
| `--instruction` | str | "Fly forward 5 meters" | 任务指令 |
| `--target-x` | float | 5.0 | 目标X坐标 |
| `--target-y` | float | 0.0 | 目标Y坐标 |
| `--target-z` | float | 1.0 | 目标Z坐标 |
| `--enable-lockstep` | flag | True | 启用锁步模式 |
| `--disable-lockstep` | flag | False | 禁用锁步模式 |
| `--max-steps` | int | 50 | 最大控制步数 |
| `--batch` | flag | False | 批量评估所有模型 |

## 输出 (Output)

### 控制台输出 (Console Output)

```
[2026-02-17 03:45:12.345] [INFO] [Evaluator] Initializing...
[2026-02-17 03:45:15.678] [INFO] [Evaluator] Model loaded successfully
[2026-02-17 03:45:20.123] [INFO] [Task] Starting lockstep closed-loop control...
[2026-02-17 03:45:20.124] [INFO] [Task] Lockstep mode: ENABLED
[2026-02-17 03:45:20.125] [INFO] [Step] Step 1/50
[2026-02-17 03:45:20.126] [INFO] [SimCtrl] Simulation PAUSED
[2026-02-17 03:45:20.234] [INFO] [Step] Inference time: 108.5ms
[2026-02-17 03:45:20.235] [INFO] [SimCtrl] Simulation RESUMED
[2026-02-17 03:45:20.436] [INFO] [Step] Distance to target: 4.523m
...
[2026-02-17 03:45:30.789] [INFO] [Step] ✓ SUCCESS! Reached target in 25 steps (distance=0.487m)
[2026-02-17 03:45:30.790] [INFO] [Task] ================================================================================
[2026-02-17 03:45:30.791] [INFO] [Task] Task Summary
[2026-02-17 03:45:30.792] [INFO] [Task] ================================================================================
[2026-02-17 03:45:30.793] [INFO] [Task] Success: True
[2026-02-17 03:45:30.794] [INFO] [Task] Final distance: 0.487m
[2026-02-17 03:45:30.795] [INFO] [Task] Steps taken: 25/50
[2026-02-17 03:45:30.796] [INFO] [Task] Avg inference time: 105.3ms
[2026-02-17 03:45:30.797] [INFO] [Task] Control frequency: 5.0Hz (dt=0.2s)
```

### JSON结果文件 (JSON Results File)

位置: `outputs/mode_b_evaluation/lockstep_results.json`

```json
[
  {
    "model_name": "phase3_compare_6k",
    "success_rate": 0.67,
    "avg_steps": 28.5,
    "avg_final_distance": 1.234,
    "avg_inference_time": 0.1053,
    "total_tasks": 3,
    "successful_tasks": 2,
    "results": [
      {
        "success": true,
        "steps": 25,
        "final_distance": 0.487,
        "trajectory": [[0,0,1], [0.2,0,1], ...],
        "avg_inference_time": 0.1053
      },
      ...
    ]
  },
  ...
]
```

## 性能指标 (Performance Metrics)

| 指标 | 说明 |
|------|------|
| `success_rate` | 成功率（距离<0.5m） |
| `avg_steps` | 平均步数（仅成功任务） |
| `avg_final_distance` | 平均最终距离（所有任务） |
| `avg_inference_time` | 平均推理时间（秒） |
| `total_tasks` | 总任务数 |
| `successful_tasks` | 成功任务数 |

## 技术细节 (Technical Details)

### 训练数据参数 (Training Data Parameters)
- **时间步**: dt = 0.2s (5Hz)
- **Horizon**: H = 10 steps
- **坐标系**: 局部坐标系（第一帧为原点）
- **状态表示**: PVA (Position + Velocity + Acceleration)

### 控制参数 (Control Parameters)
- **控制频率**: 5Hz (dt = 0.2s)
- **成功阈值**: 0.5m
- **最大步数**: 50 steps (默认)
- **坐标变换**: ENU → NED (MAVLink)

### 锁步执行 (Lockstep Execution)
- **暂停API**: `POST /simulation/pause`
- **恢复API**: `POST /simulation/resume`
- **单步API**: `POST /simulation/step`

## 对比测试 (Comparison Testing)

### 锁步 vs 非锁步 (Lockstep vs Non-Lockstep)

```bash
# 测试1: 锁步模式
bash scripts/run_lockstep_eval.sh --checkpoint <model> --enable-lockstep

# 测试2: 非锁步模式
bash scripts/run_lockstep_eval.sh --checkpoint <model> --disable-lockstep

# 对比结果
# 预期: 锁步模式应该有更高的成功率和更小的最终距离
```

## 故障排查 (Troubleshooting)

### 问题1: 仿真暂停失败
```
[SimCtrl] Failed to pause simulation: {'error': 'Connection refused'}
```
**解决方案**: 检查PegasusSimulator HTTP服务是否运行在 http://127.0.0.1:8081

### 问题2: PX4未就绪
```
[Evaluator] PX4 not ready
```
**解决方案**: 等待PX4 SITL完全启动（通常需要10-20秒）

### 问题3: 模型加载失败
```
[Evaluator] Model loading failed: [Errno 101] Network is unreachable
```
**解决方案**: 确保设置了 `export HF_HUB_OFFLINE=1`

### 问题4: 成功率仍然为0%
- 检查坐标系转换是否正确
- 检查模型输出的delta量级是否合理
- 检查MAVLink控制指令是否正确发送
- 使用详细日志分析每一步的状态

## 依赖 (Dependencies)

- Python 3.10+
- PyTorch
- transformers
- PIL (Pillow)
- numpy
- pymavlink
- PegasusSimulator-5.1
- PX4 SITL

## 文件结构 (File Structure)

```
scripts/
├── mode_b_lockstep_eval_complete.py  # 主评估脚本
├── run_lockstep_eval.sh              # 启动脚本
├── LOCKSTEP_EVAL_README.md           # 本文档
└── debug_mode_b_evaluation.py        # 调试工具（可选）
```

## 下一步 (Next Steps)

1. **测试锁步评估**: 使用现有检查点测试锁步评估
2. **对比分析**: 对比锁步 vs 非锁步的性能差异
3. **参数调优**: 如果成功率仍不理想，考虑调整控制参数
4. **模型改进**: 如果问题在模型端，考虑重新训练或微调

## 参考 (References)

- 原始评估器: `scripts/mode_b_closed_loop_eval.py`
- 调试工具: `scripts/debug_mode_b_evaluation.py`
- 问题分析: `scripts/ALIGNMENT_ISSUES.txt`
- PegasusSimulator: `~/PegasusSimulator-5.1/`

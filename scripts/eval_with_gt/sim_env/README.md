# Mode B评估环境使用指南

## 目录结构

```
scripts/eval_with_gt/sim_env/
├── eval_uav_config.json    # UAV配置文件
├── start_eval_sim.sh       # 一键启动脚本
├── stop_eval_sim.sh        # 停止脚本
└── README.md               # 本文档
```

## 快速开始

### 1. 启动评估环境

```bash
cd ~/vla/starVLA
bash scripts/eval_with_gt/sim_env/start_eval_sim.sh
```

**启动过程**：
- 清理残留进程和PX4锁文件
- 启动Isaac Sim仿真环境
- 启动HTTP服务器（端口8081）
- 启动PX4 SITL（MAVLink端口14580）
- 等待环境就绪（最多120秒）

**成功输出示例**：
```
========================================
✓ 评估环境启动成功！
========================================

环境信息:
  HTTP服务器: http://127.0.0.1:8081
  控制端口: 5009
  UAV ID: 0
  PX4 MAVLink: udpout:127.0.0.1:14580
  日志目录: /tmp/eval_sim_20260217_152847
  进程PID: 12345
```

### 2. 验证环境

```bash
# 检查HTTP服务器
curl http://127.0.0.1:8081/health

# 检查进程
ps aux | grep mavlink_sim_vehicle
ps aux | grep px4
```

### 3. 运行评估

```bash
# 单任务评估
bash scripts/eval_with_gt/run_gt_eval.sh \
  --checkpoint outputs/phase3_compare_6k/phase3_compare_6k/checkpoints/best_model \
  --task 2025-03-30_11-49-14

# 批量评估（前10个任务）
bash scripts/eval_with_gt/run_gt_eval.sh \
  --checkpoint outputs/phase3_compare_6k/phase3_compare_6k/checkpoints/best_model \
  --batch --max-tasks 10
```

### 4. 停止环境

```bash
bash scripts/eval_with_gt/sim_env/stop_eval_sim.sh
```

## 配置说明

### eval_uav_config.json

```json
{
  "description": "Evaluation Environment: Single UAV for Mode B Evaluation",
  "world_settings": {
    "latitude": 47.397742,
    "longitude": 8.545594,
    "altitude": 488.0
  },
  "vehicles": [
    {
      "vehicle_id": 0,
      "ros2_namespace": "uav0",
      "initial_position": [0.0, 0.0, 0.5],
      "initial_orientation_euler_deg": [0.0, 0.0, 0.0],
      "px4_autolaunch": true,
      "px4_dir": "/home/user/PX4-Autopilot",
      "sim_speed_factor": 1.0
    }
  ]
}
```

**配置项说明**：
- `vehicle_id`: UAV ID（评估使用0）
- `initial_position`: 初始位置 [x, y, z]（米）
- `initial_orientation_euler_deg`: 初始姿态 [roll, pitch, yaw]（度）
- `px4_autolaunch`: 自动启动PX4 SITL
- `px4_dir`: PX4-Autopilot目录路径
- `sim_speed_factor`: 仿真速度因子（1.0=实时）

## 端口配置

| 服务 | 端口 | 说明 |
|------|------|------|
| HTTP服务器 | 8081 | 仿真状态查询、图像获取 |
| 控制端口 | 5009 | UAV控制命令接口 |
| PX4 MAVLink | 14580 | PX4 SITL通信端口 |

## 依赖要求

### 必需组件

1. **Isaac Sim 5.1.0**
   - 路径: `~/isaacsim-5.1.0/python.sh`
   - 用途: 物理仿真引擎

2. **PegasusSimulator 5.1**
   - 路径: `~/PegasusSimulator-5.1`
   - 用途: UAV仿真框架和扩展

3. **PX4-Autopilot**
   - 路径: `/home/user/PX4-Autopilot`
   - 用途: 飞控软件（SITL模式）

### Python依赖

- numpy
- PIL (Pillow)
- Flask
- scipy
- pymavlink

## 故障排查

### 问题1：启动超时

**症状**：等待120秒后显示"环境启动超时"

**排查步骤**：
```bash
# 查看日志
tail -f /tmp/eval_sim_*/sim.log

# 检查进程
ps aux | grep mavlink_sim_vehicle
ps aux | grep px4
```

**常见原因**：
- Isaac Sim首次启动需要下载资源（可能需要5-10分钟）
- GPU资源不足
- PX4编译失败

### 问题2：端口占用

**症状**：日志显示"Address already in use"

**解决方法**：
```bash
# 检查端口占用
netstat -tlnp | grep 8081
netstat -tlnp | grep 14580

# 停止占用进程
bash scripts/eval_with_gt/sim_env/stop_eval_sim.sh

# 或手动清理
pkill -9 -f mavlink_sim_vehicle
pkill -9 -f px4_sitl
```

### 问题3：PX4启动失败

**症状**：日志显示PX4相关错误

**解决方法**：
```bash
# 清理PX4锁文件
rm -rf /tmp/px4_instance_* /tmp/px4-* /tmp/px4_lock-*

# 检查PX4目录
ls /home/user/PX4-Autopilot/

# 重新编译PX4（如果需要）
cd /home/user/PX4-Autopilot
make px4_sitl_default
```

### 问题4：Isaac Sim找不到

**症状**：错误提示"Isaac Sim未找到"

**解决方法**：
```bash
# 检查Isaac Sim路径
ls ~/isaacsim-5.1.0/python.sh

# 如果路径不同，修改start_eval_sim.sh中的ISAACSIM_PYTHON变量
```

## 日志文件

启动脚本会在`/tmp/`目录下创建日志目录：

```
/tmp/eval_sim_YYYYMMDD_HHMMSS/
├── sim.log          # 仿真主日志
└── sim.pid          # 进程PID文件
```

**查看实时日志**：
```bash
tail -f /tmp/eval_sim_*/sim.log
```

## 高级配置

### 修改仿真参数

编辑`eval_uav_config.json`：

```json
{
  "vehicles": [
    {
      "vehicle_id": 0,
      "initial_position": [5.0, 5.0, 1.0],  // 修改初始位置
      "sim_speed_factor": 2.0                // 2倍速仿真
    }
  ]
}
```

### 无头模式启动

修改`start_eval_sim.sh`，在启动命令中添加`--headless`：

```bash
nohup ${ISAACSIM_PYTHON} "${PEGASUS_DIR}/examples/mavlink_sim_vehicle.py" \
    --config "${CONFIG_FILE}" \
    --headless \                           # 添加此行
    --sim-port ${SIM_PORT} \
    --ctrl-base-port ${CTRL_PORT} \
    > "${LOG_DIR}/sim.log" 2>&1 &
```

### 禁用图像采集

如果不需要相机图像（节省资源）：

```bash
nohup ${ISAACSIM_PYTHON} "${PEGASUS_DIR}/examples/mavlink_sim_vehicle.py" \
    --config "${CONFIG_FILE}" \
    --no-images \                          # 添加此行
    --sim-port ${SIM_PORT} \
    --ctrl-base-port ${CTRL_PORT} \
    > "${LOG_DIR}/sim.log" 2>&1 &
```

## 与原PegasusSimulator的关系

本评估环境使用原PegasusSimulator的以下组件：

1. **mavlink_sim_vehicle.py** (3473行)
   - 位置: `~/PegasusSimulator-5.1/examples/mavlink_sim_vehicle.py`
   - 用途: 主仿真脚本

2. **Pegasus扩展**
   - 位置: `~/PegasusSimulator-5.1/extensions/pegasus.simulator/`
   - 用途: UAV模型、传感器、控制器

**为什么不复制到eval目录？**
- 代码量大（3473行 + 扩展库）
- 依赖复杂（Isaac Sim、PX4、Pegasus扩展）
- 维护困难（需要同步更新）
- 资源占用（重复的扩展库）

**当前方案优势**：
- 配置独立（eval_uav_config.json）
- 启动简化（一键脚本）
- 易于维护（使用原始代码）
- 减少错误（避免代码重复）

## 完整评估流程

```bash
# 1. 启动评估环境
bash scripts/eval_with_gt/sim_env/start_eval_sim.sh

# 2. 等待环境就绪（脚本会自动等待）

# 3. 运行评估
bash scripts/eval_with_gt/run_gt_eval.sh \
  --checkpoint outputs/phase3_compare_6k/phase3_compare_6k/checkpoints/best_model \
  --task 2025-03-30_11-49-14

# 4. 停止环境
bash scripts/eval_with_gt/sim_env/stop_eval_sim.sh
```

## 性能优化建议

1. **使用无头模式**：节省GPU资源
2. **禁用图像采集**：如果不需要可视化
3. **调整仿真速度**：`sim_speed_factor > 1.0`加速仿真
4. **关闭其他GPU程序**：确保资源充足

## 技术支持

如遇问题，请提供以下信息：
1. 日志文件：`/tmp/eval_sim_*/sim.log`
2. 错误信息：完整的错误输出
3. 环境信息：
   ```bash
   nvidia-smi
   ls ~/isaacsim-5.1.0/
   ls ~/PegasusSimulator-5.1/
   ls /home/user/PX4-Autopilot/
   ```

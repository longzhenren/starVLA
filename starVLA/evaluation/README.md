"""
闭环评估系统 - Closed-Loop Evaluation System
==============================================

提供统一的环境交互接口用于UAV-VLA模型的闭环评估。

## 目录结构

```
evaluation/
├── interfaces/          # 环境接口
│   ├── base_interface.py       # 基础接口类
│   ├── camera_direct.py        # 模式A：相机直接采集
│   └── pymavlink_control.py    # 模式B：pymavlink控制
├── gateway/            # HTTP网关
│   └── http_gateway.py         # 统一HTTP API
├── evaluator/          # 评估器
│   └── closed_loop_evaluator.py  # 闭环评估器
└── tests/              # 测试脚本
    ├── test_camera_direct.py
    ├── test_pymavlink_control.py
    └── example_tasks.json
```

## 两种模式

### 模式A：相机直接采集（Camera Direct）
- 直接移动相机到指定位置采集图像
- 无物理模拟，纯视觉采集
- 适用于快速评估和数据采集
- 参考：~/datacollect0204/batch_collector_v6.py

### 模式B：Pymavlink控制（Pymavlink Control）
- 使用pymavlink发送控制命令
- 真实物理模拟
- 获取传感器状态
- 适用于真实闭环评估
- 参考：~/PegasusSimulator-5.1-rl/examples/simple_trajectory_collector.py

## 快速开始

### 1. 启动HTTP网关

```bash
python3 -m starVLA.evaluation.gateway.http_gateway --host 0.0.0.0 --port 8081
```

### 2. 运行闭环评估

```bash
python3 -m starVLA.evaluation.evaluator.closed_loop_evaluator \
  --config starVLA/config/training/uav_vla_delta_with_att.yaml \
  --checkpoint outputs/delta_experiments/delta_exp3_pvaw_delta/final_model/model.pt \
  --mode camera \
  --tasks starVLA/evaluation/tests/example_tasks.json \
  --output evaluation_results.json
```

### 3. 运行测试

```bash
# 测试模式A
python3 starVLA/evaluation/tests/test_camera_direct.py

# 测试模式B
python3 starVLA/evaluation/tests/test_pymavlink_control.py
```

## API接口

### HTTP网关API

#### 创建环境
```
POST /environment/<env_id>
{
  "mode": "camera_direct",  // or "pymavlink_control"
  "config": {
    "usd_path": "/path/to/scene.usd",
    "headless": true
  }
}
```

#### 重置环境
```
POST /environment/<env_id>/reset
{
  "initial_position": [0, 0, 1],
  "target_position": [5, 5, 2],
  "instruction": "Fly to the target"
}
```

#### 执行动作
```
POST /environment/<env_id>/step
{
  "action": [1, 1, 1.5, 0, 0, 0, 0, 0, 0]  // PVA or PVA+W
}
```

#### 获取状态
```
GET /environment/<env_id>/state
```

## 架构设计

```
┌─────────────┐         ┌──────────────┐         ┌─────────────┐
│   Model     │ ◄─────► │ HTTP Gateway │ ◄─────► │ Environment │
│  (VLA)      │  HTTP   │              │  Local  │  (Isaac Sim │
│             │         │              │         │   or PX4)   │
└─────────────┘         └──────────────┘         └─────────────┘
     │                         │                         │
     │                         │                         │
     ▼                         ▼                         ▼
  Inference              Environment              Simulation
   Pipeline               Management               & Control
```

## 评估指标

- **成功率（Success Rate）**：成功到达目标的任务比例
- **平均步数（Avg Steps）**：成功任务的平均步数
- **最终距离（Final Distance）**：任务结束时与目标的距离
- **轨迹平滑度（Trajectory Smoothness）**：轨迹的平滑程度

## 注意事项

1. **模式A**需要Isaac Sim环境，确保已安装并配置正确
2. **模式B**需要PegasusSimulator环境和PX4，确保仿真器正在运行
3. HTTP网关和模型可以运行在不同机器上（通过SSH隧道连接）
4. 评估过程中会自动保存轨迹数据和评估结果

## 开发状态

- ✓ 基础接口设计
- ✓ 模式A实现（相机直接采集）
- ✓ 模式A增强（直接动力学控制）
- ✓ 模式B实现（pymavlink控制）
- ✓ HTTP网关实现
- ✓ 闭环评估器实现
- ✓ 测试脚本
- ✓ SSH隧道和反向代理
- ✓ 集成测试
- ✓ 图像采集功能验证
- ✓ Mode B多轮验证测试

## 模式对比

### Mode A: Camera Direct（相机直接采集）
- **特点**：直接移动相机到指定位置采集图像
- **优势**：快速、稳定、适合大规模评估
- **限制**：无物理模拟，无速度/加速度反馈
- **状态**：✅ 已验证（10/10图像采集成功）

### Mode A Enhanced: Camera Direct Dynamics（直接动力学控制）
- **特点**：通过Isaac Sim API直接设置UAV的位置、速度、加速度
- **优势**：完整PVA控制，不依赖PX4/mavlink，更快速稳定
- **适用**：需要完整动力学状态的评估场景
- **状态**：✅ 已实现

### Mode B: Pymavlink Control（PX4控制）
- **特点**：真实物理模拟，使用pymavlink发送控制命令
- **优势**：真实闭环评估，包含动力学模拟
- **依赖**：PegasusSimulator + PX4 SITL
- **状态**：✅ 已实现并通过多轮验证

## Mode B验证测试

### 验证测试套件

Mode B包含完整的验证测试套件，确保系统稳定性：

**测试1：传感器数据稳定性**
- 验证能否稳定获取传感器数据（位姿、图像）
- 测试100个样本的数据获取成功率
- 分析查询延迟和稳定性

**测试2：起飞稳定性**
- 验证能否稳定起飞到指定位置
- 测试10次起飞，分析成功率
- 测量起飞时间和位置误差

**测试3：时序分析**
- 分析控制循环的时序特性
- 测量步进时间、间隔和jitter
- 验证控制频率是否达到目标（20Hz）

**测试4：多UAV动态管理**
- 测试动态添加/删除UAV的能力
- 验证多UAV并发控制
- 测试后端绑定的动态更新

### 运行验证测试

```bash
# 1. 启动HTTP网关
bash scripts/start_gateway.sh &

# 2. 运行Mode B验证测试
bash scripts/run_mode_b_verification.sh

# 3. 查看验证报告
cat mode_b_verification/verification_report_*.json
open mode_b_verification/timing_analysis.png
```

### 验证报告内容

验证报告包含：
- 传感器数据获取成功率和延迟统计
- 起飞成功率和位置误差分析
- 控制循环时序分析（步进时间、频率、jitter）
- 多UAV管理测试结果
- 时序可视化图表（步进时间分布、间隔分布、jitter时间序列）

### 预期验证结果

**传感器数据稳定性：**
- 位姿数据成功率：>95%
- 图像数据成功率：>90%
- 位姿查询延迟：<10ms
- 图像查询延迟：<50ms

**起飞稳定性：**
- 起飞成功率：>80%
- 平均位置误差：<0.5m
- 起飞时间：<10s

**时序分析：**
- 目标控制频率：20Hz（50ms周期）
- 实际控制频率：18-20Hz
- 平均jitter：<5ms
- 最大jitter：<20ms

**多UAV管理：**
- UAV创建成功率：100%
- UAV删除成功率：100%
- 动态管理响应时间：<1s

## SSH隧道和反向代理部署

### 分布式架构

```
┌─────────────────┐         SSH隧道          ┌─────────────────────┐
│   模型机器      │ ◄──────────────────────► │   环境机器          │
│                 │                           │                     │
│  VLA模型推理    │                           │  Isaac Sim仿真      │
│  评估脚本       │                           │  HTTP网关(8081)     │
└─────────────────┘                           └─────────────────────┘
```

### 环境机器部署

#### 1. 启动HTTP网关

```bash
# 使用Isaac Sim Python启动网关
~/isaacsim-5.1.0/python.sh starVLA/evaluation/gateway/http_gateway.py \
    --host 0.0.0.0 \
    --port 8081

# 或后台运行
nohup ~/isaacsim-5.1.0/python.sh starVLA/evaluation/gateway/http_gateway.py \
    --host 0.0.0.0 \
    --port 8081 > gateway.log 2>&1 &
```

#### 2. 验证网关运行

```bash
curl http://localhost:8081/health
# 预期输出: {"status":"ok","timestamp":1708012345.678}
```

### 模型机器部署

#### 场景A：正向隧道（模型机器访问环境机器）

```bash
python starVLA/evaluation/gateway/ssh_tunnel.py \
    --host <环境机器IP> \
    --user <SSH用户名> \
    --key ~/.ssh/id_rsa \
    --local-port 8081 \
    --remote-port 8081
```

访问方式：`http://localhost:8081`

#### 场景B：反向隧道（环境机器访问模型机器）

```bash
python starVLA/evaluation/gateway/ssh_tunnel.py \
    --host <环境机器IP> \
    --user <SSH用户名> \
    --key ~/.ssh/id_rsa \
    --local-port 8081 \
    --remote-port 8082 \
    --reverse
```

环境机器访问方式：`http://localhost:8082`

### 集成测试

运行完整的集成测试验证SSH隧道和HTTP网关：

```bash
# 1. 启动HTTP网关（环境机器）
~/isaacsim-5.1.0/python.sh starVLA/evaluation/gateway/http_gateway.py &

# 2. 建立SSH隧道（模型机器，如果需要）
python starVLA/evaluation/gateway/ssh_tunnel.py \
    --host <环境机器IP> \
    --user <用户名> \
    --key ~/.ssh/id_rsa \
    --local-port 8081 \
    --remote-port 8081 &

# 3. 运行集成测试
python starVLA/evaluation/tests/test_gateway_integration.py \
    --gateway-url http://localhost:8081
```

### API接口扩展

#### 获取UAV图像（兼容PegasusSimulator）

```bash
GET /uav/<uav_id>/image
```

返回格式：
```json
{
  "rgb": "<base64编码的PNG图像>",
  "depth": "<base64编码的PNG深度图>"
}
```

#### 获取UAV位姿

```bash
GET /uav/<uav_id>/pose
```

返回格式：
```json
{
  "position": [x, y, z],
  "velocity": [vx, vy, vz],
  "attitude": [roll, pitch, yaw],
  "timestamp": 1708012345.678
}
```

### 故障排查

#### SSH隧道连接失败

```bash
# 检查SSH服务
systemctl status sshd

# 检查防火墙
sudo ufw status

# 验证SSH密钥权限
chmod 600 ~/.ssh/id_rsa
```

#### HTTP网关无响应

```bash
# 检查网关进程
ps aux | grep http_gateway

# 检查端口占用
netstat -tlnp | grep 8081

# 查看网关日志
tail -f gateway.log
```

#### 图像采集失败

```bash
# 查看Isaac Sim日志
tail -f ~/isaacsim-5.1.0/kit/logs/Kit/Isaac-Sim\ Python/5.1/*.log

# 检查USD场景文件路径
ls -l /home/user/export/Demo_Environment1.usda
```

### 性能优化建议

1. **网络延迟优化**：使用SSH压缩 `-C` 参数
2. **图像传输优化**：降低分辨率或使用JPEG压缩
3. **并发处理**：创建多个环境实例并行评估

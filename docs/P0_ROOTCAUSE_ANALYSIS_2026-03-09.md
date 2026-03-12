# P0 Root Cause Analysis (2026-03-09)

## 目的

本文件记录本会话中两个 P0 问题的完整定位过程、证据链、第一性原理分析与影响范围。

- P0-1: `delta_frame` 语义在训练与评估链路中不一致（局部/全局混用）。
- P0-2: v7 渲染服务默认 `preset=original`，与当前 `0205_fix` 数据约定不一致，导致图像位姿错位。

---

## P0-1: `delta_frame` 语义错配（trajectory_local vs global）

### 1. 代码定位过程

1) 先确认 delta 在数据构建端如何定义。

- `datacollect0204/delta_utils.py`
  - `trajectory_local` 分支将相邻全局位移 `d_glob` 旋转到首帧 yaw 局部系：
    - `rotate_vec_z(d, -yaw0)`
  - `body_local` 分支旋转到上一帧 yaw 局部系：
    - `rotate_vec_z(d, -yaw_prev)`

2) 确认训练端读取的是哪个字段。

- `starVLA/dataloader/hf_uav_dataset_v2.py`
  - `use_delta_pos=True` 时，动作/状态位置分量直接来自 `frame_meta['delta']['pos']`。
  - 也就是说训练标签是“delta 字段语义”，而不是“trajectory 相邻差分语义”。

3) 确认评估端如何使用预测 `delta_pos`。

- `eval_system/coord_utils.py`
  - `apply_action()` 直接 `new_pos = pos + denorm_action[0:3]`。
  - 这等价于假设模型输出是**全局坐标增量**。

4) 确认统计量是按哪种语义计算。

- `datacollect0204/rebuild_training_meta_from_csv.py`
  - `compute_stats()` 对 `trajectory.pos` 做 `curr - prev`（全局差分）计算 `pos_p01/p99`。
  - 未使用 `frame['delta']['pos']`。

### 2. 数据侧证据（当前实际训练集）

数据根目录：
`/media/user/APP/uav-flow3-3/uav-flow3-3`

重建报告显示当前数据是：
- `delta_frame = trajectory_local`
- 证据文件：`/media/user/APP/uav-flow3-3/uav-flow3-3/meta_rebuild_report_20260308_142856.json`

抽样与全量核验结论：

- `meta.delta.pos` 与 `trajectory` 相邻全局差分并不等价。
- 全量统计中，二者逐样本差值 `||delta_pos_local - delta_pos_global||_2`：
  - mean ≈ `0.2222 m`
  - p95 ≈ `0.5590 m`
  - max ≈ `1.0044 m`

同时观察到：
- 当前 `stats_10hz.json` 与 `trajectory` 相邻全局差分完全一致（逐百分位精确匹配），
- 与 `meta.delta.pos` 仅近似相似（x/y 百分位存在非零偏差）。

### 3. 第一性原理分析

对于同一条轨迹：

- 训练标签位置增量：
  - `Δp_train = Rz(-yaw0) * (p_t - p_{t-1})`（trajectory_local）
- 评估累积位置：
  - `p_{t+1} = p_t + Δp_pred`

如果 `Δp_pred` 学的是局部量而评估按全局直接加，则几何上会发生方向旋转错误（当 `yaw0 != 0` 时必然出现）。

此外统计量再按全局差分计算，会让“归一化/反归一化尺度”和“标签语义”继续错位，形成双重不一致：

- 语义错位：local label vs global apply
- 标尺错位：delta(label) vs trajectory(global diff) stats

### 4. 影响范围

- 训练：模型拟合的是局部增量语义（来自 `delta`）。
- 评估：轨迹积分按全局增量执行，方向可系统性偏差。
- 指标：ATE/FDE/NDTW 会被这类几何误差显著放大。

### 5. 实际定位操作（逐步）

1) 锁定训练标签语义来源  
检查 `hf_uav_dataset_v2.py` 的 `_extract_component()`，确认 `use_delta_pos=True` 时读取的是 `frame_meta['delta']['pos']`，不是 `trajectory` 相邻差分。

2) 锁定评估积分语义  
检查 `eval_system/coord_utils.py` 的 `apply_action()`，确认位置更新是 `new_pos = pos + delta_pos`，即按全局量直接累积。

3) 锁定统计量语义  
检查 `rebuild_training_meta_from_csv.py` 的 `compute_stats()`，确认 `pos_p01/p99` 来源是 `trajectory` 相邻全局差分，而不是 `delta.pos`。

4) 做数据实证  
对训练集全量样本计算 `||delta_pos_local - delta_pos_global||_2`，得到 mean/p95/max 分别约 `0.2222/0.5590/1.0044 m`，排除“仅少数异常样本”的可能。

5) 做一致性反证  
同批数据上核对 `stats_10hz.json`，其位置分位数与 `trajectory` 全局差分精确一致，但与 `delta.pos` 存在偏差，证明“统计量语义”和“训练标签语义”未对齐。

### 6. 判定标准

- 若训练标签、归一化统计量、评估积分三者不在同一坐标语义下，则判定为 P0。
- 本问题满足双重失配：`label(local)` vs `stats(global)`，`label(local)` vs `eval_apply(global)`。

---

## P0-2: v7 渲染 preset 默认值错误（original vs 0205_fix）

### 1. 代码定位过程

1) 检查 v7 服务端默认 preset。

- `eval_system/server/unified_sim_server_fastapiv7.py`
  - `/batch_render` 与 `/batch_reset` 内部对请求字典读取：
    - `preset = p.get('preset', 'original')`
  - Pydantic 请求模型 `RenderItem/ResetItem` 的默认值也是：
    - `preset: Optional[str] = 'original'`

2) 检查评估客户端是否显式传 preset。

- `eval_system/coord_utils.py`
  - `make_server_pose()` 只传 `position/euler_rad/euler_order/mount_rotation`，未传 `preset`。
- `run_parallel_eval.py/run_batch_eval.py/run_full_eval.py` 都复用 `make_server_pose()`。

因此 v7 实际默认走的是 `original`。

3) 对比其他 server 文件默认值。

- `eval_system/server/unified_sim_server.py`
- `eval_system/server/unified_sim_server_fastapi.py`
- `eval_system/server/unified_sim_server_batch.py`

这些文件的数据到相机位姿函数默认是 `preset='0205_fix'`。

v7 与其余服务端行为不一致。

### 2. 数值证据

用同一帧姿态（来自当前训练集 meta）计算相机位姿：

- `preset='original'` 与 `preset='0205_fix'` 的结果差异：
  - 相机位置 L2 差约 `5.438 m`
  - 四元数 L2 差约 `1.414`

这不是数值噪声，而是坐标约定级别的系统偏差。

### 3. 第一性原理分析

`original` 与 `0205_fix` 的核心差异包含：

- 是否对 `pos_y` 取反
- 是否撤销额外 `yaw+180°`
- 四元数分量反射策略

当训练图像来自 `0205_fix` 约定而评估渲染按 `original` 约定，会导致同一状态 `(pos,euler)` 渲染出的视角与训练分布不一致。模型看到的是“域外输入”，预测方向会明显劣化。

### 4. 影响范围

- 影响所有使用 v7 服务且未显式传 preset 的评估流程。
- 直接表现为“训练轨迹回放时图像不匹配”“方向感错误”“端到端评估偏差大”。

### 5. 实际定位操作（逐步）

1) 检查服务端默认值  
在 `unified_sim_server_fastapiv7.py` 内检查 `/batch_render` 与 `/batch_reset`，确认默认 `preset='original'`。

2) 检查请求侧是否显式覆盖  
检查 `coord_utils.make_server_pose()` 与 `run_parallel_eval.py`/`run_batch_eval.py`/`run_full_eval.py`，确认未显式传 `preset`。

3) 做跨服务对照  
检查 `unified_sim_server.py`、`unified_sim_server_fastapi.py`、`unified_sim_server_batch.py`，确认这些链路默认是 `preset='0205_fix'`，仅 v7 不一致。

4) 做数值验证  
使用同一 `(pos,euler)` 计算相机位姿，比较 `original` 与 `0205_fix`，得到位置差约 `5.438m`、四元数差约 `1.414`，量级足以解释图像域偏移。

### 6. 判定标准

- 若同一评估流程中图像渲染 preset 与训练数据坐标约定不一致，判定为 P0。
- 本问题满足：训练/数据处理采用 `0205_fix`，v7 默认却为 `original`，且客户端未覆盖。

---

## 小结

两个 P0 互相叠加：

- P0-1 让动作语义和积分几何错位；
- P0-2 让视觉输入域错位。

即使模型本身实现正确，也会在闭环里表现为明显方向偏差和指标退化。

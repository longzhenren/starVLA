# V2 数据管线 Bug 修复方案

> 日期: 2026-03-06
> 影响范围: V2 Dataloader → 训练 → 推理全链路

---

## 一、数据格式审计结论

### 1.1 姿态字段格式

| 数据源 | 字段名 | 维度 | 格式 | 顺序 |
|--------|--------|------|------|------|
| CSV 原始数据 | `obs_att_w/x/y/z` | 4D | 四元数 | [w, x, y, z] |
| CSV 原始数据 | `obs_roll/pitch/yaw` | 3D | 欧拉角(rad) | **[roll, pitch, yaw]** |
| JSON meta 训练数据 | `trajectory.att` | 4D | CSV att差分 | CSV_att[t] - CSV_att[0] |
| JSON meta 训练数据 | `trajectory.euler` | 3D | 累积差分(rad) | **[roll, yaw, pitch]** ← pitch/yaw 交换! |
| JSON meta 训练数据 | `delta.euler` | 3D | 步间增量(rad) | **[Δroll, Δyaw, Δpitch]** |
| eval_json_gen.py 输出 | ref trajectory[3:6] | 3D | 欧拉角(rad) | **[roll, pitch, yaw]** ← 标准顺序 |
| stats_delta_10hz.json | `att_p01/att_p99` | 3D | 欧拉角 delta | **[roll, yaw, pitch]** ← 从JSON delta计算 |
| eval服务器 | `euler_rad` + `euler_order: xyz` | 3D | 欧拉角(rad) | **[roll, pitch, yaw]** |

#### ⚠️ 关键发现 (2026-03-06 数值验证确认)

1. **JSON meta 的 euler 字段顺序是 [roll, yaw, pitch]**，不是 [roll, pitch, yaw]
2. 数值验证公式:
   - `trajectory.euler[t] = [roll_t - roll_0, yaw_t - yaw_0, pitch_t - pitch_0]`
   - `delta.euler[t] = [roll_t - roll_{t-1}, yaw_t - yaw_{t-1}, pitch_t - pitch_{t-1}]`
3. `stats_delta_10hz.json` 的 att 统计量同为 [roll, yaw, pitch] 顺序
4. 模型训练后学到的输出 dims[3:6] = **[Δroll, Δyaw, Δpitch]**
5. Eval JSON 参考轨迹 euler = **[roll, pitch, yaw]**（标准顺序）
6. → **apply_action 中必须交换 yaw/pitch 后再累加**

### 1.2 12 维 PWVA 向量结构

```
Index:  [0   1   2  |  3     4     5      |  6   7   8  |  9   10  11 ]
含义:   [Δx  Δy  Δz |  Δroll Δyaw  Δpitch |  vx  vy  vz |  ax  ay  az ]
来源:   ----pos----   ----JSON euler 顺序----  ---linvel---  ---linacc---
```

- Phase B 修复后: 全 12 维均做 percentile 归一化至 [-1, 1]
- Phase B 修复前: 前 6 维未归一化, 后 6 维 percentile 归一化

---

## 二、Bug 清单

| # | 严重性 | 描述 | 影响 |
|---|--------|------|------|
| B1 | **CRITICAL** | Eval 反归一化对 pos/att delta (dims 0-5) 做了 percentile 反变换，但训练端未对这些维度做归一化 | 位置 delta 被缩放 ~78%，轨迹严重偏移 |
| B2 | **CRITICAL** | Eval 推理时未传入 `state`，模型缺失动力学条件 | 模型失去当前位姿/速度条件信号 |
| B3 | **HIGH** | `_train_step` 丢弃 `history_actions` 和 `action_mask` | V2 核心特性全部失效 |
| B4 | **HIGH** | FlowMatching loss 未应用 `action_mask`，padding 帧被当成真实目标训练 | 短轨迹尾部学到虚假"静止"信号 |
| B5 | **MEDIUM** | 训练数据 12 维混合尺度 (dims 0-5 ~0.3, dims 6-11 ~1.0) | FlowMatching MSE 天然偏向高值维度 |
| B6 | ~~LOW~~ **已作废** | ~~注释笔误 `(roll, yaw, pitch)` 应为 `(roll, pitch, yaw)`~~ | 数值验证后确认原注释正确! |
| **B7** | **CRITICAL** | Eval apply_action 中 euler 维度顺序错误: 模型输出=[Δroll,Δyaw,Δpitch]，eval累加到[roll,pitch,yaw]，pitch/yaw 交叉 | 姿态轨迹完全错乱，俯仰→偏航 |

---

## 三、修复方案

### Phase A — Eval 侧修复 (不需要重新训练)

**目标**: 让现有已训练模型在推理时输出正确结果。

#### A1. 修复 ActionDenormalizer — dims 0-5 不做反归一化

当前错误:
```python
# run_parallel_eval_save.py ActionDenormalizer.denormalize():
real_pos_delta = (norm_pos + 1.0) / 2.0 * self.pos_denom + self.pos_p01  # ❌
```

修复后:
```python
# dims 0-5 是原始物理 delta → 直接使用, 不做反归一化
real_pos_delta = act[0:3]        # 直接 pass-through
real_euler_delta = act[3:6]      # 直接 pass-through
# dims 6-11 做反归一化 (这些确实在训练时被归一化了)
if len(act) >= 12 and self.has_vel_acc:
    real_vel = (act[6:9] + 1.0) / 2.0 * self.vel_denom + self.vel_p01
    real_acc = (act[9:12] + 1.0) / 2.0 * self.acc_denom + self.acc_p01
```

#### A2. 修复推理时传入 state

当前:
```python
examples = [{'image': [img], 'lang': s.instruction} for ...]  # ❌ 无 state
```

修复: 基于当前 pos/euler 和前一步的 delta 构造 12 维 state。但由于 eval 端没有归一化后的 vel/acc 信息，state 的后 6 维设为 0:
```python
examples = [{
    'image': [img],
    'lang': s.instruction,
    'state': construct_eval_state(s)  # [1, state_dim]
} for ...]
```

#### A3. 修复注释笔误

`hf_uav_dataset_v2.py` 第 221 行 `(roll, yaw, pitch)` → `(roll, pitch, yaw)`

**涉及文件**:
- `eval_system/run_parallel_eval_save.py`
- `starVLA/dataloader/hf_uav_dataset_v2.py` (仅注释)

---

### Phase B — Dataloader 侧修复 (需要重新训练)

**目标**: 统一归一化策略，接入 history_actions 和 action_mask。

#### B1. GlobalNormalizationStats 增加 pos/att 统计量

在 `GlobalNormalizationStats` dataclass 中增加:
```python
pos_p01: np.ndarray = None   # [3]
pos_p99: np.ndarray = None   # [3]
att_p01: np.ndarray = None   # [3]
att_p99: np.ndarray = None   # [3]
```

并在 `from_dict()` 中解析。

#### B2. _extract_component 对 pos/att delta 也做归一化

```python
# 位置 delta → percentile 归一化
pos_arr = np.array(pos, dtype=np.float32)
pos_arr = self._normalize_value(pos_arr, 'pos')

# 姿态 delta → percentile 归一化
att_arr = np.array(att[:3], dtype=np.float32)
att_arr = self._normalize_value(att_arr, 'att')
```

修复后全 12 维统一映射到 [-1, 1]。

#### B3. _train_step 传递 history_actions 和 action_mask

```python
example = {
    "image": batch["image"][i],
    "lang": batch["lang"][i],
    "action": batch["action"][i].cpu().numpy(),
}
if "state" in batch:
    example["state"] = batch["state"][i].cpu().numpy()
if "history_actions" in batch:
    example["history_actions"] = batch["history_actions"][i].cpu().numpy()
if "action_mask" in batch:
    example["action_mask"] = batch["action_mask"][i].cpu().numpy()
```

#### B4. FlowMatching 训练应用 action_mask

在 `DualActionHeadFlowMatching.forward()` 中使用 action_mask 对 loss 加权:
```python
mask = kwargs.get('action_mask', None)  # [B, T]
if mask is not None:
    mask_pw = mask.unsqueeze(-1).expand_as(pred_pw)
    pw_loss = ((pred_pw - target_pw) ** 2 * mask_pw).sum() / (mask_pw.sum() + 1e-8)
```

**涉及文件**:
- `starVLA/dataloader/hf_uav_dataset_v2.py`
- `starVLA/training/train_uav_vla.py`
- `starVLA/model/framework/QwenGR00T.py`
- `starVLA/model/modules/action_model/DualActionHead.py`

---

## 四、修复顺序

1. **Commit 1** (Phase A): Eval 侧修复 — 不影响训练，立即改善推理精度
2. **Commit 2** (Phase B): Dataloader 侧修复 — 需要重新训练，但从根本上解决问题

## 五、修改文件清单

### Phase A (Commit 1-3 — Eval 侧修复)
| 文件 | 修改内容 |
|------|----------|
| `eval_system/run_parallel_eval_save.py` | ActionDenormalizer: 全12维percentile反归一化; apply_action: **yaw/pitch交换**(B7) |
| `eval_system/run_full_eval.py` | apply_action: yaw/pitch 交换 (B7) |
| `starVLA/dataloader/hf_uav_dataset_v2.py` | ~~注释修正~~ 回退注释并明确标注 JSON euler 顺序 = [roll, yaw, pitch] |

### Phase B (Commit 2 — Dataloader 侧修复，需重训)
| 文件 | 修改内容 |
|------|----------|
| `starVLA/dataloader/hf_uav_dataset_v2.py` | GlobalNormalizationStats +pos/att; _extract_component 全 12 维归一化 |
| `starVLA/training/train_uav_vla.py` | _train_step 传递 history_actions + action_mask |
| `starVLA/model/framework/QwenGR00T.py` | forward() 接收 action_mask 并 repeat 传递给 action head |
| `starVLA/model/modules/action_model/GR00T_ActionHeader.py` | FlowmatchingActionHead.forward() 支持 action_mask 加权 MSE |
| `starVLA/model/modules/action_model/DualActionHead.py` | DualActionHeadFlowMatching.forward() 支持 action_mask 加权 MSE |

## 六、验证方法

### Phase A 验证
- 使用 `--test-trajectory` 模式在 GT 轨迹上验证反归一化输出的物理量级
- 对比修复前后的 ATE/FDE/NDTW

### Phase B 验证
- 训练时打印 batch 样本的 12 维值域，确认全部在 [-1, 1] 范围
- 检查 action_mask 在 loss 中的有效生效率
- 确认 stats_delta_10hz.json 包含 pos_p01/p99 和 att_p01/p99

---

## 七、推理端 Euler → 四元数 → 渲染 完整转换流程

### 7.1 数据对应关系 (数值验证确认)

```
CSV obs_att  = [w, x, y, z] (单位四元数)
CSV obs_euler = [obs_roll, obs_pitch, obs_yaw]

JSON trajectory.att   = CSV_att[t] - CSV_att[0]   ← 算术差，非四元数运算
JSON trajectory.euler = [roll_t - roll_0, yaw_t - yaw_0, pitch_t - pitch_0]  ← 交换了pitch/yaw
JSON delta.euler      = [roll_t - roll_{t-1}, yaw_t - yaw_{t-1}, pitch_t - pitch_{t-1}]

Eval JSON ref_traj    = [x, y, z, roll, pitch, yaw]  ← 标准顺序
```

### 7.2 推理闭环步骤

```
1. 初始化: pos, euler = ref_traj[0, :3], ref_traj[0, 3:6]  # [roll, pitch, yaw]
2. 渲染:   server.render(pos, euler, euler_order='xyz')
3. 推理:   model.predict_action(image, instruction) → action[0:12]
4. 反归一化: denormalizer(action) → real_action
5. 累加 (注意交换!):
     pos[0:3]    += real_action[0:3]
     euler[0]    += real_action[3]   # roll  += Δroll
     euler[1]    += real_action[5]   # pitch += Δpitch (模型第5维!)
     euler[2]    += real_action[4]   # yaw   += Δyaw   (模型第4维!)
6. 重复 2-5
```

### 7.3 服务器端 Euler → 四元数转换

```python
# unified_sim_server_fastapiv7.py transform_pose()
q = Rotation.from_euler('xyz', [roll, pitch, yaw])  # scipy 内旋 xyz
q_xyzw = q.as_quat()  # [x, y, z, w]

# V6 0205_fix 坐标系翻转: [w, -x, y, -z]
flipped = [q_xyzw[3], -q_xyzw[0], q_xyzw[1], -q_xyzw[2]]

# 叠加 camera mount rotation [0, 0, 180°]
body_rot = Rotation.from_quat([flipped_x, flipped_y, flipped_z, flipped_w])
cam_local_rot = Rotation.from_euler('xyz', [0, 0, 180], degrees=True)
final_rot = body_rot * cam_local_rot
```

### 7.4 若需脱离服务器直接生成四元数 (V6 兼容)

```python
from scipy.spatial.transform import Rotation

def euler_to_camera_quat_v6(roll, pitch, yaw, mount=[0, 0, 180]):
    """将 eval 端 [roll, pitch, yaw] 转为 V6 兼容的相机四元数 [w,x,y,z]"""
    body_rot = Rotation.from_euler('xyz', [roll, pitch, yaw])
    q = body_rot.as_quat()  # [x, y, z, w]
    # 0205_fix 翻转
    flipped = Rotation.from_quat([-q[0], q[1], -q[2], q[3]])
    # camera mount
    mount_rot = Rotation.from_euler('xyz', mount, degrees=True)
    cam_rot = flipped * mount_rot
    cam_q = cam_rot.as_quat()  # [x, y, z, w]
    return [cam_q[3], cam_q[0], cam_q[1], cam_q[2]]  # → [w, x, y, z]
```

---

## 八、数据采集→训练全链路 (datacollect0204)

### 8.1 管线总览

```
CSV (PegasusSimulator)          V6 图像 (Isaac Sim)
  obs_roll, obs_pitch, obs_yaw    obs_att_w/x/y/z (四元数渲染)
       │                                │
       ▼                                ▼
  convert_v6_data.py               batch_collector_v6.py
  euler → [roll, yaw, pitch]       compute_camera_pose(quat)
       │
       ▼
  restructure_dataset.py
  → meta_10hz/<traj_id>.json
  → index_map_10hz.json
  → stats_delta_10hz.json
       │
       ▼
  V2 Dataloader (hf_uav_dataset_v2.py)
  att = [roll, yaw, pitch], delta on-the-fly
  12D PWVA = [Δpos(3) | Δatt(3) | vel(3) | acc(3)]
       │
       ▼
  训练 → 模型输出 dims[3:6] = [Δroll, Δyaw, Δpitch]
       │
       ▼
  Eval apply_action: 交换 yaw↔pitch 后累加到 [roll, pitch, yaw]
       │
       ▼
  渲染: euler_order='xyz' → [roll, pitch, yaw] → 四元数
```

### 8.2 核心脚本位置 (datacollect0204/)

| 脚本 | 功能 | euler 约定 |
|------|------|-----------|
| `convert_v6_data.py` | CSV→JSON (轨迹级) | 输出 [roll, yaw, pitch] |
| `restructure_dataset.py` | JSON→per-frame meta | att = [roll, yaw, pitch] |
| `build_frame_dataset.py` | JSON→HF parquet | 透传 [roll, yaw, pitch] |
| `batch_collector_v6.py` | Isaac Sim 图像渲染 | 使用 CSV 四元数 |
| `verify_pose.py` | 位姿验证 | - |
| `verify_full_pipeline.py` | 端到端数值验证 | 全链路 |

### 8.3 使用方法

```bash
# 1. CSV → 轨迹 JSON
python datacollect0204/convert_v6_data.py \
  --collected-dir datacollect0204/collected_hf_0215_fix \
  --source-dir /path/to/csv/source

# 2. 轨迹 JSON → V2 Dataloader 格式
python datacollect0204/restructure_dataset.py \
  --input-dir datacollect0204/collected_hf_0215_fix \
  --output-dir /path/to/training/data \
  --hz 10 --history-window 4 --future-horizon 16

# 3. 验证
python datacollect0204/verify_full_pipeline.py
```

### 8.4 数值验证结果 (2026-03-06)

```
CSV [roll,pitch,yaw] → convert [roll,yaw,pitch] → restructure [roll,yaw,pitch]
  → dataloader Δ[roll,yaw,pitch] → eval swap → [roll,pitch,yaw] ✓
全链路误差 < 1e-15 (浮点精度)
```

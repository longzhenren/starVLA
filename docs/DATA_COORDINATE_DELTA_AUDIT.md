# 数据坐标与 Delta 审计记录（2026-03-08）

## 1. 审计目标

本次审计覆盖两类问题：

1. `data_origin.csv -> data.csv` 是否只改了 `cmd_*` 而未改 `obs_*`，导致指令与观测撕裂。
2. `meta_10hz` 的 `delta` 是否按保留帧重算（而不是沿用 20Hz 原 delta）。

同时补充检查：当前训练数据是否保留了第 0 帧绝对坐标，便于后续可视化和全局还原。

---

## 2. 证据与结论

### 2.1 CSV 坐标修复链路存在 “cmd-only” 问题（已确认）

运行：

```bash
python3 datacollect0204/audit_coordinate_delta_pipeline.py \
  --csv-root /home/user/collected_0129 \
  --meta-root /media/user/APP/uav-flow3-3/uav-flow3-3 \
  --max-meta-files 400 \
  --output datacollect0204/audit_reports/latest_audit.json
```

核心结果（`latest_audit.json`）：

- `total_pairs = 10146`
- `suspicious_pairs_cmd_only = 10146`（全部命中）
- 主模式：
  - `cmd_y, cmd_yaw, cmd_vy, cmd_ay`（8556 条）
  - `cmd_y, cmd_yaw`（1342 条）

结论：该批次数据确实存在“只改 `cmd_*`，未同步 `obs_*`”问题。

### 2.2 10Hz Delta 未重算问题（已确认）

同一审计报告显示：

- `meta_20hz.frame_idx_gap.mean = 1.0`
- `meta_10hz.frame_idx_gap.mean = 2.0`
- `meta_20hz` 中 `stored_vs_adjacent_global_delta_pos_l2.mean ~= 2.72e-17`（近似 0）
- `meta_10hz` 中 `stored_vs_adjacent_global_delta_pos_l2.mean ~= 0.06216`（显著非 0）

结论：旧 `meta_10hz` 存在下采样后沿用旧 delta 的失配。

### 2.3 第 0 帧绝对坐标是否保留（已确认保留）

对 `/media/user/APP/uav-flow3-3/uav-flow3-3` 全量检查：

- `meta_20hz`：9983/9983 文件第 0 帧含 `trajectory.pos`
- `meta_10hz`：9979/9979 文件第 0 帧含 `trajectory.pos`
- `first_pos_zeroish = 0`（第 0 帧不是归零局部坐标）
- 每个文件第 0 帧都存在 `first_frame` 字段（字典），其中包含：
  - `pos / att / euler / linvel / angvel / linacc`

结论：当前训练元数据中已经保存了首帧绝对状态，可直接用于可视化对齐和世界坐标还原。

---

## 3. 已实施修复

### 3.1 统一 Delta 计算工具

- 新增：`datacollect0204/delta_utils.py`
- 同步：`eval_system/datacollect/delta_utils.py`

能力：

- 角度 wrap；
- 四元数相对旋转增量（`q_t * conj(q_{t-1})`）；
- `delta_pos` 支持三种坐标系：
  - `global`
  - `trajectory_local`（首帧 yaw 对齐）
  - `body_local`（上一帧 yaw 对齐）

### 3.2 转换与采集脚本接入统一 Delta

- 重写：`datacollect0204/convert_v6_data.py`
- 同步：`eval_system/datacollect/convert_v6_data.py`
- 修改：`datacollect0204/batch_collector_v6.py`
- 同步：`eval_system/datacollect/batch_collector_v6.py`

新增参数：

```bash
--delta-frame {global,trajectory_local,body_local}
```

默认值：`trajectory_local`，并在输出 JSON 写入 `delta_config`。

### 3.3 修复下采样脚本中的 Delta 失配

- 修改：`remote_scripts/10_20_meta.py`
  - 10Hz 下采样后调用 `recompute_deltas_inplace(new_frames)`。
- 修改：`remote_scripts/process_3.py`
  - 20Hz 完成世界坐标对齐后重算全轨迹 delta；
  - 10Hz 抽样后再次重算 delta。

---

## 4. 修复有效性验证（不落盘复算）

对现有 `meta_10hz` 做全量对比（9979 文件，530385 帧间差分）：

- 旧数据 `delta.pos` 误差：
  - `mean = 0.0596570099765187`
  - `max = 0.2530831152847659`
- 用新函数 `recompute_deltas_inplace` 复算后的误差：
  - `mean = 0.0`
  - `max = 0.0`

结论：修复逻辑可以完全消除“存储 delta 与相邻保留帧差分不一致”问题。

---

## 5. 推荐重建流程（生产数据）

1. 备份旧 `meta_10hz`、`index_map_10hz.json`、`stats_10hz.json`。
2. 使用修复后的 `remote_scripts/10_20_meta.py` 或 `remote_scripts/process_3.py` 重新生成 10Hz 元数据。
3. 重新生成 10Hz 的 `index_map` 与 `stats`。
4. 复跑审计脚本，检查：
   - `meta_10hz.stored_vs_adjacent_global_delta_pos_l2.mean` 应接近 0；
   - 抽检 `frame_idx_gap` 仍应为 2（只改变 delta 计算，不改变采样索引策略）。

---

## 6. 注意事项

- `trajectory.pos` 和 `first_frame.pos` 是可视化/全局回放的基准，建议在后续清洗脚本中保持只读或显式记录任何坐标变换。
- 若后续引入局部坐标训练（`trajectory_local` / `body_local`），建议同时保留全局绝对位姿字段，避免可视化和诊断信息丢失。

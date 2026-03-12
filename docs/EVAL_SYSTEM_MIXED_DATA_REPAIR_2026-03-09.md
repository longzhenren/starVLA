# Eval System Mixed Data Repair (2026-03-09)

## Scope
按照规则，停止使用 `scripts/eval_with_gt/eval_json_data`，统一改为 `eval_system` 数据链路，并将混合集：

- `/home/user/vla/integration_uav/eval_json/mixed_fast_train_small_v1/merged`

修复发布到：

- `/home/user/vla/starVLA/eval_system/eval_json_data`

> 说明：后续按你的要求已执行“回滚恢复”，`eval_system/eval_json_data` 当前是原始 273 条，不再是 40 条混合集。

## Backup and Reports

- 评估数据目录备份：
  - `/home/user/vla/starVLA/eval_system/backups/eval_json_data_backup_20260309_154345`
- 修复明细 JSON 报告：
  - `/home/user/vla/starVLA/eval_system/backups/eval_json_repair_report_20260309_154345.json`
- 修复摘要 MD 报告：
  - `/home/user/vla/starVLA/eval_system/backups/eval_json_repair_report_20260309_154345.md`

### Recovery After Rollback Request

你要求“原来的 eval_system JSON 不要删除”。已执行以下恢复与并存：

1. 先保留当时已发布的 40 条混合集快照：
   - `/home/user/vla/starVLA/eval_system/eval_json_data_mixed_fast_train_small_v1_20260309_154933`
2. 将原始评估集 273 条恢复回默认目录：
   - `/home/user/vla/starVLA/eval_system/eval_json_data`
   - 恢复来源：
     `/home/user/vla/starVLA/eval_system/backups/eval_json_data_backup_20260309_154345`
3. 为便于使用，提供稳定别名目录（40 条）：
   - `/home/user/vla/starVLA/eval_system/eval_json_data_mix_small_v1`
4. 将原始 273 条再转换为 mix 同规范格式并发布：
   - `/home/user/vla/starVLA/eval_system/eval_json_data_mixfmt_full273`
   - 该次转换报告：
     - `/home/user/vla/starVLA/eval_system/backups/eval_json_repair_report_20260309_154940.json`
     - `/home/user/vla/starVLA/eval_system/backups/eval_json_repair_report_20260309_154940.md`

## What Was Repaired

对 40 个 JSON 执行统一规范化：

1. `reference.trajectory` 每帧强制为长度 6 的浮点 `[x,y,z,roll,pitch,yaw]`。
2. 欧拉角分量统一 wrap 到 `[-pi, pi]`。
3. `initial_pos` 强制重置为轨迹首帧。
4. `end_pos` 强制重置为轨迹末帧。
5. `target_pos` 缺失/异常时兜底为 `[0,0,0,0,0,-pi]`。
6. `use_obj` 规范化为 `{0,1}`（本次有 2 个文件 `2 -> 1`）。

## Verification

1. `eval_system/eval_json_data` 文件数：273（已恢复原始集）。
2. `eval_system/eval_json_data_mixfmt_full273` 文件数：273（mix 同规范格式）。
3. `eval_system/eval_json_data_mix_small_v1` 文件数：40（你提供的 merged 小集修复版）。
4. `json_check.py` 扫描通过，关键字段齐全：
   - `instruction`
   - `instruction_unified`
   - `use_obj`
   - `obj_id`
   - `initial_pos`
   - `end_pos`
   - `target_pos`
   - `reference`

## Code Changes (Path Unification)

1. 评估脚本默认数据目录改为 `eval_system/eval_json_data`（即恢复后的 273 原始集）：
   - `eval_system/run_parallel_eval.py`
   - `eval_system/run_batch_eval.py`
   - `eval_system/run_full_eval.py`
2. 服务端素材目录改为 `eval_system/new_asset`：
   - `eval_system/server/unified_sim_server.py`
   - `eval_system/server/unified_sim_server_fastapi.py`
   - `eval_system/server/unified_sim_server_batch.py`
3. 新增可复用修复脚本：
   - `eval_system/datacollect/repair_eval_json_dataset.py`

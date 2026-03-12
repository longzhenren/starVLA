# Session Context And Operations Log (2026-03-08)

## 1. User Goals (Confirmed In This Session)

- Analyze `cursor_transcripts.md` and check whether pending tasks still exist.
- Verify and fix coordinate/data consistency issues, especially:
  - `data_origin.csv -> data.csv` transform behavior.
  - Correct delta computation under global/local frame differences.
- Audit and fix training dataset issues under:
  - `/media/user/APP/uav-flow3-3/uav-flow3-3`
- Confirm whether frame-0 absolute state is preserved.
- Then explicitly repair CSV source under:
  - `/home/user/vla/collected_full_0205`
- After CSV repair, proceed to training-set repair (user confirmed).

---

## 2. High-Level Findings Before CSV Repair

- Historical issue confirmed: some prior pipelines applied only `cmd_*` transforms and left `obs_*` unchanged.
- `meta_10hz` had delta mismatch risk when downsampling without recompute.
- Current training meta already contained frame-0 absolute state fields (`trajectory` + `first_frame`).
- However, training meta had additional quality issues in non-zero frames (attitude/quaternion quality not consistently trustworthy), so full rebuild from corrected CSV is required.

---

## 3. Source-Of-Truth Validation (Raw Collection Side)

Validated files under `/home/user/collected_0129/*`:

- `raw_observations.json` stores raw per-frame state (`position`, `attitude`, velocities, acceleration, `sim_time`, `step_idx`).
- `data_origin.csv` is generated from those observations in `simple_trajectory_collector.py`:
  - quaternion directly written to `obs_att_w/x/y/z`
  - Euler derived from quaternion and written to `obs_roll/pitch/yaw`
  - no extra Y flip / yaw+pi transform in this collection stage

Key script references:

- `/home/user/PegasusSimulator-5.1/examples/simple_trajectory_collector.py:948`
- `/home/user/PegasusSimulator-5.1/examples/simple_trajectory_collector.py:981`
- `/home/user/PegasusSimulator-5.1/examples/simple_trajectory_collector.py:1068`

Large-scale numeric consistency check (`data_origin.csv` vs `raw_observations.json` aligned by `sim_time`) result:

- trajectories checked: `10146`
- rows checked: `1319721`
- quaternion max-abs component error mean: `~4e-9`
- roll/pitch/yaw absolute error mean: `~2.5e-9 rad`

Conclusion: raw source observations and `data_origin.csv` are effectively bit-level consistent (floating string formatting precision limits only).

---

## 4. Data-Transform Script Behavior (Root Cause Context)

Script:

- `/home/user/PegasusSimulator-5.1/examples/fix_cmd_coordinates.py`

Important behavior:

- default: transforms `cmd_*` only
- with `--fix-obs`: also transforms `obs_*` (`obs_pos_y`, `obs_linvel_y`, `obs_angvel_y`, `obs_linacc_y`, `obs_yaw`) and recomputes quaternion

This explains previous "cmd-only changed" datasets when `--fix-obs` was omitted.

---

## 5. Code Changes Already Applied In Repo (Earlier In Session)

- Added delta utility:
  - `/home/user/vla/starVLA/datacollect0204/delta_utils.py`
  - `/home/user/vla/starVLA/eval_system/datacollect/delta_utils.py`
- Reworked conversion to use unified delta computation:
  - `/home/user/vla/starVLA/datacollect0204/convert_v6_data.py`
  - `/home/user/vla/starVLA/eval_system/datacollect/convert_v6_data.py`
- Updated collector to use unified delta and `--delta-frame`:
  - `/home/user/vla/starVLA/datacollect0204/batch_collector_v6.py`
  - `/home/user/vla/starVLA/eval_system/datacollect/batch_collector_v6.py`
- Fixed downsampling delta recompute:
  - `/home/user/vla/starVLA/remote_scripts/10_20_meta.py`
  - `/home/user/vla/starVLA/remote_scripts/process_3.py`
- Added audits:
  - `/home/user/vla/starVLA/datacollect0204/audit_coordinate_delta_pipeline.py`
  - report: `/home/user/vla/starVLA/datacollect0204/audit_reports/latest_audit.json`
- Added documentation:
  - `/home/user/vla/starVLA/docs/DATA_COORDINATE_DELTA_AUDIT.md`

---

## 6. Frame-0 Absolute State Check (Training Data)

Dataset root:

- `/media/user/APP/uav-flow3-3/uav-flow3-3`

Check results:

- `meta_20hz`: `9983/9983` files have frame-0 `trajectory.pos`.
- `meta_10hz`: `9979/9979` files have frame-0 `trajectory.pos`.
- frame-0 `first_frame` dict exists broadly and includes absolute `pos/att/euler/linvel/angvel/linacc`.

Conclusion: frame-0 absolute state is preserved.

---

## 7. Operations Executed For User-Requested CSV Repair

Target directory (as requested):

- `/home/user/vla/collected_full_0205`

### 7.1 Pre-check

- detected trajectory dirs: `10678`
- `data.csv` present: `10677`
- `data_origin.csv` present before operation: `0`

### 7.2 Backup Creation

Executed (with elevated permission due sandbox path restrictions):

- create `data_origin.csv` for every `data.csv`

Result:

- files scanned: `10677`
- backups created: `10677`
- errors: `0`

### 7.3 In-place Full Coordinate Fix

Executed:

- `python3 /home/user/PegasusSimulator-5.1/examples/fix_cmd_coordinates.py --input-dir /home/user/vla/collected_full_0205 --inplace --fix-obs`

Final script summary:

- processed files: `10677`
- processed rows: `1397306`
- changed rows: `1397306`

### 7.4 Post-fix Verification

- backup completeness:
  - `data.csv`: `10677`
  - `data_origin.csv`: `10677`
  - `data_without_origin`: `0`
- audit report generated:
  - `/tmp/csv_audit_full_vla0205.json`

Key report fields:

- `total_pairs = 10677`
- `suspicious_pairs_cmd_only = 0`
- major changed pattern includes both command and observation columns:
  - `cmd_y/cmd_yaw/cmd_vy/cmd_ay`
  - `obs_pos_y/obs_att_wxyz/obs_linvel_y/obs_angvel_y/obs_linacc_y/obs_yaw`

---

## 8. Delta Computation Plan Confirmed With User

User confirmed to proceed with training dataset repair after CSV fix.

Planned delta strategy for rebuild:

- Rebuild trajectory state from corrected CSV (`data.csv`) as source of truth.
- Align `frame_idx` to CSV `step_idx`.
- Use Euler order `[roll, yaw, pitch]` consistently in model-side metadata.
- Compute delta after final frame selection (including after downsample):
  - `delta_pos` in selected frame (`global` / `trajectory_local` / `body_local`)
  - quaternion delta: `q_t * conj(q_{t-1})`, normalized
  - Euler delta with wrap to `[-pi, pi]`
  - velocity/angvel/acc as adjacent differences
  - frame 0 all-zero deltas
- For `meta_10hz`, recompute on kept frames (`frames[::2]`) rather than inheriting 20Hz delta.

---

## 9. Current Status At End Of This Log

- CSV repair under `/home/user/vla/collected_full_0205` is complete.
- Backups exist for rollback (`data_origin.csv`).
- Next step (pending execution): rebuild and revalidate training meta (`meta_20hz/meta_10hz/index_map/stats`) from corrected CSV using the confirmed delta strategy.

---

## 10. Training Meta Rebuild Execution (Completed)

### 10.1 Rebuild Command

Executed:

```bash
python3 datacollect0204/rebuild_training_meta_from_csv.py \
  --dataset-root /media/user/APP/uav-flow3-3/uav-flow3-3 \
  --csv-root /home/user/vla/collected_full_0205 \
  --delta-frame trajectory_local
```

Script file:

- `/home/user/vla/starVLA/datacollect0204/rebuild_training_meta_from_csv.py`

### 10.2 Rebuild Summary

- `raw_meta_files_scanned = 10105`
- `built_20hz = 9856`
- `built_10hz = 9852`
- `missing_csv = 246`
- `too_short = 3`
- `index_20hz_count = 1023739`
- `index_10hz_count = 494619`

Generated report:

- `/media/user/APP/uav-flow3-3/uav-flow3-3/meta_rebuild_report_20260308_140123.json`

Backup directory (old meta/index/stats):

- `/media/user/APP/uav-flow3-3/uav-flow3-3/backup_before_meta_rebuild_20260308_140123`

### 10.3 Post-Rebuild Validation

Audit report:

- `/home/user/vla/starVLA/datacollect0204/audit_reports/post_rebuild_audit.json`

Exact validation report:

- `/home/user/vla/starVLA/datacollect0204/audit_reports/post_rebuild_exact_validation.json`

Key acceptance results (exact validation):

- `meta_20hz` and `meta_10hz` frame index spacing correct:
  - 20Hz gap = 1
  - 10Hz gap = 2
- Quaternion norm error (all frames) near machine precision:
  - mean around `2.45e-9`
- Delta recomputation consistency (all components) is exact:
  - `delta_err_pos/att/euler/vel/angvel/linacc` max = `0.0`
- CSV alignment is exact:
  - position/attitude/euler/timestamp matching errors all `0.0`

Final status:

- Training metadata has been rebuilt from corrected CSV source-of-truth.
- Delta is now consistently computed with `trajectory_local` semantics.

## 11) Euler-Only Training Smoke Test (2026-03-08)

### 11.1 Goal

- Ensure training/action path uses Euler angles (not quaternion fallback) with unified percentile stats.

### 11.2 Code fixes applied before smoke test

- `starVLA/model/framework/QwenOFT.py`
  - CPU-safe autocast helper (`CUDA only` autocast).
  - Dtype alignment for `StateHistoryEncoder` input.
  - Dtype alignment before `action_model.predict_action(...)`.
- `starVLA/training/train_uav_vla.py`
  - Autocast enabled only on CUDA.
  - `epochs=None` handled correctly in trainer loop (`STEPS` mode path).

### 11.3 Executed smoke run (successful)

Command (key overrides):

```bash
PYTHONPATH=/home/user/vla/starVLA python3 starVLA/training/train_uav_vla.py \
  --config_yaml starVLA/config/training/unified.yaml \
  experiment.vlm=custom \
  experiment.action_head=oft \
  experiment.use_depth=false \
  experiment.action_mode=pwva \
  framework.qwenvl.base_vlm=/media/user/APP/models/Qwen3-VL-2B-Instruct \
  framework.qwenvl.vl_hidden_dim=1536 \
  framework.qwenvl.attn_implementation=sdpa \
  datasets.vla_data.data_dir=/media/user/APP/uav-flow3-3/uav-flow3-3 \
  datasets.vla_data.frequency=10 \
  datasets.vla_data.norm_method=percentile \
  datasets.vla_data.max_train_samples=1 \
  datasets.vla_data.max_val_samples=1 \
  datasets.vla_data.per_device_batch_size=1 \
  datasets.vla_data.num_workers=0 \
  trainer.epochs=null \
  trainer.max_train_steps=1 \
  trainer.eval_interval=100000 \
  trainer.save_interval=100000 \
  trainer.logging_frequency=1 \
  trainer.freeze_modules=qwen_vl_interface \
  training_mode=sft \
  lora.use_lora=false \
  trackers=[jsonl,wandb] \
  model_type=qwen3_vl \
  run_root_dir=/tmp/uav_euler_exp
```

Run output dir:

- `/tmp/uav_euler_exp/custom_nodepth_oft_pwva_20260308_151200`

Artifacts:

- `training_log.jsonl`
- `training_summary.json`
- `final_model/trainable_weights.pt`

### 11.4 Key run result

- Completed `1/1` step successfully.
- Step log:
  - `train/action_loss = 3.3454`
  - `train/total_loss = 4.1477`
  - `train_time ≈ 107.35s`

## 12) Delta/Fallback Logic Cleanup (2026-03-08 late)

### 12.1 User requirement

- Remove ambiguous/fallback logic in dataloader to avoid coordinate semantics confusion.
- Enforce single source of truth for delta (`meta.delta`) and strict format checks.

### 12.2 Code changes

Updated:

- `/home/user/vla/starVLA/starVLA/dataloader/hf_uav_dataset_v2.py`

Key changes:

- `_frame_payload(...)` now strictly requires `frame_meta["trajectory"]` (no flat fallback).
- Added `_frame_delta(...)` and `_get_delta_vec3(...)` with hard checks.
- `_extract_component(...)` behavior unified:
  - if `use_delta_pos=True`: read `delta.pos` directly.
  - if `use_delta_att=True`: read `delta.euler` directly.
  - keep velocity/acceleration from `trajectory.linvel/linacc`.
- Missing required fields now raise explicit errors (no silent fallback).

### 12.3 Validation after cleanup

- Syntax check passed:
  - `python3 -m py_compile starVLA/dataloader/hf_uav_dataset_v2.py`
- Runtime sample check passed on rebuilt dataset:
  - `state.shape=(1,12), history=(4,12), action=(16,12)`
- Random consistency regression (100 random samples):
  - Compare `state[:6]` vs normalized `meta.delta(pos/euler)` directly
  - `max_err = 0.0`

## 13) Full-Trajectory Direction Comparison On Larger-Motion Training Trajectory

### 13.1 New reusable tool script

Added:

- `/home/user/vla/starVLA/eval_system/trajectory_direction_compare.py`

Purpose:

- Offline per-frame trajectory-direction comparison on `meta_10hz` trajectories.
- Uses teacher-forced GT state/history input and compares model first-step prediction vs GT next-step delta.
- Outputs:
  - `xy_path_compare.png`
  - `direction_yaw_compare.png`
  - `direction_cosine.png`
  - `trajectory_direction_overlay_grid.png`
  - `summary.json`

### 13.2 Selected trajectory

- Chosen from training set by large accumulated motion:
  - `train-00035__2025-03-27_15-25-14_log`
- Confirmed present in training index:
  - `index_map_10hz` sample count for this trajectory: `683`

### 13.3 Execution command

```bash
conda activate uav-vla
CUDA_VISIBLE_DEVICES=0 python eval_system/trajectory_direction_compare.py \
  --checkpoint /tmp/exp009_e2e_norm/exp009_qwen3-4b_depth_gr00t_pwva_step1000_v2_20260308_222004/final_model \
  --config /tmp/exp009_e2e_norm/exp009_qwen3-4b_depth_gr00t_pwva_step1000_v2_20260308_222004/config.yaml \
  --traj-id train-00035__2025-03-27_15-25-14_log \
  --device cuda:0 \
  --history-window 4 \
  --overlay-panels 36
```

### 13.4 Key results (full trajectory)

- `T = 687`
- `steps_compared = 686`
- `mean_cosine_xy = 0.0810`
- `median_cosine_xy = 0.2084`
- `mean_angle_error_deg_xy = 84.45`
- `median_angle_error_deg_xy = 77.97`
- `mean_abs_delta_yaw_error_deg = 1.5007`
- `mean_gt_step_xy_norm_m = 0.0552`
- `mean_pred_step_xy_norm_m = 0.0972`

Result directory:

- `/home/user/vla/starVLA/eval_system/results/trajectory_compare_train-00035__2025-03-27_15-25-14_log`

Primary artifacts:

- `/home/user/vla/starVLA/eval_system/results/trajectory_compare_train-00035__2025-03-27_15-25-14_log/summary.json`
- `/home/user/vla/starVLA/eval_system/results/trajectory_compare_train-00035__2025-03-27_15-25-14_log/xy_path_compare.png`
- `/home/user/vla/starVLA/eval_system/results/trajectory_compare_train-00035__2025-03-27_15-25-14_log/direction_yaw_compare.png`
- `/home/user/vla/starVLA/eval_system/results/trajectory_compare_train-00035__2025-03-27_15-25-14_log/direction_cosine.png`
- `/home/user/vla/starVLA/eval_system/results/trajectory_compare_train-00035__2025-03-27_15-25-14_log/trajectory_direction_overlay_grid.png`

## 14) Current Training Mode Confirmation

- Current active experiment configuration is `PWVA` (not `PW`):
  - `input_mode = PWVA`
  - `output_mode = PWVA`
  - `action_dim = 12`
  - `horizon = 16`
  - `history_window = 4`

Verified in:

- `/home/user/vla/starVLA/starVLA/config/training/experiment_matrix_2026/exp009.yaml`
- `/tmp/exp009_e2e_norm/exp009_qwen3-4b_depth_gr00t_pwva_step1000_v2_20260308_222004/config.yaml`

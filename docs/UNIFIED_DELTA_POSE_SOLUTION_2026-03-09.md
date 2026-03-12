# Unified Delta + Pose Solution (No Training-Data Rewrite)

## Scope
Goal: unify train/eval/server semantics for delta and pose computation **without modifying existing training dataset files** under `/media/user/APP/uav-flow3-3/uav-flow3-3`.

---

## 1) Cross-Validation Results

### 1.1 Training meta delta semantics
Dataset report:
- `/media/user/APP/uav-flow3-3/uav-flow3-3/meta_rebuild_report_20260308_142856.json`
- `delta_frame = trajectory_local`

Full-meta audit (`meta_10hz` + `meta_20hz`):
- Script: `datacollect0204/audit_coordinate_delta_pipeline.py`
- Output: `/tmp/meta_audit_full.json`

Key numbers:
- `meta_10hz`: `||delta.pos - global_adjacent_diff||` mean `0.2222m`, p99 `0.6663m`, max `1.0044m`
- `meta_10hz`: `||delta.pos - trajectory_local_adjacent_diff||` mean `0.00534m`
- `meta_20hz`: same pattern, global mismatch / trajectory_local near-match
- `delta.euler` exactly equals wrapped adjacent euler diff (mean/p99/max = 0)

Conclusion:
- Position delta semantics are `trajectory_local`.
- Euler delta semantics are wrapped adjacent differences in model order `[roll, yaw, pitch]`.

### 1.2 Stats semantics
`stats_10hz.json` check:
- `pos_p01/p99` exactly match **global adjacent trajectory differences** (not stored `delta.pos` distribution).
- `att_p01/p99` match both global wrapped diff and stored `delta.euler` (no frame-rotation issue for euler component-wise diff).

Updated conclusion:
- Raw `stats_10hz.json` is not semantically aligned for `pos` when `delta_frame=trajectory_local/body_local`.
- Unified runtime fix now recomputes percentile stats from `meta` (strict label semantics) in memory on both train and eval, without rewriting dataset files.

### 1.3 Eval data semantics
Eval JSON sample (`scripts/eval_with_gt/eval_json_data/*.json`):
- `reference.trajectory` used as GT trajectory.
- Current eval pipeline interprets reference euler as sim order `[roll, pitch, yaw]`, then converts to model order `[roll, yaw, pitch]` via `load_reference_trajectory()`.

Conclusion:
- Eval reference orientation path is consistent with current eval conversion logic.

### 1.4 Pose preset semantics
v7 server + camera pose path now uses default `preset=0205_fix`:
- `eval_system/server/unified_sim_server_fastapiv7.py`
- `eval_system/camera_pose.py`
- `eval_system/coord_utils.py::make_server_pose(...)`

Conclusion:
- P0-2 (preset mismatch) is closed at code level for v7 path.

---

## 2) Unified Scheme (No Data Rewrite)

### Core principle
Use dataset-declared `delta_frame` as the only semantic source for position delta in eval closed-loop.

### 2.1 Runtime semantic source
- Auto-detect `delta_frame` from `meta_{hz}hz/*` first valid frame:
  - `frame[0].delta_config.position_frame`
- Supported: `global | trajectory_local | body_local`
- No silent fallback in auto mode (fail fast if missing)

### 2.2 State construction (eval input)
When building eval state vector, convert `pos - prev_pos` to model semantic according to `delta_frame`:
- `global`: `d_model = d_global`
- `trajectory_local`: `d_model = Rz(-yaw_anchor) * d_global`
- `body_local`: `d_model = Rz(-yaw_prev) * d_global`

Where:
- `yaw_anchor = yaw(first frame of current episode)`
- `yaw_prev = previous-step yaw` in model order `[roll, yaw, pitch]`

### 2.3 Action integration (eval rollout)
Model outputs `delta_pos` in model semantic; convert back to global before position integration:
- `global`: `d_global = d_model`
- `trajectory_local`: `d_global = Rz(yaw_anchor) * d_model`
- `body_local`: `d_global = Rz(yaw_curr) * d_model`

Then:
- `pos_{t+1} = pos_t + d_global`
- `euler_{t+1} = wrap(euler_t + delta_euler_model)`

### 2.4 Euler + pose conventions
- Model euler order: `[roll, yaw, pitch]`
- Server euler order: `[roll, pitch, yaw]` via `model_euler_to_sim`
- Camera pose preset default: `0205_fix`

### 2.5 Runtime stats alignment (no data rewrite)
- Keep loading a single stats JSON file for schema validation.
- Then strictly recompute percentile bounds from `meta_{hz}hz` with label semantics:
  - `pos`: `frame.delta.pos`
  - `att`: `frame.delta.euler`
  - `vel`: `frame.trajectory.linvel`
  - `acc`: `frame.trajectory.linacc`
- Override normalizer percentiles in memory (train + eval use same rule).
- No fallback to legacy nested schema; missing required keys/fields fail fast.

---

## 3) Implemented Code Changes

1. `eval_system/coord_utils.py`
- Added:
  - `detect_delta_frame_from_meta(...)`
  - `rotate_vec_z(...)`
  - `compute_percentile_stats_from_meta(...)`
  - `build_state_vector(..., delta_frame, yaw_anchor)`
  - `apply_action(..., delta_frame, yaw_anchor)`
- Added `PercentileNormalizer.align_with_meta(...)` to enforce meta-aligned percentile bounds.
- Kept unified normalization API for PW/PWVA.

2. `eval_system/run_parallel_eval.py`
- Added `--delta-frame {auto,global,trajectory_local,body_local}`.
- Auto-resolve delta_frame from training data meta.
- `TaskSlot` now stores `yaw_anchor` and applies frame-aware state/integration.

3. `eval_system/run_batch_eval.py`
- Same `--delta-frame` + auto-resolve logic.
- Single-task rollout now uses frame-aware state/integration.

4. `eval_system/run_full_eval.py`
- Same `--delta-frame` + auto-resolve logic.
- Single-task rollout now uses frame-aware state/integration.

5. `starVLA/dataloader/hf_uav_dataset_v2.py`
- Dataset init now aligns loaded stats with meta-based label semantics (strict, in-memory).
- Added cache to avoid repeated full recompute for identical `(data_dir, hz)` in one process.

6. `datacollect0204/rebuild_training_meta_from_csv.py`
- `compute_stats()` now uses `frame.delta` + `trajectory.linvel/linacc` directly (label-aligned), avoiding old global-diff mismatch when rebuilding future datasets.

5. Earlier closed items kept:
- v7 default preset `0205_fix`.
- strict stats loading in `hf_uav_dataset_v2.py` (no missing-stats silent disable).
- collector legacy delta fallback removed.

---

## 4) Numerical Sanity Checks After Fix

Using one real `meta_10hz` trajectory:
- `build_state_vector(..., delta_frame='trajectory_local')` vs training-style normalized target built from `frame.delta`:
  - max abs diff: `9.54e-07`
- `apply_action(..., delta_frame='trajectory_local')` with stored `delta` from frame `i`:
  - reconstructed `pos_i` error: `4.53e-09`
  - reconstructed `euler_i` error: `6.44e-11`

Interpretation:
- Eval-side delta math is now numerically aligned with dataset semantics for `trajectory_local`.
- Runtime normalization semantics are also aligned with training labels without changing existing dataset files.

---

## 5) Operational Recommendation

For all end-to-end eval commands, keep:
- `--delta-frame auto` (default)
- `--stats-path` pointing to same stats file used by training data root
- v7 server path with `preset=0205_fix`

This gives a single runtime contract without rewriting any training data file.

# Ultimate Data Repair Plan (2026-03-11)

## A. Final conclusions

1. `raw_observations` is global/world-frame (no extra global dataset needed).
2. For mirrored/fixed CSV used for Isaac image rendering, preset must match data convention:
   - strict-mirror repaired CSV -> `isaacsim_native` for rendering.
3. Training action vectors must be frame-consistent:
   - if `delta.pos` is local (`trajectory_local` / `body_local`), `linvel` and `linacc` must be rotated to the same frame.
4. Keep two train datasets in parallel:
   - `traj_local` dataset
   - `body_local` dataset (set as default)

## B. Evidence for `raw_observations` global frame

Validated over sampled trajectories from `/home/user/vla/collected_full_0205`:
- `data_origin.obs_pos ~= raw_observations.position - metadata.position_offset`
- alignment error is around `1e-9` level.

This indicates:
- raw obs positions are world-frame values.
- `data_origin.csv` obs positions are world-frame with trajectory-specific constant offset removed.

## C. Implemented code changes

### 1) Strict single-trajectory OBS mirror repair
- Script:
  - `/home/user/vla/starVLA/datacollect0204/repair_single_trajectory_obs_mirror.py`

### 2) Unified motion-frame utilities
- Added/updated:
  - `/home/user/vla/starVLA/datacollect0204/delta_utils.py`
  - `/home/user/vla/starVLA/eval_system/datacollect/delta_utils.py`

Capabilities:
- `transform_motion_series(...)` rotates `linvel/angvel/linacc` to selected frame.
- `get_motion_reference_yaws(...)` supports:
  - `global`
  - `trajectory_local`
  - `body_local` (previous-frame yaw)

### 3) Conversion/collector now frame-consistent
- Updated:
  - `/home/user/vla/starVLA/datacollect0204/convert_v6_data.py`
  - `/home/user/vla/starVLA/eval_system/datacollect/convert_v6_data.py`
  - `/home/user/vla/starVLA/datacollect0204/batch_collector_v6.py`
  - `/home/user/vla/starVLA/eval_system/datacollect/batch_collector_v6.py`

Behavior:
- Rotate motion fields to `delta_frame` before writing JSON `trajectory`.
- Compute `delta` with same-frame motion inputs.
- `delta_config` now includes:
  - `position_frame`
  - `motion_frame`
  - `euler_order`
- Removed delta fallback behavior in eval collector path by syncing to strict version.

### 4) Training-meta rebuild fixed for same-frame motion
- Updated:
  - `/home/user/vla/starVLA/datacollect0204/rebuild_training_meta_from_csv.py`

Key fixes:
- `trajectory.linvel/angvel/linacc` now written in selected frame (not left global).
- `first_frame` motion fields written in selected frame.
- 10Hz downsample path avoids double-rotation.

### 5) Dual dataset builder
- Added:
  - `/home/user/vla/starVLA/datacollect0204/build_dual_delta_datasets.py`

Function:
- Build two variant roots from one base root.
- Share heavy data (`images/depth_images/raw_meta`) via symlink.
- Rebuild `meta_20hz/meta_10hz/index_map/stats` per frame mode.

## D. Built dataset outputs

Manifest:
- `/media/user/APP/uav-flow3-3/dual_delta_build_manifest_20260311_134426.json`

Variant roots:
- Trajectory-local:
  - `/media/user/APP/uav-flow3-3/uav-flow3-3_traj_local`
- Body-local:
  - `/media/user/APP/uav-flow3-3/uav-flow3-3_body_local`

Both have:
- `meta_20hz/`, `meta_10hz/`
- `index_map_20hz.json`, `index_map_10hz.json`
- `stats_20hz.json`, `stats_10hz.json`

## E. Default dataset switch + archive

Original no-suffix root archived to:
- `/media/user/APP/uav-flow3-3/archive/uav-flow3-3_original_20260311_134449`

Default root now points to body-local dataset:
- `/media/user/APP/uav-flow3-3/uav-flow3-3 -> /media/user/APP/uav-flow3-3/uav-flow3-3_body_local`

## F. Operational recommendations

1. Default training/eval path:
- `/media/user/APP/uav-flow3-3/uav-flow3-3` (now body-local)

2. If comparing frame choices:
- body-local: `/media/user/APP/uav-flow3-3/uav-flow3-3_body_local`
- traj-local: `/media/user/APP/uav-flow3-3/uav-flow3-3_traj_local`

3. Rendering from strict-mirror repaired CSV:
- use `--data-preset isaacsim_native`


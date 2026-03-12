# Single-Trajectory OBS Mirror Validation (2026-03-11)

## 1) Scope
- Trajectory: `/home/user/vla/collected_full_0205/2025-03-14_14-46-22_log`
- Requirement: only operate on copied data; focus on `obs` consistency.

## 2) Copied trajectory (no touch original)
- Copy root:
  - `/home/user/vla/collected_full_0205_singletraj_debug/2025-03-14_14-46-22_log`

## 3) Repair script
- Script:
  - `/home/user/vla/starVLA/datacollect0204/repair_single_trajectory_obs_mirror.py`
- Run command:
  - `python3 datacollect0204/repair_single_trajectory_obs_mirror.py --traj-dir /home/user/vla/collected_full_0205_singletraj_debug/2025-03-14_14-46-22_log --angular-mode axial_reflect`
- Source/target:
  - source: `data_origin.csv`
  - target: `data.csv`
- Backups generated:
  - `/home/user/vla/collected_full_0205_singletraj_debug/2025-03-14_14-46-22_log/data.csv.bak_20260311_113643`
  - `/home/user/vla/collected_full_0205_singletraj_debug/2025-03-14_14-46-22_log/data.csv.bak_20260311_113715`
- Validation report:
  - `/home/user/vla/collected_full_0205_singletraj_debug/2025-03-14_14-46-22_log/repair_obs_mirror_report.json`

### Repair transform rules
- OBS mirror matrix: `S = diag(1, -1, 1)`
- Position/velocity/acceleration: `v' = S v` (Y negation)
- Orientation: `R' = S R S` (recompute quat + euler)
- Angular velocity (axial): `w' = det(S) * S * w = [-wx, wy, -wz]`
- CMD (reference only): `y/vy/ay` negation + `yaw += pi`

## 4) V6 render test with repaired CSV

### A. Using `--data-preset 0205_fix`
- Output:
  - `/home/user/vla/collected_full_0205_singletraj_debug_v6render/2025-03-14_14-46-22_log`
- Result:
  - 178/178 images generated
  - `collection_metadata.csv` valid
- Visual:
  - Images are upside-down (camera convention mismatch for this repaired CSV)

### B. Using `--data-preset isaacsim_native`
- Output:
  - `/home/user/vla/collected_full_0205_singletraj_debug_v6render_native/2025-03-14_14-46-22_log`
- Result:
  - 178/178 images generated
  - `collection_metadata.csv` valid
- Visual:
  - Images are upright and physically plausible

## 5) Numeric comparison between presets (same repaired CSV)
- Position difference (`0205_fix` vs `isaacsim_native`):
  - mean: `0.59877 m`
  - max:  `0.60000 m`
- Quaternion difference (sign-invariant L2):
  - mean: `1.41393`
  - max:  `1.41421`

Interpretation:
- After OBS strict-mirror repair, using preset `0205_fix` introduces an extra transform (`undo_yaw_180 + negate_quat_y`) and becomes wrong.
- Repaired CSV should be rendered with `isaacsim_native` preset.

## 6) Delta frame and vel/acc frame consistency test
Tested on repaired `data.csv` (same trajectory):

- `global`:
  - corr(`dpos_global/dt`, `vel_global`) ≈ `0.997` (consistent)
- `trajectory_local`:
  - corr(`dpos_local/dt`, `vel_global`) ≈ `-0.335` (mixed-frame inconsistent)
  - corr(`dpos_local/dt`, `vel_local`)  ≈ `0.997` (frame-aligned consistent)
- `body_local`:
  - corr(`dpos_body/dt`, `vel_global`) ≈ `-0.332` (mixed-frame inconsistent)
  - corr(`dpos_body/dt`, `vel_body`)  ≈ `0.997` (frame-aligned consistent)

Same pattern appears for accel vs `dvel/dt`.

Interpretation:
- If `delta.pos` is local (`trajectory_local` or `body_local`), then `linvel/linacc` used for training should also be rotated to the same frame.
- Current mixed usage (`delta.pos` local + `trajectory.linvel/linacc` global) is physically inconsistent and can induce sign-conflict learning.

## 7) Root cause (current stage)
1. CMD “反向感” comes from `cmd_yaw + pi` while cmd velocity vectors remain world vectors (semantic mismatch), but CMD is not training target.
2. For OBS-based training, the more critical issue is frame inconsistency in action composition:
   - local `delta.pos` mixed with global `linvel/linacc`.

## 8) Recommended rule (unified)
- If `delta_frame == global`:
  - keep `linvel/linacc` global.
- If `delta_frame in {trajectory_local, body_local}`:
  - rotate `linvel/linacc` (and optional `angvel`) into the same local frame before building training actions/stats.


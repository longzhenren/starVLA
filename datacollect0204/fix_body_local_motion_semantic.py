#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fix body_local motion semantic lag in meta dataset.

Problem being fixed
-------------------
For body_local meta, some datasets encode trajectory motion fields at frame i
(`trajectory.linvel/angvel/linacc`) in yaw(i-1) body frame. This script rewrites
them into yaw(i) current body frame, then recomputes:
  - delta.linvel
  - delta.angvel
  - delta.linacc

Notes
-----
- `delta.pos` / `delta.euler` are kept unchanged.
- index_map files are kept unchanged.
- stats_{10,20}hz.json are recomputed from updated meta.
- By default, a backup folder is created under dataset_root.
- Use `--no-backup` for in-place modification without backup.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


MOTION_KEYS = ("linvel", "angvel", "linacc")


def wrap_angle(x: float) -> float:
    return (x + math.pi) % (2.0 * math.pi) - math.pi


def rotate_vec_z(vec_xyz: Sequence[float], yaw_rad: float) -> List[float]:
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    x, y, z = float(vec_xyz[0]), float(vec_xyz[1]), float(vec_xyz[2])
    return [c * x - s * y, s * x + c * y, z]


def _vec3(obj: Dict, key: str) -> Optional[List[float]]:
    v = obj.get(key)
    if not isinstance(v, list) or len(v) < 3:
        return None
    return [float(v[0]), float(v[1]), float(v[2])]


def _extract_action_fields(frame: Dict) -> Optional[Tuple[List[float], List[float], List[float], List[float]]]:
    traj = frame.get("trajectory")
    delta = frame.get("delta")
    if not isinstance(traj, dict) or not isinstance(delta, dict):
        return None
    dpos = delta.get("pos")
    deul = delta.get("euler")
    linvel = traj.get("linvel")
    linacc = traj.get("linacc")
    if dpos is None or deul is None or linvel is None or linacc is None:
        return None
    return list(dpos[:3]), list(deul[:3]), list(linvel[:3]), list(linacc[:3])


def compute_stats(meta_dir: Path) -> Dict:
    all_delta_pos: List[List[float]] = []
    all_delta_att: List[List[float]] = []
    all_vel: List[List[float]] = []
    all_acc: List[List[float]] = []
    total_frames = 0
    total_action_samples = 0

    for fp in meta_dir.glob("*.json"):
        try:
            frames = json.loads(fp.read_text())
        except Exception:
            continue
        if not isinstance(frames, list) or len(frames) < 2:
            continue
        total_frames += len(frames)
        for i in range(1, len(frames)):
            row = _extract_action_fields(frames[i])
            if row is None:
                continue
            d_pos, d_euler, c_vel, c_acc = row
            all_delta_pos.append([float(d_pos[0]), float(d_pos[1]), float(d_pos[2])])
            all_delta_att.append(
                [
                    float(wrap_angle(d_euler[0])),
                    float(wrap_angle(d_euler[1])),
                    float(wrap_angle(d_euler[2])),
                ]
            )
            all_vel.append([float(c_vel[0]), float(c_vel[1]), float(c_vel[2])])
            all_acc.append([float(c_acc[0]), float(c_acc[1]), float(c_acc[2])])
            total_action_samples += 1

    if not all_delta_pos:
        return {}

    arr_pos = np.array(all_delta_pos, dtype=np.float32)
    arr_att = np.array(all_delta_att, dtype=np.float32)
    arr_vel = np.array(all_vel, dtype=np.float32)
    arr_acc = np.array(all_acc, dtype=np.float32)

    def _mean(arr: np.ndarray) -> List[float]:
        return np.mean(arr, axis=0).tolist()

    def _std(arr: np.ndarray) -> List[float]:
        return np.std(arr, axis=0).tolist()

    def _p01(arr: np.ndarray) -> List[float]:
        return np.percentile(arr, 1.0, axis=0).tolist()

    def _p99(arr: np.ndarray) -> List[float]:
        return np.percentile(arr, 99.0, axis=0).tolist()

    return {
        "total_frames": int(total_frames),
        "total_action_samples": int(total_action_samples),
        "pos_mean": _mean(arr_pos),
        "pos_std": _std(arr_pos),
        "pos_p01": _p01(arr_pos),
        "pos_p99": _p99(arr_pos),
        "att_mean": _mean(arr_att),
        "att_std": _std(arr_att),
        "att_p01": _p01(arr_att),
        "att_p99": _p99(arr_att),
        "vel_mean": _mean(arr_vel),
        "vel_std": _std(arr_vel),
        "vel_p01": _p01(arr_vel),
        "vel_p99": _p99(arr_vel),
        "acc_mean": _mean(arr_acc),
        "acc_std": _std(arr_acc),
        "acc_p01": _p01(arr_acc),
        "acc_p99": _p99(arr_acc),
    }


def fix_one_traj_frames(frames: List[Dict]) -> bool:
    if not isinstance(frames, list) or not frames:
        return False

    # Check this trajectory is body_local data.
    cfg0 = frames[0].get("delta_config", {}) if isinstance(frames[0], dict) else {}
    if not isinstance(cfg0, dict) or cfg0.get("position_frame") != "body_local":
        return False

    # Prepare yaw series from trajectory.euler in model order [roll, yaw, pitch].
    yaws: List[float] = []
    for fr in frames:
        traj = fr.get("trajectory", {})
        if not isinstance(traj, dict):
            return False
        eul = traj.get("euler")
        if not isinstance(eul, list) or len(eul) < 2:
            return False
        yaws.append(float(eul[1]))

    # Convert motion representation from prev-yaw frame to current-yaw frame.
    for i, fr in enumerate(frames):
        traj = fr["trajectory"]
        yaw_prev = yaws[i - 1] if i > 0 else yaws[0]
        yaw_cur = yaws[i]
        for k in MOTION_KEYS:
            v_prev = _vec3(traj, k)
            if v_prev is None:
                return False
            # old(local_prev) -> global -> new(local_cur)
            v_global = rotate_vec_z(v_prev, yaw_prev)
            v_cur = rotate_vec_z(v_global, -yaw_cur)
            traj[k] = [float(v_cur[0]), float(v_cur[1]), float(v_cur[2])]

    # Keep first_frame motion in sync with frame 0 trajectory.
    ff_motion = {k: list(frames[0]["trajectory"][k]) for k in MOTION_KEYS}
    for fr in frames:
        ff = fr.get("first_frame")
        if isinstance(ff, dict):
            for k in MOTION_KEYS:
                ff[k] = list(ff_motion[k])

    # Recompute delta motion terms from updated trajectory motion.
    zero = [0.0, 0.0, 0.0]
    for i, fr in enumerate(frames):
        delta = fr.get("delta")
        if not isinstance(delta, dict):
            fr["delta"] = {}
            delta = fr["delta"]
        if i == 0:
            delta["linvel"] = list(zero)
            delta["angvel"] = list(zero)
            delta["linacc"] = list(zero)
        else:
            prev_traj = frames[i - 1]["trajectory"]
            cur_traj = fr["trajectory"]
            for k in MOTION_KEYS:
                prev_v = np.array(prev_traj[k][:3], dtype=np.float64)
                cur_v = np.array(cur_traj[k][:3], dtype=np.float64)
                dv = (cur_v - prev_v).tolist()
                delta[k] = [float(dv[0]), float(dv[1]), float(dv[2])]

    # Mark motion semantic explicitly.
    for fr in frames:
        cfg = fr.get("delta_config")
        if not isinstance(cfg, dict):
            fr["delta_config"] = {}
            cfg = fr["delta_config"]
        cfg["motion_reference"] = "current_frame_yaw"
        cfg["motion_semantic_fixed"] = True

    return True


def process_hz(
    dataset_root: Path,
    backup_dir: Optional[Path],
    hz: int,
    max_trajs: int = 0,
) -> Dict:
    meta_dir = dataset_root / f"meta_{hz}hz"
    if not meta_dir.exists():
        return {"hz": hz, "missing_meta_dir": True}

    bkp_meta_dir = None
    if backup_dir is not None:
        bkp_meta_dir = backup_dir / f"meta_{hz}hz"
        bkp_meta_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(meta_dir.glob("*.json"))
    if max_trajs > 0:
        files = files[:max_trajs]

    cnt = Counter()
    for i, fp in enumerate(files, 1):
        try:
            frames = json.loads(fp.read_text())
        except Exception:
            cnt["parse_error"] += 1
            continue

        ok = fix_one_traj_frames(frames)
        if not ok:
            cnt["skip_non_body_or_invalid"] += 1
            continue

        if bkp_meta_dir is not None:
            shutil.copy2(fp, bkp_meta_dir / fp.name)
        fp.write_text(json.dumps(frames, ensure_ascii=False))
        cnt["fixed"] += 1

        if i % 500 == 0:
            print(f"[fix][{hz}hz] {i}/{len(files)} fixed={cnt['fixed']} skipped={cnt['skip_non_body_or_invalid']}")

    # backup + rewrite stats
    stats_path = dataset_root / f"stats_{hz}hz.json"
    if backup_dir is not None and stats_path.exists():
        shutil.copy2(stats_path, backup_dir / stats_path.name)
    stats = compute_stats(meta_dir)
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2))

    return {
        "hz": hz,
        "files_scanned": len(files),
        "fixed": int(cnt["fixed"]),
        "skip_non_body_or_invalid": int(cnt["skip_non_body_or_invalid"]),
        "parse_error": int(cnt["parse_error"]),
        "stats_path": str(stats_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fix body_local motion semantic lag: trajectory motion -> current-frame yaw body frame."
    )
    parser.add_argument("--dataset-root", type=str, required=True, help="Dataset root containing meta_10hz/meta_20hz.")
    parser.add_argument(
        "--hz",
        type=str,
        default="both",
        choices=["10", "20", "both"],
        help="Which frequency split to process.",
    )
    parser.add_argument("--max-trajs", type=int, default=0, help="Debug cap per split.")
    parser.add_argument(
        "--no-backup",
        action="store_true",
        help="Modify dataset in-place without creating backup copies.",
    )
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root).resolve()
    if not dataset_root.exists():
        raise FileNotFoundError(f"dataset root not found: {dataset_root}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir: Optional[Path] = None
    if not args.no_backup:
        backup_dir = dataset_root / f"backup_before_motion_semantic_fix_{stamp}"
        backup_dir.mkdir(parents=True, exist_ok=True)

    hz_list = [10, 20] if args.hz == "both" else [int(args.hz)]
    results = []
    for hz in hz_list:
        results.append(process_hz(dataset_root, backup_dir, hz, max_trajs=args.max_trajs))

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_root": str(dataset_root),
        "backup_dir": (str(backup_dir) if backup_dir is not None else None),
        "no_backup": bool(args.no_backup),
        "target_semantic": "body_local motion fields referenced to current_frame_yaw",
        "results": results,
    }
    rp = dataset_root / f"motion_semantic_fix_report_{stamp}.json"
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2))

    print("[fix] done")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"[fix] report: {rp}")


if __name__ == "__main__":
    main()

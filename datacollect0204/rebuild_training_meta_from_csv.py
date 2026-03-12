#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Rebuild training meta/index/stats from corrected CSV as source of truth.

Input:
  - dataset_root/raw_meta/*.json
  - csv_root/<clean_traj_id>/data.csv

Output (replaced in dataset_root):
  - meta_20hz/
  - meta_10hz/
  - index_map_20hz.json
  - index_map_10hz.json
  - stats_20hz.json  (flat action-normalization stats)
  - stats_10hz.json  (flat action-normalization stats)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from .delta_utils import compute_obs_deltas, transform_motion_series
except Exception:
    from delta_utils import compute_obs_deltas, transform_motion_series


HISTORY_WINDOW = 4


def fval(row: Dict[str, str], key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, default))
    except Exception:
        return float(default)


def wrap_angle(x: float) -> float:
    return (x + math.pi) % (2.0 * math.pi) - math.pi


def quat_wxyz_from_euler_xyz(roll: float, pitch: float, yaw: float) -> List[float]:
    """Quaternion [w, x, y, z] from Euler XYZ = [roll, pitch, yaw]."""
    hr = 0.5 * float(roll)
    hp = 0.5 * float(pitch)
    hy = 0.5 * float(yaw)
    cr, sr = math.cos(hr), math.sin(hr)
    cp, sp = math.cos(hp), math.sin(hp)
    cy, sy = math.cos(hy), math.sin(hy)
    return [
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ]


def load_csv_step_map(csv_path: Path) -> Dict[int, Dict[str, str]]:
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out: Dict[int, Dict[str, str]] = {}
    for row in rows:
        try:
            idx = int(row["step_idx"])
        except Exception:
            continue
        if idx not in out:
            out[idx] = row
    return out


def state_from_csv_row(row: Dict[str, str], obs_yaw_bias_rad: float = 0.0) -> Dict[str, Sequence[float] | float]:
    roll = fval(row, "obs_roll")
    pitch = fval(row, "obs_pitch")
    yaw = wrap_angle(fval(row, "obs_yaw") + float(obs_yaw_bias_rad))
    # When yaw bias is applied, regenerate quaternion from Euler to keep att/euler fully consistent.
    if abs(obs_yaw_bias_rad) > 1e-12:
        att = quat_wxyz_from_euler_xyz(roll, pitch, yaw)
    else:
        att = [fval(row, "obs_att_w"), fval(row, "obs_att_x"), fval(row, "obs_att_y"), fval(row, "obs_att_z")]
    return {
        "timestamp": fval(row, "sim_time"),
        "pos": [fval(row, "obs_pos_x"), fval(row, "obs_pos_y"), fval(row, "obs_pos_z")],
        "att": att,
        # Model order: [roll, yaw, pitch]
        "euler": [roll, yaw, pitch],
        "linvel": [fval(row, "obs_linvel_x"), fval(row, "obs_linvel_y"), fval(row, "obs_linvel_z")],
        "angvel": [fval(row, "obs_angvel_x"), fval(row, "obs_angvel_y"), fval(row, "obs_angvel_z")],
        "linacc": [fval(row, "obs_linacc_x"), fval(row, "obs_linacc_y"), fval(row, "obs_linacc_z")],
    }


def extract_instruction(raw_entry: Dict) -> str:
    inst = str(raw_entry.get("raw_instruction", "") or "").strip()
    if inst:
        return inst
    raw_json_str = raw_entry.get("raw_json_str", "")
    if not raw_json_str:
        return ""
    try:
        obj = json.loads(raw_json_str)
    except Exception:
        return ""
    return str(obj.get("instruction_unified", obj.get("instruction", "")) or "").strip()


def collect_frame_samples(
    raw_rows: List[Dict],
    csv_by_step: Dict[int, Dict[str, str]],
    obs_yaw_bias_rad: float = 0.0,
) -> List[Tuple[int, Dict, str]]:
    seen = set()
    samples: List[Tuple[int, Dict, str]] = []
    fallback_instruction = ""

    for rr in raw_rows:
        inst = extract_instruction(rr)
        if inst and not fallback_instruction:
            fallback_instruction = inst

        try:
            frame_idx = int(rr.get("frame_idx"))
        except Exception:
            continue
        if frame_idx in seen:
            continue
        seen.add(frame_idx)

        row = csv_by_step.get(frame_idx)
        if row is None:
            continue
        state = state_from_csv_row(row, obs_yaw_bias_rad=obs_yaw_bias_rad)
        samples.append((frame_idx, state, inst))

    samples.sort(key=lambda x: x[0])
    if not samples:
        return samples

    if not fallback_instruction:
        fallback_instruction = samples[0][2]
    samples = [(idx, st, (ins or fallback_instruction)) for idx, st, ins in samples]
    return samples


def build_frames(
    samples: List[Tuple[int, Dict, str]],
    delta_frame: str,
    motion_already_in_frame: bool = False,
) -> List[Dict]:
    if not samples:
        return []

    pos = [s[1]["pos"] for s in samples]
    att = [s[1]["att"] for s in samples]
    eul = [s[1]["euler"] for s in samples]
    vel_raw = [s[1]["linvel"] for s in samples]
    ang_raw = [s[1]["angvel"] for s in samples]
    acc_raw = [s[1]["linacc"] for s in samples]

    # Keep motion fields in the same frame as delta.pos to avoid mixed-frame actions.
    if motion_already_in_frame:
        vel, ang, acc = vel_raw, ang_raw, acc_raw
    else:
        motion = transform_motion_series(
            obs_euler_ryp=eul,
            obs_linvel=vel_raw,
            obs_angvel=ang_raw,
            obs_linacc=acc_raw,
            motion_frame=delta_frame,
        )
        vel = motion["linvel"]
        ang = motion["angvel"]
        acc = motion["linacc"]

    delta = compute_obs_deltas(
        obs_pos=pos,
        obs_att_wxyz=att,
        obs_euler_ryp=eul,
        obs_linvel=vel,
        obs_angvel=ang,
        obs_linacc=acc,
        delta_frame=delta_frame,
    )

    ff_state = samples[0][1]
    first_frame = {
        "time": float(ff_state["timestamp"]),
        "pos": list(ff_state["pos"]),
        "att": list(ff_state["att"]),
        "euler": list(ff_state["euler"]),
        "linvel": list(vel[0]),
        "angvel": list(ang[0]),
        "linacc": list(acc[0]),
    }

    out: List[Dict] = []
    for i, (frame_idx, state, instruction) in enumerate(samples):
        out.append(
            {
                "frame_idx": int(frame_idx),
                "timestamp": float(state["timestamp"]),
                "instruction": instruction,
                "trajectory": {
                    "pos": list(state["pos"]),
                    "att": list(state["att"]),
                    "euler": list(state["euler"]),
                    "linvel": list(vel[i]),
                    "angvel": list(ang[i]),
                    "linacc": list(acc[i]),
                },
                "first_frame": first_frame,
                "delta": {
                    "pos": list(delta["obs_pos"][i]),
                    "att": list(delta["obs_att"][i]),
                    "euler": list(delta["obs_euler"][i]),
                    "linvel": list(delta["obs_linvel"][i]),
                    "angvel": list(delta["obs_angvel"][i]),
                    "linacc": list(delta["obs_linacc"][i]),
                },
                "delta_config": {
                    "position_frame": delta_frame,
                    "motion_frame": delta_frame,
                    "euler_order": "[roll, yaw, pitch]",
                },
            }
        )
    return out


def downsample_samples(samples_20: List[Tuple[int, Dict, str]]) -> List[Tuple[int, Dict, str]]:
    """20Hz -> 10Hz via frame decimation on raw sample list.

    IMPORTANT:
    We must downsample *before* motion-frame transform. For body_local, motion
    fields (vel/angvel/acc) depend on previous-frame yaw in the target stream.
    Reusing already-transformed 20Hz motion in 10Hz would cause frame mismatch.
    """
    if not samples_20:
        return []
    return samples_20[::2]


def _wrap_angle(angle: float) -> float:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def drop_first_frame(frames: List[Dict]) -> List[Dict]:
    if len(frames) <= 1:
        return []
    return frames[1:]


def _extract_action_fields(frame: Dict) -> Optional[Tuple[List[float], List[float], List[float], List[float]]]:
    """Return (delta_pos, delta_euler_ryp, linvel, linacc) from strict nested frame payload."""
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
    """Compute flat stats used by both training and evaluation.

    Action layout (12D):
      [Δx, Δy, Δz, Δroll, Δyaw, Δpitch, vx, vy, vz, ax, ay, az]
    """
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
                    float(_wrap_angle(d_euler[0])),
                    float(_wrap_angle(d_euler[1])),
                    float(_wrap_angle(d_euler[2])),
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


def safe_move_replace(src: Path, dst: Path, backup_dir: Path) -> None:
    if not src.exists():
        return
    if dst.exists():
        backup_path = backup_dir / dst.name
        if backup_path.exists():
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_path = backup_dir / f"{dst.name}.{stamp}.bak"
        shutil.move(str(dst), str(backup_path))
    shutil.move(str(src), str(dst))


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild training meta from corrected CSV")
    parser.add_argument("--dataset-root", type=str, required=True, help="Dataset root containing raw_meta/")
    parser.add_argument("--csv-root", type=str, required=True, help="CSV root containing <traj>/data.csv")
    parser.add_argument(
        "--delta-frame",
        type=str,
        default="trajectory_local",
        choices=["global", "trajectory_local", "body_local"],
        help="delta_pos frame",
    )
    parser.add_argument(
        "--obs-yaw-bias-deg",
        type=float,
        default=0.0,
        help="Constant yaw bias (degree) added to obs_yaw during training-meta build. Default: 0 (disabled).",
    )
    parser.add_argument(
        "--keep-first-frame",
        action="store_true",
        help="Keep frame_idx=0 sample. Default behavior is to drop first frame from training samples.",
    )
    parser.add_argument(
        "--only-hz",
        type=str,
        default="both",
        choices=["both", "20", "10"],
        help="Build target frequency set. Use 20/10 to avoid large temporary staging footprint.",
    )
    parser.add_argument(
        "--inplace",
        action="store_true",
        help="Write rebuilt meta directly to dataset_root/meta_*hz (avoids large temp staging dirs).",
    )
    parser.add_argument("--max-trajs", type=int, default=0, help="Debug cap")
    args = parser.parse_args()
    obs_yaw_bias_rad = math.radians(float(args.obs_yaw_bias_deg))
    drop_first = not bool(args.keep_first_frame)
    build_20 = args.only_hz in ("both", "20")
    build_10 = args.only_hz in ("both", "10")

    dataset_root = Path(args.dataset_root)
    csv_root = Path(args.csv_root)
    raw_meta_dir = dataset_root / "raw_meta"
    if not raw_meta_dir.exists():
        raise FileNotFoundError(f"raw_meta missing: {raw_meta_dir}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tmp_root = dataset_root / f".meta_rebuild_tmp_{stamp}"
    tmp_meta_20 = None
    tmp_meta_10 = None
    out_meta_20 = dataset_root / "meta_20hz" if build_20 else None
    out_meta_10 = dataset_root / "meta_10hz" if build_10 else None
    if args.inplace:
        if out_meta_20 is not None:
            out_meta_20.mkdir(parents=True, exist_ok=True)
        if out_meta_10 is not None:
            out_meta_10.mkdir(parents=True, exist_ok=True)
    else:
        tmp_root.mkdir(parents=True, exist_ok=True)
        tmp_meta_20 = tmp_root / "meta_20hz" if build_20 else None
        tmp_meta_10 = tmp_root / "meta_10hz" if build_10 else None
        if tmp_meta_20 is not None:
            tmp_meta_20.mkdir(parents=True, exist_ok=True)
        if tmp_meta_10 is not None:
            tmp_meta_10.mkdir(parents=True, exist_ok=True)

    raw_files = sorted(raw_meta_dir.glob("*.json"))
    if args.max_trajs > 0:
        raw_files = raw_files[: args.max_trajs]

    index_20 = []
    index_10 = []
    stat = Counter()
    built_ids_20 = set()
    built_ids_10 = set()

    for i, raw_fp in enumerate(raw_files, 1):
        traj_id = raw_fp.stem
        clean_id = traj_id.split("__", 1)[1] if "__" in traj_id else traj_id
        csv_path = csv_root / clean_id / "data.csv"
        if not csv_path.exists():
            stat["missing_csv"] += 1
            continue

        try:
            raw_rows = json.loads(raw_fp.read_text())
            if not isinstance(raw_rows, list):
                stat["bad_raw_meta"] += 1
                continue
            csv_by_step = load_csv_step_map(csv_path)
        except Exception:
            stat["parse_error"] += 1
            continue

        samples = collect_frame_samples(
            raw_rows,
            csv_by_step,
            obs_yaw_bias_rad=obs_yaw_bias_rad,
        )
        if len(samples) < 5:
            stat["too_short"] += 1
            continue

        if build_20:
            frames_20 = build_frames(samples, delta_frame=args.delta_frame)
            if drop_first:
                frames_20 = drop_first_frame(frames_20)
            if len(frames_20) < 5:
                stat["too_short"] += 1
                continue

            out_dir_20 = out_meta_20 if args.inplace else tmp_meta_20
            assert out_dir_20 is not None
            (out_dir_20 / f"{traj_id}.json").write_text(json.dumps(frames_20, ensure_ascii=False))
            for j in range(HISTORY_WINDOW, len(frames_20)):
                index_20.append(
                    {
                        "traj_id": traj_id,
                        "list_idx": j,
                        "frame_idx": int(frames_20[j]["frame_idx"]),
                    }
                )
            stat["built_20hz"] += 1
            built_ids_20.add(traj_id)

        if build_10:
            samples_10 = downsample_samples(samples)
            frames_10 = build_frames(samples_10, delta_frame=args.delta_frame)
            if drop_first:
                frames_10 = drop_first_frame(frames_10)
            if len(frames_10) >= 5:
                out_dir_10 = out_meta_10 if args.inplace else tmp_meta_10
                assert out_dir_10 is not None
                (out_dir_10 / f"{traj_id}.json").write_text(json.dumps(frames_10, ensure_ascii=False))
                for j in range(HISTORY_WINDOW, len(frames_10)):
                    index_10.append(
                        {
                            "traj_id": traj_id,
                            "list_idx": j,
                            "frame_idx": int(frames_10[j]["frame_idx"]),
                        }
                    )
                stat["built_10hz"] += 1
                built_ids_10.add(traj_id)
            elif not build_20:
                stat["too_short"] += 1

        if i % 500 == 0:
            print(f"[Rebuild] progress {i}/{len(raw_files)} | built_20hz={stat['built_20hz']} built_10hz={stat['built_10hz']}")

    backup_dir = dataset_root / f"backup_before_meta_rebuild_{stamp}"
    backup_dir.mkdir(parents=True, exist_ok=True)

    if args.inplace:
        if build_20 and out_meta_20 is not None:
            for stale in out_meta_20.glob("*.json"):
                if stale.stem not in built_ids_20:
                    try:
                        stale.unlink()
                    except Exception:
                        pass
            stats_20 = compute_stats(out_meta_20)
            dst_idx20 = dataset_root / "index_map_20hz.json"
            dst_stats20 = dataset_root / "stats_20hz.json"
            if dst_idx20.exists():
                shutil.copy2(dst_idx20, backup_dir / "index_map_20hz.json")
            if dst_stats20.exists():
                shutil.copy2(dst_stats20, backup_dir / "stats_20hz.json")
            dst_idx20.write_text(json.dumps(index_20, ensure_ascii=False))
            dst_stats20.write_text(json.dumps(stats_20, ensure_ascii=False, indent=2))
        if build_10 and out_meta_10 is not None:
            for stale in out_meta_10.glob("*.json"):
                if stale.stem not in built_ids_10:
                    try:
                        stale.unlink()
                    except Exception:
                        pass
            stats_10 = compute_stats(out_meta_10)
            dst_idx10 = dataset_root / "index_map_10hz.json"
            dst_stats10 = dataset_root / "stats_10hz.json"
            if dst_idx10.exists():
                shutil.copy2(dst_idx10, backup_dir / "index_map_10hz.json")
            if dst_stats10.exists():
                shutil.copy2(dst_stats10, backup_dir / "stats_10hz.json")
            dst_idx10.write_text(json.dumps(index_10, ensure_ascii=False))
            dst_stats10.write_text(json.dumps(stats_10, ensure_ascii=False, indent=2))
    else:
        if build_20:
            assert tmp_meta_20 is not None
            stats_20 = compute_stats(tmp_meta_20)
            (tmp_root / "index_map_20hz.json").write_text(json.dumps(index_20, ensure_ascii=False))
            (tmp_root / "stats_20hz.json").write_text(json.dumps(stats_20, ensure_ascii=False, indent=2))
        if build_10:
            assert tmp_meta_10 is not None
            stats_10 = compute_stats(tmp_meta_10)
            (tmp_root / "index_map_10hz.json").write_text(json.dumps(index_10, ensure_ascii=False))
            (tmp_root / "stats_10hz.json").write_text(json.dumps(stats_10, ensure_ascii=False, indent=2))

        if build_20 and tmp_meta_20 is not None:
            safe_move_replace(tmp_meta_20, dataset_root / "meta_20hz", backup_dir)
            safe_move_replace(tmp_root / "index_map_20hz.json", dataset_root / "index_map_20hz.json", backup_dir)
            safe_move_replace(tmp_root / "stats_20hz.json", dataset_root / "stats_20hz.json", backup_dir)
        if build_10 and tmp_meta_10 is not None:
            safe_move_replace(tmp_meta_10, dataset_root / "meta_10hz", backup_dir)
            safe_move_replace(tmp_root / "index_map_10hz.json", dataset_root / "index_map_10hz.json", backup_dir)
            safe_move_replace(tmp_root / "stats_10hz.json", dataset_root / "stats_10hz.json", backup_dir)

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_root": str(dataset_root),
        "csv_root": str(csv_root),
        "only_hz": args.only_hz,
        "inplace": bool(args.inplace),
        "delta_frame": args.delta_frame,
        "obs_yaw_bias_deg": float(args.obs_yaw_bias_deg),
        "drop_first_frame": drop_first,
        "raw_meta_files_scanned": len(raw_files),
        "summary": dict(stat),
        "built_meta_20hz_files": len(list((dataset_root / "meta_20hz").glob("*.json"))),
        "built_meta_10hz_files": len(list((dataset_root / "meta_10hz").glob("*.json"))),
        "index_20hz_count": len(index_20),
        "index_10hz_count": len(index_10),
        "backup_dir": str(backup_dir),
    }
    report_path = dataset_root / f"meta_rebuild_report_{stamp}.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))

    # Best-effort cleanup.
    if tmp_root.exists():
        try:
            shutil.rmtree(tmp_root)
        except Exception:
            pass

    print("[Rebuild] done.")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

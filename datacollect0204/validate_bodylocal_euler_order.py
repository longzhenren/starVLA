#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Validate:
1) body_local delta_pos correctness (invertibility back to global delta)
2) Euler order consistency against quaternion (model RYP vs standard RPY)

Assumed model convention in this repo:
  trajectory.euler = [roll, yaw, pitch]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

try:
    from .delta_utils import compute_obs_deltas, rotate_vec_z, wrap_angle
except Exception:
    from delta_utils import compute_obs_deltas, rotate_vec_z, wrap_angle


def _stats(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"count": 0}
    a = sorted(values)
    n = len(a)

    def pct(p: float) -> float:
        if n == 1:
            return a[0]
        idx = int(round((n - 1) * p))
        return a[max(0, min(n - 1, idx))]

    return {
        "count": n,
        "mean": float(sum(a) / n),
        "p50": float(pct(0.50)),
        "p90": float(pct(0.90)),
        "p99": float(pct(0.99)),
        "max": float(a[-1]),
    }


def _l2(v: Sequence[float]) -> float:
    return math.sqrt(sum(float(x) * float(x) for x in v))


def _normalize_quat_wxyz(q: Sequence[float], eps: float = 1e-12) -> Tuple[float, float, float, float]:
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < eps:
        return (1.0, 0.0, 0.0, 0.0)
    w, x, y, z = w / n, x / n, y / n, z / n
    if w < 0.0:
        w, x, y, z = -w, -x, -y, -z
    return (w, x, y, z)


def _rpy_to_quat_wxyz(roll: float, pitch: float, yaw: float) -> Tuple[float, float, float, float]:
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return _normalize_quat_wxyz((w, x, y, z))


def _quat_angle_distance_rad(q1: Sequence[float], q2: Sequence[float]) -> float:
    a = _normalize_quat_wxyz(q1)
    b = _normalize_quat_wxyz(q2)
    dot = abs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3])
    dot = max(-1.0, min(1.0, dot))
    return 2.0 * math.acos(dot)


def _quat_wxyz_to_rpy(q: Sequence[float]) -> Tuple[float, float, float]:
    # Standard aerospace roll-pitch-yaw from quaternion [w, x, y, z].
    w, x, y, z = (float(v) for v in q)

    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    sinp = max(-1.0, min(1.0, sinp))
    pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def _iter_meta_files(meta_dir: Path, max_files: int | None) -> Iterable[Path]:
    files = sorted(meta_dir.glob("*.json"))
    if max_files is not None:
        files = files[:max_files]
    return files


def _validate_one_meta_file(frames: List[dict]) -> Dict[str, List[float] | int]:
    out: Dict[str, List[float] | int] = {
        "body_local_recon_pos_l2": [],
        "global_delta_vs_gt_pos_l2": [],
        "stored_delta_euler_vs_traj_derived_l2": [],
        "euler_model_hyp_quat_angle_rad": [],
        "euler_standard_hyp_quat_angle_rad": [],
        "model_hyp_better_count": 0,
        "standard_hyp_better_count": 0,
        "tie_count": 0,
    }
    n = len(frames)
    if n < 2:
        return out

    pos = [f["trajectory"]["pos"] for f in frames]
    att = [f["trajectory"]["att"] for f in frames]
    eul = [f["trajectory"]["euler"] for f in frames]  # expected [r, y, p]
    vel = [f["trajectory"]["linvel"] for f in frames]
    ang = [f["trajectory"]["angvel"] for f in frames]
    acc = [f["trajectory"]["linacc"] for f in frames]

    d_body = compute_obs_deltas(pos, att, eul, vel, ang, acc, delta_frame="body_local")
    d_glob = compute_obs_deltas(pos, att, eul, vel, ang, acc, delta_frame="global")

    for i in range(1, n):
        # ---- body_local invertibility check ----
        gt = [float(pos[i][j]) - float(pos[i - 1][j]) for j in range(3)]
        yaw_prev = float(eul[i - 1][1])  # because euler is [roll, yaw, pitch]
        recon = rotate_vec_z(d_body["obs_pos"][i], yaw_prev)
        out["body_local_recon_pos_l2"].append(_l2([recon[j] - gt[j] for j in range(3)]))
        out["global_delta_vs_gt_pos_l2"].append(_l2([float(d_glob["obs_pos"][i][j]) - gt[j] for j in range(3)]))

        # ---- stored delta euler consistency ----
        d_stored = frames[i].get("delta", {}).get("euler")
        if isinstance(d_stored, list) and len(d_stored) >= 3:
            expected_de = [
                wrap_angle(float(eul[i][0]) - float(eul[i - 1][0])),
                wrap_angle(float(eul[i][1]) - float(eul[i - 1][1])),
                wrap_angle(float(eul[i][2]) - float(eul[i - 1][2])),
            ]
            out["stored_delta_euler_vs_traj_derived_l2"].append(
                _l2([wrap_angle(float(d_stored[j]) - expected_de[j]) for j in range(3)])
            )

    for i in range(n):
        q = att[i]
        e = eul[i]
        roll = float(e[0])
        # Hypothesis A: euler stored as [roll, yaw, pitch]
        q_model = _rpy_to_quat_wxyz(roll, float(e[2]), float(e[1]))
        # Hypothesis B: euler stored as [roll, pitch, yaw]
        q_std = _rpy_to_quat_wxyz(roll, float(e[1]), float(e[2]))

        err_model = _quat_angle_distance_rad(q_model, q)
        err_std = _quat_angle_distance_rad(q_std, q)

        out["euler_model_hyp_quat_angle_rad"].append(err_model)
        out["euler_standard_hyp_quat_angle_rad"].append(err_std)

        if err_model + 1e-10 < err_std:
            out["model_hyp_better_count"] += 1
        elif err_std + 1e-10 < err_model:
            out["standard_hyp_better_count"] += 1
        else:
            out["tie_count"] += 1

    return out


def validate_meta_dir(meta_dir: Path, max_files: int | None = None) -> Dict[str, object]:
    files = list(_iter_meta_files(meta_dir, max_files))

    agg = {
        "body_local_recon_pos_l2": [],
        "global_delta_vs_gt_pos_l2": [],
        "stored_delta_euler_vs_traj_derived_l2": [],
        "euler_model_hyp_quat_angle_rad": [],
        "euler_standard_hyp_quat_angle_rad": [],
    }
    model_better = 0
    standard_better = 0
    tie = 0
    bad_files: List[str] = []

    for fp in files:
        try:
            frames = json.loads(fp.read_text())
            if not isinstance(frames, list) or len(frames) < 2:
                continue
            result = _validate_one_meta_file(frames)
        except Exception:
            bad_files.append(fp.name)
            continue

        for key in agg:
            agg[key].extend(result[key])  # type: ignore[index]
        model_better += int(result["model_hyp_better_count"])  # type: ignore[arg-type]
        standard_better += int(result["standard_hyp_better_count"])  # type: ignore[arg-type]
        tie += int(result["tie_count"])  # type: ignore[arg-type]

    total_votes = model_better + standard_better + tie
    model_ratio = float(model_better / total_votes) if total_votes else 0.0
    standard_ratio = float(standard_better / total_votes) if total_votes else 0.0

    return {
        "meta_dir": str(meta_dir),
        "files_scanned": len(files),
        "files_failed_to_parse": len(bad_files),
        "failed_examples": bad_files[:20],
        "body_local_recon_pos_l2": _stats(agg["body_local_recon_pos_l2"]),
        "global_delta_vs_gt_pos_l2": _stats(agg["global_delta_vs_gt_pos_l2"]),
        "stored_delta_euler_vs_traj_derived_l2": _stats(agg["stored_delta_euler_vs_traj_derived_l2"]),
        "euler_model_hyp_quat_angle_rad": _stats(agg["euler_model_hyp_quat_angle_rad"]),
        "euler_standard_hyp_quat_angle_rad": _stats(agg["euler_standard_hyp_quat_angle_rad"]),
        "euler_order_vote": {
            "model_ryp_better_count": model_better,
            "standard_rpy_better_count": standard_better,
            "tie_count": tie,
            "model_ryp_ratio": model_ratio,
            "standard_rpy_ratio": standard_ratio,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate body_local delta and Euler order consistency")
    parser.add_argument(
        "--meta-root",
        type=str,
        default="/media/user/APP/uav-flow3-3/uav-flow3-3",
        help="Dataset root containing meta_20hz/meta_10hz",
    )
    parser.add_argument("--max-files", type=int, default=None, help="Optional cap per meta dir")
    parser.add_argument(
        "--output",
        type=str,
        default="datacollect0204/audit_reports/bodylocal_euler_validation.json",
        help="Output report path",
    )
    args = parser.parse_args()

    root = Path(args.meta_root)
    report = {
        "meta_root": str(root),
        "meta_20hz": validate_meta_dir(root / "meta_20hz", args.max_files),
        "meta_10hz": validate_meta_dir(root / "meta_10hz", args.max_files),
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2))

    print("Validation complete.")
    for key in ["meta_20hz", "meta_10hz"]:
        part = report[key]
        print(f"\n[{key}]")
        print(
            "  body_local_recon_pos_l2.mean =",
            part["body_local_recon_pos_l2"].get("mean"),
        )
        print(
            "  euler model/std quat-angle mean =",
            part["euler_model_hyp_quat_angle_rad"].get("mean"),
            "/",
            part["euler_standard_hyp_quat_angle_rad"].get("mean"),
        )
        print("  euler_order_vote =", part["euler_order_vote"])


if __name__ == "__main__":
    main()

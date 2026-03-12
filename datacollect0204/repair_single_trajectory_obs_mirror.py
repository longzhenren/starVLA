#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Repair one trajectory CSV from data_origin.csv with strict OBS mirror transform.

Goal:
- Keep source dataset untouched (operate on copied trajectory directory).
- Rebuild target CSV from data_origin.csv, with OBS as primary truth.
- CMD fields are optional reference transform only.

Mirror definition:
- Reflection matrix S = diag(1, -1, 1), i.e. mirror over XZ plane.
- Polar vectors (pos, vel, acc): v' = S v
- Rotation matrix: R' = S R S
- Angular velocity (axial vector): w' = det(S) * S * w = -S w = [-wx, wy, -wz]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
from scipy.spatial.transform import Rotation


S = np.diag([1.0, -1.0, 1.0])


def wrap_angle(x: float) -> float:
    return (x + math.pi) % (2.0 * math.pi) - math.pi


def _f(row: Dict[str, str], key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, default))
    except Exception:
        return float(default)


def _setf(row: Dict[str, str], key: str, value: float) -> None:
    row[key] = f"{float(value):.8f}"


def mirror_quat_wxyz(q_wxyz: Iterable[float]) -> np.ndarray:
    w, x, y, z = [float(v) for v in q_wxyz]
    r = Rotation.from_quat([x, y, z, w])
    r_m = S @ r.as_matrix() @ S
    q_xyzw = Rotation.from_matrix(r_m).as_quat()
    return np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)


def quat_to_euler_xyz_wxyz(q_wxyz: Iterable[float]) -> Tuple[float, float, float]:
    w, x, y, z = [float(v) for v in q_wxyz]
    e = Rotation.from_quat([x, y, z, w]).as_euler("xyz", degrees=False)
    return float(e[0]), float(e[1]), float(e[2])


def euler_xyz_to_quat_wxyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    q_xyzw = Rotation.from_euler("xyz", [roll, pitch, yaw], degrees=False).as_quat()
    return np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)


def transform_obs_row_strict(row: Dict[str, str], angular_mode: str) -> Dict[str, str]:
    out = dict(row)

    # Position / linear velocity / linear acceleration: polar vectors
    if "obs_pos_y" in out:
        _setf(out, "obs_pos_y", -_f(row, "obs_pos_y"))
    if "obs_linvel_y" in out:
        _setf(out, "obs_linvel_y", -_f(row, "obs_linvel_y"))
    if "obs_linacc_y" in out:
        _setf(out, "obs_linacc_y", -_f(row, "obs_linacc_y"))

    # Angular velocity: axial vector under reflection
    if all(k in out for k in ("obs_angvel_x", "obs_angvel_y", "obs_angvel_z")):
        wx = _f(row, "obs_angvel_x")
        wy = _f(row, "obs_angvel_y")
        wz = _f(row, "obs_angvel_z")
        if angular_mode == "axial_reflect":
            _setf(out, "obs_angvel_x", -wx)
            _setf(out, "obs_angvel_y", +wy)
            _setf(out, "obs_angvel_z", -wz)
        elif angular_mode == "mirror_y":
            _setf(out, "obs_angvel_x", +wx)
            _setf(out, "obs_angvel_y", -wy)
            _setf(out, "obs_angvel_z", +wz)
        elif angular_mode == "keep":
            pass
        else:
            raise ValueError(f"Unsupported angular_mode: {angular_mode}")

    has_quat = all(k in out for k in ("obs_att_w", "obs_att_x", "obs_att_y", "obs_att_z"))
    has_euler = all(k in out for k in ("obs_roll", "obs_pitch", "obs_yaw"))

    if has_quat:
        q_old = [_f(row, "obs_att_w"), _f(row, "obs_att_x"), _f(row, "obs_att_y"), _f(row, "obs_att_z")]
        q_new = mirror_quat_wxyz(q_old)
        _setf(out, "obs_att_w", q_new[0])
        _setf(out, "obs_att_x", q_new[1])
        _setf(out, "obs_att_y", q_new[2])
        _setf(out, "obs_att_z", q_new[3])

        if has_euler:
            rr, pp, yy = quat_to_euler_xyz_wxyz(q_new)
            _setf(out, "obs_roll", rr)
            _setf(out, "obs_pitch", pp)
            _setf(out, "obs_yaw", wrap_angle(yy))
    elif has_euler:
        # Fallback: mirror from euler->quat->mirror->euler
        r0 = _f(row, "obs_roll")
        p0 = _f(row, "obs_pitch")
        y0 = _f(row, "obs_yaw")
        q0 = euler_xyz_to_quat_wxyz(r0, p0, y0)
        q1 = mirror_quat_wxyz(q0)
        rr, pp, yy = quat_to_euler_xyz_wxyz(q1)
        _setf(out, "obs_roll", rr)
        _setf(out, "obs_pitch", pp)
        _setf(out, "obs_yaw", wrap_angle(yy))

    return out


def transform_cmd_row_reference(row: Dict[str, str], yaw_plus_pi: bool) -> Dict[str, str]:
    out = dict(row)
    if "cmd_y" in out:
        _setf(out, "cmd_y", -_f(row, "cmd_y"))
    if "cmd_vy" in out:
        _setf(out, "cmd_vy", -_f(row, "cmd_vy"))
    if "cmd_ay" in out:
        _setf(out, "cmd_ay", -_f(row, "cmd_ay"))
    if yaw_plus_pi and "cmd_yaw" in out:
        _setf(out, "cmd_yaw", wrap_angle(_f(row, "cmd_yaw") + math.pi))
    return out


def corr(a: List[float], b: List[float]) -> float:
    if len(a) < 3 or len(b) != len(a):
        return float("nan")
    av = np.asarray(a, dtype=np.float64)
    bv = np.asarray(b, dtype=np.float64)
    sa = float(av.std())
    sb = float(bv.std())
    if sa < 1e-12 or sb < 1e-12:
        return float("nan")
    return float(np.corrcoef(av, bv)[0, 1])


def validate_rows(rows: List[Dict[str, str]]) -> Dict[str, float]:
    if len(rows) < 3:
        return {}

    t = np.array([_f(r, "sim_time") for r in rows], dtype=np.float64)
    y = np.array([_f(r, "obs_pos_y") for r in rows], dtype=np.float64)
    vy = np.array([_f(r, "obs_linvel_y") for r in rows], dtype=np.float64)
    dt = np.diff(t)
    dy = np.diff(y)
    valid = dt > 1e-9
    dpos_dt = np.zeros_like(dy)
    dpos_dt[valid] = dy[valid] / dt[valid]

    quat_euler_yaw_err = []
    quat_norm_err = []
    for r in rows:
        if not all(k in r for k in ("obs_att_w", "obs_att_x", "obs_att_y", "obs_att_z", "obs_roll", "obs_pitch", "obs_yaw")):
            continue
        qw, qx, qy, qz = _f(r, "obs_att_w"), _f(r, "obs_att_x"), _f(r, "obs_att_y"), _f(r, "obs_att_z")
        qn = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        quat_norm_err.append(abs(qn - 1.0))
        rr, pp, yy = quat_to_euler_xyz_wxyz([qw, qx, qy, qz])
        ey = _f(r, "obs_yaw")
        quat_euler_yaw_err.append(abs(wrap_angle(yy - ey)))

    return {
        "rows": float(len(rows)),
        "corr_obs_vy_vs_dposy_dt": corr(vy[1:].tolist(), dpos_dt.tolist()),
        "quat_norm_err_mean": float(np.mean(quat_norm_err)) if quat_norm_err else float("nan"),
        "quat_norm_err_max": float(np.max(quat_norm_err)) if quat_norm_err else float("nan"),
        "quat_euler_yaw_err_mean_rad": float(np.mean(quat_euler_yaw_err)) if quat_euler_yaw_err else float("nan"),
        "quat_euler_yaw_err_max_rad": float(np.max(quat_euler_yaw_err)) if quat_euler_yaw_err else float("nan"),
    }


def run(
    traj_dir: Path,
    source_csv_name: str,
    target_csv_name: str,
    backup_existing: bool,
    transform_cmd: bool,
    cmd_yaw_plus_pi: bool,
    angular_mode: str,
    dry_run: bool,
) -> Path:
    traj_dir = traj_dir.resolve()
    src_csv = traj_dir / source_csv_name
    dst_csv = traj_dir / target_csv_name
    if not src_csv.exists():
        raise FileNotFoundError(f"source csv not found: {src_csv}")

    with src_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise RuntimeError(f"empty header: {src_csv}")
        fieldnames = list(reader.fieldnames)
        src_rows = list(reader)
    if not src_rows:
        raise RuntimeError(f"empty csv rows: {src_csv}")

    out_rows = []
    for row in src_rows:
        row2 = transform_obs_row_strict(row, angular_mode=angular_mode)
        if transform_cmd:
            row2 = transform_cmd_row_reference(row2, yaw_plus_pi=cmd_yaw_plus_pi)
        out_rows.append(row2)

    if dry_run:
        return dst_csv

    if backup_existing and dst_csv.exists():
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        bak = dst_csv.with_name(f"{dst_csv.name}.bak_{ts}")
        shutil.copy2(dst_csv, bak)

    with dst_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "traj_dir": str(traj_dir),
        "source_csv": str(src_csv),
        "target_csv": str(dst_csv),
        "config": {
            "transform_cmd": transform_cmd,
            "cmd_yaw_plus_pi": cmd_yaw_plus_pi,
            "angular_mode": angular_mode,
            "obs_mirror_matrix": [[1, 0, 0], [0, -1, 0], [0, 0, 1]],
            "rotation_rule": "R' = S R S",
        },
        "validation_before_from_source": validate_rows(src_rows),
        "validation_after_target": validate_rows(out_rows),
    }
    report_path = traj_dir / "repair_obs_mirror_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return dst_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Repair one trajectory CSV with strict OBS mirror transform.")
    parser.add_argument("--traj-dir", type=str, required=True, help="Trajectory directory path")
    parser.add_argument("--source-csv", type=str, default="data_origin.csv", help="Source CSV file name")
    parser.add_argument("--target-csv", type=str, default="data.csv", help="Target CSV file name")
    parser.add_argument("--no-backup", action="store_true", help="Do not backup existing target CSV")
    parser.add_argument("--skip-cmd", action="store_true", help="Do not transform cmd fields")
    parser.add_argument("--cmd-no-yaw-plus-pi", action="store_true", help="Do not apply +pi on cmd_yaw")
    parser.add_argument(
        "--angular-mode",
        type=str,
        default="axial_reflect",
        choices=["axial_reflect", "mirror_y", "keep"],
        help="How to transform obs_angvel",
    )
    parser.add_argument("--dry-run", action="store_true", help="Parse and transform in memory only")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dst = run(
        traj_dir=Path(args.traj_dir),
        source_csv_name=args.source_csv,
        target_csv_name=args.target_csv,
        backup_existing=(not args.no_backup),
        transform_cmd=(not args.skip_cmd),
        cmd_yaw_plus_pi=(not args.cmd_no_yaw_plus_pi),
        angular_mode=args.angular_mode,
        dry_run=args.dry_run,
    )
    print(f"[repair] done: {dst}")


if __name__ == "__main__":
    main()


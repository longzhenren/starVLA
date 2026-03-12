#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Audit coordinate-fix and delta pipeline consistency.

Checks:
1) CSV pair audit:
   - Find directories containing both data_origin.csv and data.csv
   - Detect which columns changed
   - Detect suspicious "cmd-only changed, obs untouched" patterns
   - Compute cmd-vs-obs physical consistency metrics before/after

2) Meta delta audit:
   - For meta_20hz/meta_10hz frame-list JSON files
   - Compare stored delta.pos with adjacent-frame displacement
   - Compare against trajectory-local/body-local displacement hypotheses
   - Detect downsample-without-delta-recompute issues
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


def wrap_angle(x: float) -> float:
    return (x + math.pi) % (2.0 * math.pi) - math.pi


def rot_z(theta: float) -> List[List[float]]:
    c, s = math.cos(theta), math.sin(theta)
    return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]


def mat_vec_mul(m: Sequence[Sequence[float]], v: Sequence[float]) -> List[float]:
    return [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]


def vec_sub(a: Sequence[float], b: Sequence[float]) -> List[float]:
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def l2(v: Sequence[float]) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def percentile(sorted_vals: Sequence[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(p * (len(sorted_vals) - 1)))
    return float(sorted_vals[idx])


def summarize(values: Sequence[float]) -> Dict[str, float]:
    if not values:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p90": 0.0, "p99": 0.0, "max": 0.0}
    arr = sorted(float(v) for v in values)
    return {
        "count": len(arr),
        "mean": float(mean(arr)),
        "p50": percentile(arr, 0.5),
        "p90": percentile(arr, 0.9),
        "p99": percentile(arr, 0.99),
        "max": arr[-1],
    }


def try_float(s: str) -> Optional[float]:
    try:
        return float(s)
    except Exception:
        return None


def rows_changed_columns(rows_a: List[Dict[str, str]], rows_b: List[Dict[str, str]], eps: float = 1e-8) -> List[str]:
    cols = list(rows_a[0].keys())
    changed: List[str] = []
    for col in cols:
        same = True
        for ra, rb in zip(rows_a, rows_b):
            va = ra.get(col, "").strip()
            vb = rb.get(col, "").strip()
            if va == "" and vb == "":
                continue
            fa = try_float(va)
            fb = try_float(vb)
            if fa is None or fb is None:
                if va != vb:
                    same = False
                    break
            else:
                if abs(fa - fb) > eps:
                    same = False
                    break
        if not same:
            changed.append(col)
    return changed


def compute_cmd_obs_errors(rows: List[Dict[str, str]]) -> Dict[str, Dict[str, float]]:
    pos_errs: List[float] = []
    yaw_errs: List[float] = []

    has_pos = all(k in rows[0] for k in ["cmd_x", "cmd_y", "cmd_z", "obs_pos_x", "obs_pos_y", "obs_pos_z"])
    has_yaw = all(k in rows[0] for k in ["cmd_yaw", "obs_yaw"])

    for r in rows:
        if has_pos:
            cx = try_float(r.get("cmd_x", ""))
            cy = try_float(r.get("cmd_y", ""))
            cz = try_float(r.get("cmd_z", ""))
            ox = try_float(r.get("obs_pos_x", ""))
            oy = try_float(r.get("obs_pos_y", ""))
            oz = try_float(r.get("obs_pos_z", ""))
            if None not in (cx, cy, cz, ox, oy, oz):
                pos_errs.append(l2([cx - ox, cy - oy, cz - oz]))

        if has_yaw:
            cyaw = try_float(r.get("cmd_yaw", ""))
            oyaw = try_float(r.get("obs_yaw", ""))
            if cyaw is not None and oyaw is not None:
                yaw_errs.append(abs(wrap_angle(cyaw - oyaw)))

    return {
        "pos_l2": summarize(pos_errs),
        "yaw_abs_rad": summarize(yaw_errs),
    }


@dataclass
class CsvAuditResult:
    total_pairs: int
    pattern_counter: Counter
    suspicious_pairs: int
    suspicious_examples: List[str]
    cmd_obs_error_origin: Dict[str, Dict[str, float]]
    cmd_obs_error_fixed: Dict[str, Dict[str, float]]


def audit_csv_pairs(csv_root: Path, max_pairs: int = 0) -> CsvAuditResult:
    pair_dirs = []
    for d in csv_root.rglob("*"):
        if not d.is_dir():
            continue
        if (d / "data_origin.csv").exists() and (d / "data.csv").exists():
            pair_dirs.append(d)
    pair_dirs = sorted(pair_dirs)
    if max_pairs > 0:
        pair_dirs = pair_dirs[:max_pairs]

    pattern_counter: Counter = Counter()
    suspicious_examples: List[str] = []
    all_origin_pos: List[float] = []
    all_origin_yaw: List[float] = []
    all_fixed_pos: List[float] = []
    all_fixed_yaw: List[float] = []
    suspicious_pairs = 0

    for d in pair_dirs:
        with (d / "data_origin.csv").open("r", encoding="utf-8") as f:
            rows_o = list(csv.DictReader(f))
        with (d / "data.csv").open("r", encoding="utf-8") as f:
            rows_f = list(csv.DictReader(f))
        if not rows_o or len(rows_o) != len(rows_f):
            continue

        changed = rows_changed_columns(rows_o, rows_f)
        pattern_counter[tuple(changed)] += 1

        cmd_cols_changed = any(c.startswith("cmd_") for c in changed)
        obs_cols_changed = any(c.startswith("obs_") for c in changed)
        if cmd_cols_changed and not obs_cols_changed:
            suspicious_pairs += 1
            if len(suspicious_examples) < 20:
                suspicious_examples.append(str(d))

        err_o = compute_cmd_obs_errors(rows_o)
        err_f = compute_cmd_obs_errors(rows_f)
        all_origin_pos.extend([err_o["pos_l2"]["mean"]])
        all_origin_yaw.extend([err_o["yaw_abs_rad"]["mean"]])
        all_fixed_pos.extend([err_f["pos_l2"]["mean"]])
        all_fixed_yaw.extend([err_f["yaw_abs_rad"]["mean"]])

    return CsvAuditResult(
        total_pairs=len(pair_dirs),
        pattern_counter=pattern_counter,
        suspicious_pairs=suspicious_pairs,
        suspicious_examples=suspicious_examples,
        cmd_obs_error_origin={
            "pos_l2_mean_per_traj": summarize(all_origin_pos),
            "yaw_abs_rad_mean_per_traj": summarize(all_origin_yaw),
        },
        cmd_obs_error_fixed={
            "pos_l2_mean_per_traj": summarize(all_fixed_pos),
            "yaw_abs_rad_mean_per_traj": summarize(all_fixed_yaw),
        },
    )


def infer_yaw_index_from_std(eulers: List[Sequence[float]]) -> int:
    # Candidate indexes for yaw in common formats:
    # [roll, yaw, pitch] -> 1, [roll, pitch, yaw] -> 2
    vals1 = [float(e[1]) for e in eulers if len(e) >= 3]
    vals2 = [float(e[2]) for e in eulers if len(e) >= 3]
    if len(vals1) < 2 or len(vals2) < 2:
        return 1
    mean1 = sum(vals1) / len(vals1)
    mean2 = sum(vals2) / len(vals2)
    var1 = sum((v - mean1) ** 2 for v in vals1) / len(vals1)
    var2 = sum((v - mean2) ** 2 for v in vals2) / len(vals2)
    return 1 if var1 >= var2 else 2


def audit_meta_dir(meta_dir: Path, max_files: int = 0) -> Dict[str, object]:
    files = sorted(meta_dir.glob("*.json"))
    if max_files > 0:
        files = files[:max_files]

    err_global: List[float] = []
    err_traj_local: List[float] = []
    err_body_local: List[float] = []
    err_euler_wrap: List[float] = []
    frame_gaps: List[int] = []
    files_with_data = 0

    for fp in files:
        try:
            frames = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(frames, list) or len(frames) < 2:
            continue
        if "trajectory" not in frames[0] or "delta" not in frames[0]:
            continue
        if "pos" not in frames[0]["trajectory"] or "euler" not in frames[0]["trajectory"]:
            continue
        if "pos" not in frames[0]["delta"]:
            continue

        files_with_data += 1
        eulers = [f["trajectory"].get("euler", [0.0, 0.0, 0.0]) for f in frames]
        yaw_idx = infer_yaw_index_from_std(eulers)
        yaw0 = float(eulers[0][yaw_idx])
        r0 = rot_z(-yaw0)

        for i in range(1, len(frames)):
            c = frames[i]
            p = frames[i - 1]
            try:
                cpos = [float(x) for x in c["trajectory"]["pos"]]
                ppos = [float(x) for x in p["trajectory"]["pos"]]
                d_st = [float(x) for x in c["delta"]["pos"]]
                d_glb = vec_sub(cpos, ppos)
                d_traj = mat_vec_mul(r0, d_glb)
                yaw_prev = float(p["trajectory"]["euler"][yaw_idx])
                d_body = mat_vec_mul(rot_z(-yaw_prev), d_glb)

                err_global.append(l2(vec_sub(d_st, d_glb)))
                err_traj_local.append(l2(vec_sub(d_st, d_traj)))
                err_body_local.append(l2(vec_sub(d_st, d_body)))

                if "euler" in c["delta"] and "euler" in p["trajectory"] and "euler" in c["trajectory"]:
                    de_st = [float(x) for x in c["delta"]["euler"]]
                    e_c = [float(x) for x in c["trajectory"]["euler"]]
                    e_p = [float(x) for x in p["trajectory"]["euler"]]
                    de_wr = [wrap_angle(e_c[j] - e_p[j]) for j in range(min(3, len(e_c), len(e_p)))]
                    if len(de_st) >= 3:
                        err_euler_wrap.append(math.sqrt(sum((de_st[j] - de_wr[j]) ** 2 for j in range(3))))

                if "frame_idx" in c and "frame_idx" in p:
                    frame_gaps.append(int(c["frame_idx"]) - int(p["frame_idx"]))
            except Exception:
                continue

    return {
        "meta_dir": str(meta_dir),
        "files_scanned": len(files),
        "files_with_trajectory_delta": files_with_data,
        "frame_idx_gap": summarize(frame_gaps),
        "stored_vs_adjacent_global_delta_pos_l2": summarize(err_global),
        "stored_vs_adjacent_traj_local_delta_pos_l2": summarize(err_traj_local),
        "stored_vs_adjacent_body_local_delta_pos_l2": summarize(err_body_local),
        "stored_vs_wrapped_adjacent_euler_delta_l2": summarize(err_euler_wrap),
    }


def top_patterns(counter: Counter, top_k: int = 10) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    for cols, cnt in counter.most_common(top_k):
        out.append({"count": cnt, "changed_columns": list(cols)})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit cmd/obs fixes and delta consistency.")
    parser.add_argument("--csv-root", type=str, default="", help="Root dir containing data_origin.csv/data.csv pairs")
    parser.add_argument("--meta-root", type=str, default="", help="Dataset root containing meta_20hz/meta_10hz")
    parser.add_argument("--max-csv-pairs", type=int, default=0, help="Limit csv pairs for quick audit")
    parser.add_argument("--max-meta-files", type=int, default=0, help="Limit meta files per hz for quick audit")
    parser.add_argument("--output", type=str, default="", help="Output report json path")
    args = parser.parse_args()

    report: Dict[str, object] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "inputs": {
            "csv_root": args.csv_root,
            "meta_root": args.meta_root,
            "max_csv_pairs": args.max_csv_pairs,
            "max_meta_files": args.max_meta_files,
        },
    }

    if args.csv_root:
        csv_root = Path(args.csv_root).expanduser().resolve()
        csv_audit = audit_csv_pairs(csv_root, max_pairs=args.max_csv_pairs)
        report["csv_audit"] = {
            "total_pairs": csv_audit.total_pairs,
            "suspicious_pairs_cmd_only": csv_audit.suspicious_pairs,
            "suspicious_examples": csv_audit.suspicious_examples,
            "top_change_patterns": top_patterns(csv_audit.pattern_counter, top_k=10),
            "cmd_obs_error_origin": csv_audit.cmd_obs_error_origin,
            "cmd_obs_error_fixed": csv_audit.cmd_obs_error_fixed,
        }

    if args.meta_root:
        root = Path(args.meta_root).expanduser().resolve()
        meta_sections: Dict[str, object] = {}
        for sub in ("meta_20hz", "meta_10hz"):
            d = root / sub
            if d.exists():
                meta_sections[sub] = audit_meta_dir(d, max_files=args.max_meta_files)
        report["meta_audit"] = meta_sections

    out_path: Path
    if args.output:
        out_path = Path(args.output).expanduser().resolve()
    else:
        default_dir = Path(__file__).resolve().parent / "audit_reports"
        default_dir.mkdir(parents=True, exist_ok=True)
        out_path = default_dir / f"audit_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[Audit] Report saved to: {out_path}")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

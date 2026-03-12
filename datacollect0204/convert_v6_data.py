#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将 v6 采集的数据转换为训练管线期望的 JSON 格式。

Euler 约定:
  - 输入 CSV: obs_roll / obs_pitch / obs_yaw
  - 输出 JSON: [roll, yaw, pitch]

Delta 约定:
  - 默认 delta_pos 使用 trajectory_local（按首帧 yaw 对齐的局部坐标）
  - 可选 global / body_local
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

try:
    from .delta_utils import compute_obs_deltas, transform_motion_series
except Exception:
    from delta_utils import compute_obs_deltas, transform_motion_series


def _parse_rows(rows: List[Dict[str, str]]) -> Dict[str, List[List[float]]]:
    timestamps = []
    obs_pos = []
    obs_att = []
    obs_euler = []
    obs_linvel = []
    obs_angvel = []
    obs_linacc = []
    cmd_pos = []
    cmd_euler = []
    cmd_linvel = []
    cmd_linacc = []

    for row in rows:
        timestamps.append(float(row["sim_time"]))
        obs_pos.append([float(row["obs_pos_x"]), float(row["obs_pos_y"]), float(row["obs_pos_z"])])
        obs_att.append([float(row["obs_att_w"]), float(row["obs_att_x"]), float(row["obs_att_y"]), float(row["obs_att_z"])])
        # [roll, yaw, pitch]
        obs_euler.append([float(row["obs_roll"]), float(row["obs_yaw"]), float(row["obs_pitch"])])
        obs_linvel.append([float(row["obs_linvel_x"]), float(row["obs_linvel_y"]), float(row["obs_linvel_z"])])
        obs_angvel.append([float(row["obs_angvel_x"]), float(row["obs_angvel_y"]), float(row["obs_angvel_z"])])
        obs_linacc.append([float(row["obs_linacc_x"]), float(row["obs_linacc_y"]), float(row["obs_linacc_z"])])

        cmd_pos.append([float(row["cmd_x"]), float(row["cmd_y"]), float(row["cmd_z"])])
        cmd_euler.append([float(row["cmd_roll"]), float(row["cmd_yaw"]), float(row["cmd_pitch"])])
        cmd_linvel.append([float(row["cmd_vx"]), float(row["cmd_vy"]), float(row["cmd_vz"])])
        cmd_linacc.append([float(row["cmd_ax"]), float(row["cmd_ay"]), float(row["cmd_az"])])

    return {
        "timestamps": timestamps,
        "obs_pos": obs_pos,
        "obs_att": obs_att,
        "obs_euler": obs_euler,
        "obs_linvel": obs_linvel,
        "obs_angvel": obs_angvel,
        "obs_linacc": obs_linacc,
        "cmd_pos": cmd_pos,
        "cmd_euler": cmd_euler,
        "cmd_linvel": cmd_linvel,
        "cmd_linacc": cmd_linacc,
    }


def convert_v6_to_json(collected_dir: str, source_dir: str, delta_frame: str = "trajectory_local") -> None:
    collected_path = Path(collected_dir)
    source_path = Path(source_dir)

    total = 0
    success = 0

    for traj_dir in sorted(collected_path.iterdir()):
        if not traj_dir.is_dir():
            continue
        total += 1
        traj_name = traj_dir.name

        csv_file = source_path / traj_name / "data.csv"
        if not csv_file.exists():
            print(f"[{total}] 跳过 {traj_name}: 源 CSV 文件不存在")
            continue

        try:
            with csv_file.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
        except Exception as e:
            print(f"[{total}] 跳过 {traj_name}: 读取 CSV 失败 - {e}")
            continue

        if not rows:
            print(f"[{total}] 跳过 {traj_name}: CSV 文件为空")
            continue

        first_row = rows[0]
        first_frame = {
            "time": float(first_row["sim_time"]),
            "pos": [float(first_row["obs_pos_x"]), float(first_row["obs_pos_y"]), float(first_row["obs_pos_z"])],
            "att": [float(first_row["obs_att_w"]), float(first_row["obs_att_x"]), float(first_row["obs_att_y"]), float(first_row["obs_att_z"])],
            "euler": [float(first_row["obs_roll"]), float(first_row["obs_yaw"]), float(first_row["obs_pitch"])],
            "linvel": [float(first_row["obs_linvel_x"]), float(first_row["obs_linvel_y"]), float(first_row["obs_linvel_z"])],
            "angvel": [float(first_row["obs_angvel_x"]), float(first_row["obs_angvel_y"]), float(first_row["obs_angvel_z"])],
            "linacc": [float(first_row["obs_linacc_x"]), float(first_row["obs_linacc_y"]), float(first_row["obs_linacc_z"])],
        }

        trajectory = _parse_rows(rows)
        motion = transform_motion_series(
            obs_euler_ryp=trajectory["obs_euler"],
            obs_linvel=trajectory["obs_linvel"],
            obs_angvel=trajectory["obs_angvel"],
            obs_linacc=trajectory["obs_linacc"],
            motion_frame=delta_frame,
        )
        trajectory["obs_linvel"] = motion["linvel"]
        trajectory["obs_angvel"] = motion["angvel"]
        trajectory["obs_linacc"] = motion["linacc"]

        delta = compute_obs_deltas(
            obs_pos=trajectory["obs_pos"],
            obs_att_wxyz=trajectory["obs_att"],
            obs_euler_ryp=trajectory["obs_euler"],
            obs_linvel=trajectory["obs_linvel"],
            obs_angvel=trajectory["obs_angvel"],
            obs_linacc=trajectory["obs_linacc"],
            delta_frame=delta_frame,
        )

        json_data = {
            "first_frame": first_frame,
            "trajectory": trajectory,
            "delta": delta,
            "instruction": "",
            "instruction_unified": "",
            "target_description": "",
            "delta_config": {
                "position_frame": delta_frame,
                "motion_frame": delta_frame,
                "euler_order": "[roll, yaw, pitch]",
            },
        }

        json_file = traj_dir / f"{traj_name}.json"
        with json_file.open("w", encoding="utf-8") as f:
            json.dump(json_data, f, indent=2, ensure_ascii=False)

        success += 1
        if success % 50 == 0:
            print(f"进度: {success}/{total}")

    print(f"\n转换完成: {success}/{total} 个轨迹 (delta_frame={delta_frame})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert V6 CSV to training JSON")
    parser.add_argument("collected_dir", type=str, help="渲染输出目录（包含轨迹子目录）")
    parser.add_argument("source_dir", type=str, help="源 CSV 根目录")
    parser.add_argument(
        "--delta-frame",
        type=str,
        default="trajectory_local",
        choices=["global", "trajectory_local", "body_local"],
        help="delta_pos 坐标系 (默认 trajectory_local)",
    )
    args = parser.parse_args()
    convert_v6_to_json(args.collected_dir, args.source_dir, delta_frame=args.delta_frame)


if __name__ == "__main__":
    main()

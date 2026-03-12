#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Utilities for trajectory delta and motion-frame computation."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def rotate_vec_z(vec_xyz: Sequence[float], yaw_rad: float) -> List[float]:
    """Rotate a 3D vector around Z axis."""
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    x, y, z = float(vec_xyz[0]), float(vec_xyz[1]), float(vec_xyz[2])
    return [c * x - s * y, s * x + c * y, z]


def get_motion_reference_yaws(
    obs_euler_ryp: Sequence[Sequence[float]],
    frame: str,
) -> List[float]:
    """
    Reference yaw (rad) for each timestep under target frame.

    - global:          all zeros (no rotation)
    - trajectory_local: all use yaw(first_frame)
    - body_local:      i=0 uses yaw0; i>0 uses yaw(i-1)
    """
    n = len(obs_euler_ryp)
    if n == 0:
        return []
    if frame == "global":
        return [0.0] * n
    yaw0 = float(obs_euler_ryp[0][1])
    if frame == "trajectory_local":
        return [yaw0] * n
    if frame == "body_local":
        refs = [yaw0]
        for i in range(1, n):
            refs.append(float(obs_euler_ryp[i - 1][1]))
        return refs
    raise ValueError(f"Unsupported frame: {frame}")


def rotate_series_to_frame(
    vec_series_xyz: Sequence[Sequence[float]],
    obs_euler_ryp: Sequence[Sequence[float]],
    frame: str,
) -> List[List[float]]:
    """Rotate a vector time-series into target frame using yaw-only alignment."""
    if frame == "global":
        return [[float(v[0]), float(v[1]), float(v[2])] for v in vec_series_xyz]
    refs = get_motion_reference_yaws(obs_euler_ryp, frame=frame)
    out: List[List[float]] = []
    for i, v in enumerate(vec_series_xyz):
        out.append(rotate_vec_z(v, -refs[i]))
    return out


def transform_motion_series(
    obs_euler_ryp: Sequence[Sequence[float]],
    obs_linvel: Sequence[Sequence[float]],
    obs_angvel: Sequence[Sequence[float]],
    obs_linacc: Sequence[Sequence[float]],
    motion_frame: str,
) -> Dict[str, List[List[float]]]:
    """
    Rotate motion fields into selected frame.

    Notes:
    - This is proper rotation (no mirror), so angvel is rotated the same way.
    - For body_local, we use previous-frame yaw as reference, matching delta_pos body_local definition.
    """
    return {
        "linvel": rotate_series_to_frame(obs_linvel, obs_euler_ryp, frame=motion_frame),
        "angvel": rotate_series_to_frame(obs_angvel, obs_euler_ryp, frame=motion_frame),
        "linacc": rotate_series_to_frame(obs_linacc, obs_euler_ryp, frame=motion_frame),
    }


def quat_conj_wxyz(q: Sequence[float]) -> List[float]:
    return [float(q[0]), -float(q[1]), -float(q[2]), -float(q[3])]


def quat_mul_wxyz(q1: Sequence[float], q2: Sequence[float]) -> List[float]:
    """Quaternion multiplication for [w, x, y, z]."""
    w1, x1, y1, z1 = (float(v) for v in q1)
    w2, x2, y2, z2 = (float(v) for v in q2)
    return [
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ]


def normalize_quat_wxyz(q: Sequence[float], eps: float = 1e-12) -> List[float]:
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < eps:
        return [1.0, 0.0, 0.0, 0.0]
    out = [w / n, x / n, y / n, z / n]
    # Keep scalar part non-negative to reduce sign flips.
    if out[0] < 0.0:
        out = [-v for v in out]
    return out


def _pos_delta(
    curr_pos: Sequence[float],
    prev_pos: Sequence[float],
    yaw0: float,
    yaw_prev: float,
    delta_frame: str,
) -> List[float]:
    d = [
        float(curr_pos[0]) - float(prev_pos[0]),
        float(curr_pos[1]) - float(prev_pos[1]),
        float(curr_pos[2]) - float(prev_pos[2]),
    ]
    if delta_frame == "global":
        return d
    if delta_frame == "trajectory_local":
        return rotate_vec_z(d, -yaw0)
    if delta_frame == "body_local":
        return rotate_vec_z(d, -yaw_prev)
    raise ValueError(f"Unsupported delta_frame: {delta_frame}")


def compute_obs_deltas(
    obs_pos: Sequence[Sequence[float]],
    obs_att_wxyz: Sequence[Sequence[float]],
    obs_euler_ryp: Sequence[Sequence[float]],
    obs_linvel: Sequence[Sequence[float]],
    obs_angvel: Sequence[Sequence[float]],
    obs_linacc: Sequence[Sequence[float]],
    delta_frame: str = "trajectory_local",
) -> Dict[str, List[List[float]]]:
    """
    Compute per-step deltas from observation trajectories.

    Args:
        obs_euler_ryp: Euler in [roll, yaw, pitch].
        delta_frame:
          - global:        delta_pos in global/world frame
          - trajectory_local: delta_pos rotated by -yaw(first_frame)
          - body_local:    delta_pos rotated by -yaw(prev_frame)
    """
    n = len(obs_pos)
    if n == 0:
        return {
            "obs_pos": [],
            "obs_att": [],
            "obs_euler": [],
            "obs_linvel": [],
            "obs_angvel": [],
            "obs_linacc": [],
        }

    yaw0 = float(obs_euler_ryp[0][1])

    d_pos: List[List[float]] = [[0.0, 0.0, 0.0]]
    d_att: List[List[float]] = [[0.0, 0.0, 0.0, 0.0]]
    d_eul: List[List[float]] = [[0.0, 0.0, 0.0]]
    d_vel: List[List[float]] = [[0.0, 0.0, 0.0]]
    d_ang: List[List[float]] = [[0.0, 0.0, 0.0]]
    d_acc: List[List[float]] = [[0.0, 0.0, 0.0]]

    for i in range(1, n):
        yaw_prev = float(obs_euler_ryp[i - 1][1])
        d_pos.append(_pos_delta(obs_pos[i], obs_pos[i - 1], yaw0, yaw_prev, delta_frame))

        q_rel = quat_mul_wxyz(obs_att_wxyz[i], quat_conj_wxyz(obs_att_wxyz[i - 1]))
        d_att.append(normalize_quat_wxyz(q_rel))

        d_eul.append([
            wrap_angle(float(obs_euler_ryp[i][0]) - float(obs_euler_ryp[i - 1][0])),
            wrap_angle(float(obs_euler_ryp[i][1]) - float(obs_euler_ryp[i - 1][1])),
            wrap_angle(float(obs_euler_ryp[i][2]) - float(obs_euler_ryp[i - 1][2])),
        ])

        d_vel.append([
            float(obs_linvel[i][0]) - float(obs_linvel[i - 1][0]),
            float(obs_linvel[i][1]) - float(obs_linvel[i - 1][1]),
            float(obs_linvel[i][2]) - float(obs_linvel[i - 1][2]),
        ])
        d_ang.append([
            float(obs_angvel[i][0]) - float(obs_angvel[i - 1][0]),
            float(obs_angvel[i][1]) - float(obs_angvel[i - 1][1]),
            float(obs_angvel[i][2]) - float(obs_angvel[i - 1][2]),
        ])
        d_acc.append([
            float(obs_linacc[i][0]) - float(obs_linacc[i - 1][0]),
            float(obs_linacc[i][1]) - float(obs_linacc[i - 1][1]),
            float(obs_linacc[i][2]) - float(obs_linacc[i - 1][2]),
        ])

    return {
        "obs_pos": d_pos,
        "obs_att": d_att,
        "obs_euler": d_eul,
        "obs_linvel": d_vel,
        "obs_angvel": d_ang,
        "obs_linacc": d_acc,
    }

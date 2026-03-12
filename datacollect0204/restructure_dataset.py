#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
restructure_dataset.py — 将 convert_v6_data.py 的输出重组为 V2 Dataloader 格式。

输入: convert_v6_data.py 产出的轨迹 JSON 目录
输出:
  <output_dir>/
    meta_<hz>hz/          每条轨迹一个 JSON，内含 per-frame 扁平数组
    images/<traj_id>/     符号链接或拷贝（可选）
    index_map_<hz>hz.json 全局样本索引
    stats_delta_<hz>hz.json 全局归一化统计量

per-frame JSON 格式 (V2 Dataloader 读取):
  [
    {
      "frame_idx": 0,           // 对应图像文件名 000000.jpg
      "timestamp": 9.9,
      "pos":    [x, y, z],      // 绝对位置
      "att":    [roll, yaw, pitch],  // 绝对欧拉角 — 注意是 [roll, yaw, pitch] 顺序
      "linvel": [vx, vy, vz],   // 线速度
      "linacc": [ax, ay, az]    // 线加速度
    },
    ...
  ]

index_map 格式:
  [
    {"traj_id": "2025-03-14_14-46-22_log", "list_idx": 5, "frame_idx": 10},
    ...
  ]
"""

import os
import sys
import json
import math
import argparse
import numpy as np
from pathlib import Path
from glob import glob
from tqdm import tqdm


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def downsample_indices(n_frames: int, source_hz: float, target_hz: float):
    """返回降采样后保留的帧索引列表。"""
    if target_hz >= source_hz or target_hz <= 0:
        return list(range(n_frames))
    step = source_hz / target_hz
    indices = []
    pos = 0.0
    while int(round(pos)) < n_frames:
        indices.append(int(round(pos)))
        pos += step
    return indices


def restructure_trajectory(traj_json: dict, target_hz: float, source_hz: float):
    """
    将 convert_v6_data.py 的 trajectory-level JSON 转为 per-frame 扁平数组。
    """
    traj = traj_json["trajectory"]
    timestamps = traj["timestamps"]
    n_frames = len(timestamps)

    if n_frames < 2:
        return []

    if source_hz <= 0:
        dts = [timestamps[i+1] - timestamps[i] for i in range(min(20, n_frames - 1)) if timestamps[i+1] > timestamps[i]]
        source_hz = 1.0 / np.mean(dts) if dts else 18.0

    keep_indices = downsample_indices(n_frames, source_hz, target_hz)

    instruction = traj_json.get("instruction_unified") or traj_json.get("instruction", "")

    frames = []
    for list_idx, src_idx in enumerate(keep_indices):
        frame = {
            "frame_idx": src_idx,
            "timestamp": timestamps[src_idx],
            "pos": traj["obs_pos"][src_idx],
            "att": traj["obs_euler"][src_idx],       # [roll, yaw, pitch] — convert_v6 已交换
            "linvel": traj["obs_linvel"][src_idx],
            "linacc": traj["obs_linacc"][src_idx],
            "instruction": instruction,
        }
        frames.append(frame)

    return frames


def build_index_map(meta_dir: str, history_window: int = 4, future_horizon: int = 16):
    """
    构建全局 index_map：每个样本 = (traj_id, list_idx, frame_idx)。
    约束: list_idx >= history_window, list_idx + future_horizon < len(frames)
    """
    index_map = []
    meta_files = sorted(glob(os.path.join(meta_dir, "*.json")))

    for fpath in meta_files:
        traj_id = os.path.splitext(os.path.basename(fpath))[0]
        with open(fpath, "r") as f:
            frames = json.load(f)

        n = len(frames)
        for list_idx in range(history_window, n - future_horizon):
            index_map.append({
                "traj_id": traj_id,
                "list_idx": list_idx,
                "frame_idx": frames[list_idx]["frame_idx"],
            })

    return index_map


def compute_delta_stats(meta_dir: str):
    """
    计算 pos/att/vel/acc 的 delta 统计量，输出与 calc_stat.py 兼容的格式。
    """
    all_delta_pos = []
    all_delta_att = []
    all_vel = []
    all_acc = []

    meta_files = sorted(glob(os.path.join(meta_dir, "*.json")))
    for fpath in tqdm(meta_files, desc="Computing stats"):
        with open(fpath, "r") as f:
            frames = json.load(f)
        for i in range(1, len(frames)):
            c, p = frames[i], frames[i - 1]
            d_pos = [c["pos"][j] - p["pos"][j] for j in range(3)]
            d_att = [wrap_angle(c["att"][j] - p["att"][j]) for j in range(3)]
            all_delta_pos.append(d_pos)
            all_delta_att.append(d_att)
            all_vel.append(c["linvel"])
            all_acc.append(c["linacc"])

    if not all_delta_pos:
        return {}

    arr_pos = np.array(all_delta_pos, dtype=np.float32)
    arr_att = np.array(all_delta_att, dtype=np.float32)
    arr_vel = np.array(all_vel, dtype=np.float32)
    arr_acc = np.array(all_acc, dtype=np.float32)

    stats = {
        "vel_mean": np.mean(arr_vel, axis=0).tolist(),
        "vel_std": np.std(arr_vel, axis=0).tolist(),
        "vel_p01": np.percentile(arr_vel, 1, axis=0).tolist(),
        "vel_p99": np.percentile(arr_vel, 99, axis=0).tolist(),
        "acc_mean": np.mean(arr_acc, axis=0).tolist(),
        "acc_std": np.std(arr_acc, axis=0).tolist(),
        "acc_p01": np.percentile(arr_acc, 1, axis=0).tolist(),
        "acc_p99": np.percentile(arr_acc, 99, axis=0).tolist(),
        "pos_p01": np.percentile(arr_pos, 1, axis=0).tolist(),
        "pos_p99": np.percentile(arr_pos, 99, axis=0).tolist(),
        "att_p01": np.percentile(arr_att, 1, axis=0).tolist(),
        "att_p99": np.percentile(arr_att, 99, axis=0).tolist(),
    }
    return stats


def main():
    parser = argparse.ArgumentParser(description="Restructure trajectory JSON to V2 Dataloader format")
    parser.add_argument("--input-dir", type=str, required=True,
                        help="convert_v6_data.py 输出目录 (含 <traj_id>/<traj_id>.json)")
    parser.add_argument("--output-dir", type=str, required=True,
                        help="输出目录 (会创建 meta_Xhz/ 和 index_map)")
    parser.add_argument("--hz", type=int, default=10, help="目标采样率 (默认 10)")
    parser.add_argument("--source-hz", type=float, default=0,
                        help="源数据采样率 (0=自动检测, 默认 0)")
    parser.add_argument("--history-window", type=int, default=4, help="历史窗口 K (默认 4)")
    parser.add_argument("--future-horizon", type=int, default=16, help="预测步长 H (默认 16)")
    parser.add_argument("--link-images", action="store_true",
                        help="为图像创建符号链接到 output-dir/images/")
    args = parser.parse_args()

    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    suffix = f"_{args.hz}hz"
    meta_dir = output_dir / f"meta{suffix}"
    os.makedirs(meta_dir, exist_ok=True)

    traj_dirs = sorted([d for d in input_dir.iterdir() if d.is_dir() and (d / f"{d.name}.json").exists()])
    print(f"Found {len(traj_dirs)} trajectory directories")

    success = 0
    for traj_dir in tqdm(traj_dirs, desc="Restructuring"):
        traj_id = traj_dir.name
        json_path = traj_dir / f"{traj_id}.json"

        with open(json_path, "r") as f:
            traj_json = json.load(f)

        frames = restructure_trajectory(traj_json, args.hz, args.source_hz)
        if not frames:
            continue

        out_path = meta_dir / f"{traj_id}.json"
        with open(out_path, "w") as f:
            json.dump(frames, f)

        if args.link_images:
            src_images = traj_dir / "offline_images" / "images"
            dst_images = output_dir / "images" / traj_id
            if src_images.exists() and not dst_images.exists():
                os.makedirs(dst_images.parent, exist_ok=True)
                os.symlink(str(src_images), str(dst_images))

        success += 1

    print(f"\nRestructured {success}/{len(traj_dirs)} trajectories → {meta_dir}")

    print("Building index map...")
    index_map = build_index_map(str(meta_dir), args.history_window, args.future_horizon)
    index_path = output_dir / f"index_map{suffix}.json"
    with open(index_path, "w") as f:
        json.dump(index_map, f)
    print(f"Index map: {len(index_map)} samples → {index_path}")

    print("Computing normalization stats...")
    stats = compute_delta_stats(str(meta_dir))
    if stats:
        stats_path = output_dir / f"stats{suffix}.json"
        with open(stats_path, "w") as f:
            json.dump(stats, f, indent=2)
        print(f"Stats → {stats_path}")
        print(f"  pos range: [{np.round(stats['pos_p01'], 4)}] ~ [{np.round(stats['pos_p99'], 4)}]")
        print(f"  att range: [{np.round(stats['att_p01'], 4)}] ~ [{np.round(stats['att_p99'], 4)}]")

    print("\nDone!")


if __name__ == "__main__":
    main()

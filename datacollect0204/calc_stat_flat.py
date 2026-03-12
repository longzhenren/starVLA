#!/usr/bin/env python3
"""
calc_stat_flat.py — 从扁平格式 meta 计算 Delta Action 归一化统计量。

兼容 restructure_dataset.py 产出的扁平 per-frame JSON 格式:
  frame["pos"], frame["att"], frame["linvel"], frame["linacc"]

对比 remote_scripts/calc_stat.py 读取嵌套格式:
  frame["trajectory"]["pos"], frame["trajectory"]["euler"]

输出格式与 stats_delta_10hz.json 完全一致,
可直接被 V2 Dataloader (hf_uav_dataset_v2.py) 加载。
"""

import os
import json
import math
import numpy as np
from glob import glob
from tqdm import tqdm
import argparse


def wrap_angle(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def get_field(frame, key, nested_key=None):
    """优先读取扁平字段，回退到嵌套 trajectory.key"""
    if key in frame:
        return frame[key]
    if nested_key and nested_key in frame:
        sub = frame[nested_key]
        if isinstance(sub, dict) and key in sub:
            return sub[key]
    return None


def main():
    parser = argparse.ArgumentParser(description="计算 Delta 统计量 (兼容扁平+嵌套格式)")
    parser.add_argument('--data-dir', type=str, required=True)
    parser.add_argument('--hz', type=int, default=10)
    args = parser.parse_args()

    meta_dir = os.path.join(args.data_dir, f"meta_{args.hz}hz")
    if not os.path.exists(meta_dir):
        print(f"找不到: {meta_dir}")
        return

    json_files = sorted(glob(os.path.join(meta_dir, "*.json")))
    print(f"找到 {len(json_files)} 条轨迹")

    all_delta_pos, all_delta_att, all_vel, all_acc = [], [], [], []

    for fpath in tqdm(json_files, desc="Computing deltas"):
        with open(fpath, 'r') as f:
            frames = json.load(f)
        if len(frames) < 2:
            continue

        for i in range(1, len(frames)):
            c, p = frames[i], frames[i - 1]

            c_pos = get_field(c, "pos", "trajectory")
            p_pos = get_field(p, "pos", "trajectory")
            if c_pos and p_pos:
                all_delta_pos.append([a - b for a, b in zip(c_pos, p_pos)])

            c_att = get_field(c, "att", "trajectory") or get_field(c, "euler", "trajectory")
            p_att = get_field(p, "att", "trajectory") or get_field(p, "euler", "trajectory")
            if c_att and p_att:
                all_delta_att.append([wrap_angle(a - b) for a, b in zip(c_att[:3], p_att[:3])])

            c_vel = get_field(c, "linvel", "trajectory")
            if c_vel:
                all_vel.append(c_vel)

            c_acc = get_field(c, "linacc", "trajectory")
            if c_acc:
                all_acc.append(c_acc)

    if not all_delta_pos:
        print("No valid data!")
        return

    arr_pos = np.array(all_delta_pos, dtype=np.float32)
    arr_att = np.array(all_delta_att, dtype=np.float32)
    arr_vel = np.array(all_vel, dtype=np.float32)
    arr_acc = np.array(all_acc, dtype=np.float32)

    print(f"样本总数: {len(arr_pos)}")

    def compute_stats(arr):
        return {
            "mean": np.mean(arr, axis=0).tolist(),
            "std": np.std(arr, axis=0).tolist(),
            "p01": np.percentile(arr, 1, axis=0).tolist(),
            "p99": np.percentile(arr, 99, axis=0).tolist(),
        }

    final_stats = {
        "vel_mean": compute_stats(arr_vel)["mean"],
        "vel_std": compute_stats(arr_vel)["std"],
        "vel_p01": compute_stats(arr_vel)["p01"],
        "vel_p99": compute_stats(arr_vel)["p99"],
        "acc_mean": compute_stats(arr_acc)["mean"],
        "acc_std": compute_stats(arr_acc)["std"],
        "acc_p01": compute_stats(arr_acc)["p01"],
        "acc_p99": compute_stats(arr_acc)["p99"],
        "pos_p01": compute_stats(arr_pos)["p01"],
        "pos_p99": compute_stats(arr_pos)["p99"],
        "att_p01": compute_stats(arr_att)["p01"],
        "att_p99": compute_stats(arr_att)["p99"],
    }

    out_path = os.path.join(args.data_dir, f"stats_delta_{args.hz}hz.json")
    with open(out_path, 'w') as f:
        json.dump(final_stats, f, indent=2)

    print(f"\nStats saved: {out_path}")
    print(f"  Pos delta P01: {np.round(final_stats['pos_p01'], 4)}")
    print(f"  Pos delta P99: {np.round(final_stats['pos_p99'], 4)}")
    print(f"  Att delta P01: {np.round(final_stats['att_p01'], 4)}")
    print(f"  Att delta P99: {np.round(final_stats['att_p99'], 4)}")


if __name__ == '__main__':
    main()

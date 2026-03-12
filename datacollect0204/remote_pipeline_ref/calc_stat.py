#!/usr/bin/env python3
"""
重新计算真正的 Delta Action 统计量
===================================================
问题：原先的 stats 记录的是全局绝对坐标，但 DataLoader 用的是 Delta(当前帧 - 上一帧)。
解决：此脚本遍历所有轨迹，严格计算相邻帧的 Delta，并重新计算 Mean, Std, P01, P99。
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

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=str, required=True, help="包含 index_map 和 meta_Xhz 的目录")
    parser.add_argument('--hz', type=int, default=10, help="频率后缀，如 10 或 20")
    args = parser.parse_args()

    meta_dir = os.path.join(args.data_dir, f"meta_{args.hz}hz")
    if not os.path.exists(meta_dir):
        print(f"❌ 找不到元数据目录: {meta_dir}")
        return

    json_files = glob(os.path.join(meta_dir, "*.json"))
    print(f"🔍 找到 {len(json_files)} 条轨迹数据，开始提取 Delta...")

    all_delta_pos = []
    all_delta_att = []
    all_vel = []
    all_acc = []

    for fpath in tqdm(json_files):
        with open(fpath, 'r') as f:
            frames = json.load(f)
            
        if len(frames) < 2:
            continue
            
        for i in range(1, len(frames)):
            curr = frames[i].get("trajectory", {})
            prev = frames[i-1].get("trajectory", {})
            
            # 1. 计算 Delta Pos
            c_pos = curr.get("pos", [0,0,0])
            p_pos = prev.get("pos", [0,0,0])
            d_pos = [c - p for c, p in zip(c_pos, p_pos)]
            all_delta_pos.append(d_pos)
            
            # 2. 计算 Delta Att (Euler)
            c_euler = curr.get("euler", [0,0,0])
            p_euler = prev.get("euler", [0,0,0])
            d_euler = [wrap_angle(c - p) for c, p in zip(c_euler, p_euler)]
            all_delta_att.append(d_euler)
            
            # 3. 提取原有的 Vel 和 Acc
            all_vel.append(curr.get("linvel", [0,0,0]))
            all_acc.append(curr.get("linacc", [0,0,0]))

    if not all_delta_pos:
        print("❌ 没有提取到有效数据！")
        return

    # 转换为 NumPy 数组进行统计计算
    arr_pos = np.array(all_delta_pos, dtype=np.float32)
    arr_att = np.array(all_delta_att, dtype=np.float32)
    arr_vel = np.array(all_vel, dtype=np.float32)
    arr_acc = np.array(all_acc, dtype=np.float32)
    
    print(f"\n📊 统计样本总数: {len(arr_pos)}")

    # 计算统计量
    def compute_stats(arr):
        return {
            "mean": np.mean(arr, axis=0).tolist(),
            "std": np.std(arr, axis=0).tolist(),
            "p01": np.percentile(arr, 1, axis=0).tolist(),
            "p99": np.percentile(arr, 99, axis=0).tolist()
        }

    stats_dict = {
        "total_frames": len(arr_pos),
        "pos": compute_stats(arr_pos),
        "att": compute_stats(arr_att), # 新增了姿态的 delta 统计量
        "vel": compute_stats(arr_vel),
        "acc": compute_stats(arr_acc)
    }

    # 为了兼容你 DataLoader 的字段名，加一些别名映射
    final_stats = {
        "vel_mean": stats_dict["vel"]["mean"], "vel_std": stats_dict["vel"]["std"],
        "vel_p01": stats_dict["vel"]["p01"], "vel_p99": stats_dict["vel"]["p99"],
        
        "acc_mean": stats_dict["acc"]["mean"], "acc_std": stats_dict["acc"]["std"],
        "acc_p01": stats_dict["acc"]["p01"], "acc_p99": stats_dict["acc"]["p99"],
        
        # 将 pos 的 delta 存入字典，DataLoader 提取时就是真实的 Delta P01/P99
        "pos_p01": stats_dict["pos"]["p01"], "pos_p99": stats_dict["pos"]["p99"],
        "att_p01": stats_dict["att"]["p01"], "att_p99": stats_dict["att"]["p99"],
    }

    out_path = os.path.join(args.data_dir, f"stats_delta_{args.hz}hz.json")
    with open(out_path, 'w') as f:
        json.dump(final_stats, f, indent=2)
        
    print(f"\n✅ 真实的 Delta 统计量已生成：{out_path}")
    print(f"👉 Pos P01: {np.round(stats_dict['pos']['p01'], 4)}")
    print(f"👉 Pos P99: {np.round(stats_dict['pos']['p99'], 4)}")

if __name__ == '__main__':
    main()

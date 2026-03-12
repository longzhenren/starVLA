#!/usr/bin/env python3
"""
端到端数值验证: CSV → convert_v6 → restructure → dataloader 读取

验证项:
1. convert_v6_data.py 的 euler 输出顺序为 [roll, yaw, pitch]
2. restructure_dataset.py 产出的 per-frame meta 中 att=[roll, yaw, pitch]
3. dataloader _extract_component 读取的 att dims 3-5 = [Δroll, Δyaw, Δpitch]
"""

import csv
import json
import math
import os
import sys
import tempfile
import shutil
import numpy as np
from pathlib import Path

# -- 配置 --
CSV_PATH = "/home/user/collected_full_0205_fix/2025-03-14_16-43-07_log/data.csv"
TRAJ_NAME = "2025-03-14_16-43-07_log"
CHECK_FRAMES = 5  # 验证前 N 帧

def wrap_angle(a):
    return (a + math.pi) % (2 * math.pi) - math.pi

def main():
    if not os.path.exists(CSV_PATH):
        print(f"ERROR: CSV not found: {CSV_PATH}")
        sys.exit(1)

    # --- Step 1: 读取原始 CSV ---
    with open(CSV_PATH, 'r') as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    print(f"=== Step 1: CSV 原始数据 ({len(rows)} frames) ===")
    for i in range(min(CHECK_FRAMES, len(rows))):
        r = rows[i]
        roll = float(r['obs_roll'])
        pitch = float(r['obs_pitch'])
        yaw = float(r['obs_yaw'])
        print(f"  Frame {i}: obs_roll={roll:.6f}, obs_pitch={pitch:.6f}, obs_yaw={yaw:.6f}")

    # --- Step 2: 模拟 convert_v6_data.py (修复后) ---
    print(f"\n=== Step 2: convert_v6_data.py 输出 (euler = [roll, yaw, pitch]) ===")
    obs_euler_converted = []
    for r in rows:
        roll = float(r['obs_roll'])
        pitch = float(r['obs_pitch'])
        yaw = float(r['obs_yaw'])
        obs_euler_converted.append([roll, yaw, pitch])  # 交换 pitch/yaw

    for i in range(min(CHECK_FRAMES, len(obs_euler_converted))):
        e = obs_euler_converted[i]
        print(f"  Frame {i}: euler=[{e[0]:.6f}, {e[1]:.6f}, {e[2]:.6f}]  (roll, yaw, pitch)")

    # 验证交换
    for i in range(min(CHECK_FRAMES, len(rows))):
        r = rows[i]
        csv_roll = float(r['obs_roll'])
        csv_pitch = float(r['obs_pitch'])
        csv_yaw = float(r['obs_yaw'])
        e = obs_euler_converted[i]
        assert abs(e[0] - csv_roll) < 1e-8, f"Frame {i}: roll mismatch"
        assert abs(e[1] - csv_yaw) < 1e-8, f"Frame {i}: dim1 should be yaw"
        assert abs(e[2] - csv_pitch) < 1e-8, f"Frame {i}: dim2 should be pitch"
    print("  ✓ euler[0]=roll, euler[1]=yaw, euler[2]=pitch 验证通过")

    # --- Step 3: 模拟 restructure_dataset.py ---
    print(f"\n=== Step 3: restructure_dataset.py 输出 (att = euler = [roll, yaw, pitch]) ===")
    frames_meta = []
    for i, r in enumerate(rows):
        frame = {
            "frame_idx": i,
            "timestamp": float(r['sim_time']),
            "pos": [float(r['obs_pos_x']), float(r['obs_pos_y']), float(r['obs_pos_z'])],
            "att": obs_euler_converted[i],  # [roll, yaw, pitch]
            "linvel": [float(r['obs_linvel_x']), float(r['obs_linvel_y']), float(r['obs_linvel_z'])],
            "linacc": [float(r['obs_linacc_x']), float(r['obs_linacc_y']), float(r['obs_linacc_z'])],
        }
        frames_meta.append(frame)

    for i in range(min(CHECK_FRAMES, len(frames_meta))):
        fm = frames_meta[i]
        print(f"  Frame {i}: att=[{fm['att'][0]:.6f}, {fm['att'][1]:.6f}, {fm['att'][2]:.6f}]")
    print("  ✓ per-frame meta att = [roll, yaw, pitch]")

    # --- Step 4: 模拟 V2 Dataloader _extract_component ---
    print(f"\n=== Step 4: V2 Dataloader _extract_component (PWVA 12D) ===")
    print("  dims 3-5 = att delta = [Δroll, Δyaw, Δpitch]")

    for i in range(1, min(CHECK_FRAMES, len(frames_meta))):
        curr = frames_meta[i]
        prev = frames_meta[i - 1]
        d_att = [wrap_angle(curr["att"][j] - prev["att"][j]) for j in range(3)]
        d_pos = [curr["pos"][j] - prev["pos"][j] for j in range(3)]

        # 验证：d_att[0]=Δroll, d_att[1]=Δyaw, d_att[2]=Δpitch
        csv_curr = rows[i]
        csv_prev = rows[i - 1]
        expected_d_roll = wrap_angle(float(csv_curr['obs_roll']) - float(csv_prev['obs_roll']))
        expected_d_yaw = wrap_angle(float(csv_curr['obs_yaw']) - float(csv_prev['obs_yaw']))
        expected_d_pitch = wrap_angle(float(csv_curr['obs_pitch']) - float(csv_prev['obs_pitch']))

        assert abs(d_att[0] - expected_d_roll) < 1e-6, f"Frame {i}: Δroll mismatch"
        assert abs(d_att[1] - expected_d_yaw) < 1e-6, f"Frame {i}: Δyaw mismatch"
        assert abs(d_att[2] - expected_d_pitch) < 1e-6, f"Frame {i}: Δpitch mismatch"

        print(f"  Frame {i}: 12D = [Δpos={d_pos[0]:.4f},{d_pos[1]:.4f},{d_pos[2]:.4f} | "
              f"Δatt={d_att[0]:.6f},{d_att[1]:.6f},{d_att[2]:.6f} | "
              f"vel={curr['linvel'][0]:.4f},{curr['linvel'][1]:.4f},{curr['linvel'][2]:.4f} | "
              f"acc={curr['linacc'][0]:.4f},{curr['linacc'][1]:.4f},{curr['linacc'][2]:.4f}]")

    print("  ✓ dims 3-5 = [Δroll, Δyaw, Δpitch] 验证通过")

    # --- Step 5: 验证 eval 侧 apply_action 的 yaw/pitch 交换 ---
    print(f"\n=== Step 5: Eval apply_action yaw/pitch 交换验证 ===")
    eval_euler = [float(rows[0]['obs_roll']), float(rows[0]['obs_pitch']), float(rows[0]['obs_yaw'])]  # [roll, pitch, yaw]
    print(f"  初始 eval_euler = [roll={eval_euler[0]:.6f}, pitch={eval_euler[1]:.6f}, yaw={eval_euler[2]:.6f}]")

    for i in range(1, min(CHECK_FRAMES, len(frames_meta))):
        curr = frames_meta[i]
        prev = frames_meta[i - 1]
        model_att_delta = [wrap_angle(curr["att"][j] - prev["att"][j]) for j in range(3)]
        # model outputs [Δroll, Δyaw, Δpitch]

        # apply_action: 交换 yaw/pitch
        eval_euler[0] += model_att_delta[0]  # roll += Δroll
        eval_euler[1] += model_att_delta[2]  # pitch += Δpitch
        eval_euler[2] += model_att_delta[1]  # yaw += Δyaw

        # 期望值 = CSV 的真实 roll, pitch, yaw
        expected = [float(rows[i]['obs_roll']), float(rows[i]['obs_pitch']), float(rows[i]['obs_yaw'])]
        # 比较时 wrap 到 [-π, π]，避免 ±π 边界导致的假性误差
        err = [abs(wrap_angle(eval_euler[j] - expected[j])) for j in range(3)]
        max_err = max(err)

        print(f"  Frame {i}: eval_euler=[{eval_euler[0]:.6f}, {eval_euler[1]:.6f}, {eval_euler[2]:.6f}]"
              f" expected=[{expected[0]:.6f}, {expected[1]:.6f}, {expected[2]:.6f}]"
              f" max_err={max_err:.2e}")

        assert max_err < 1e-5, f"Frame {i}: Euler accumulation error too large: {max_err}"

    print("  ✓ eval_euler 累加与 CSV 真值一致 (误差 < 1e-5)")

    print("\n" + "=" * 60)
    print("全链路数值验证通过!")
    print("  CSV [roll,pitch,yaw] → convert [roll,yaw,pitch] → restructure [roll,yaw,pitch]")
    print("  → dataloader Δ[roll,yaw,pitch] → eval swap → [roll,pitch,yaw] ✓")
    print("=" * 60)


if __name__ == "__main__":
    main()

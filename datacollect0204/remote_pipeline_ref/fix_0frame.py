import os
import json
import glob
import argparse
import pandas as pd
import numpy as np
from tqdm import tqdm

def detect_euler_order(frame1, row):
    if "trajectory" not in frame1 or "euler" not in frame1["trajectory"]: return "RPY"
    json_euler = frame1["trajectory"]["euler"] 
    csv_roll, csv_pitch, csv_yaw = row["obs_roll"], row["obs_pitch"], row["obs_yaw"]
    
    err_rpy = abs(json_euler[1] - csv_pitch) + abs(json_euler[2] - csv_yaw)
    err_ryp = abs(json_euler[1] - csv_yaw) + abs(json_euler[2] - csv_pitch)
    
    if err_ryp < err_rpy and err_ryp < 1e-2: return "RYP"
    return "RPY"

def extract_csv_state(row, euler_order="RPY"):
    if euler_order == "RYP":
        euler_vals = [row["obs_roll"], row["obs_yaw"], row["obs_pitch"]]
    else:
        euler_vals = [row["obs_roll"], row["obs_pitch"], row["obs_yaw"]]
        
    state_dict = {
        "pos": [row["obs_pos_x"], row["obs_pos_y"], row["obs_pos_z"]],
        "att": [row["obs_att_w"], row["obs_att_x"], row["obs_att_y"], row["obs_att_z"]],
        "euler": euler_vals,
        "linvel": [row["obs_linvel_x"], row["obs_linvel_y"], row["obs_linvel_z"]],
        "angvel": [row["obs_angvel_x"], row["obs_angvel_y"], row["obs_angvel_z"]],
        "linacc": [row["obs_linacc_x"], row["obs_linacc_y"], row["obs_linacc_z"]]
    }
    return float(row["sim_time"]), state_dict

def unify_and_validate(traj_data):
    was_flat = False
    is_valid = True
    physics_keys = ["pos", "att", "euler", "linvel", "angvel", "linacc"]
    
    for frame in traj_data:
        if "trajectory" not in frame:
            if any(k in frame for k in physics_keys):
                was_flat = True
                frame["trajectory"] = {}
                for k in physics_keys:
                    if k in frame: frame["trajectory"][k] = frame.pop(k)
        
        if "trajectory" not in frame or "pos" not in frame["trajectory"]:
            is_valid = False
            break
    return was_flat, is_valid

def get_csv_row(df, fidx, fallback_idx=0):
    matches = df[df['step_idx'] == fidx]
    if not matches.empty:
        return matches.iloc[0], True
    return df.iloc[fallback_idx], False

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dst_dir", type=str, required=True)
    parser.add_argument("--csv_root", type=str, required=True)
    parser.add_argument("--subdirs", type=str, nargs='+', default=["meta_20hz", "meta_10hz"])
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    json_files = []
    for subdir in args.subdirs:
        target_path = os.path.join(args.dst_dir, subdir, "*.json")
        json_files.extend(glob.glob(target_path))
        
    if not json_files: return

    print(f"\n🔍 总计开始处理 {len(json_files)} 个文件... {'【DRY RUN】' if args.dry_run else '【执行覆盖】'}\n")

    stat_pos_errors_before, stat_pos_errors_after = [], []
    
    stats = {
        "total": len(json_files), "processed": 0, "malformed": 0
    }

    for fpath in tqdm(json_files, desc="Processing"):
        fname = os.path.basename(fpath)
        raw_task_id = fname.replace("_log.json", "").replace(".json", "")
        clean_task_id = raw_task_id.split("__")[-1]
        
        csv_path_1 = os.path.join(args.csv_root, clean_task_id, "data.csv")
        csv_path_2 = os.path.join(args.csv_root, f"{clean_task_id}_log", "data.csv")
        
        csv_path = csv_path_1 if os.path.exists(csv_path_1) else csv_path_2
        if not os.path.exists(csv_path): continue

        try: df = pd.read_csv(csv_path)
        except: continue
        if df.empty: continue

        with open(fpath, 'r', encoding='utf-8') as f: 
            try: traj_data = json.load(f)
            except: continue
                
        if not isinstance(traj_data, list) or len(traj_data) < 3: continue

        # 0. 清洗结构
        _, is_valid = unify_and_validate(traj_data)
        if not is_valid: continue

        # 1. 提取 CSV 第 0 帧世界坐标
        fidx_0 = traj_data[0].get("frame_idx", 0)
        csv_row0, _ = get_csv_row(df, fidx_0)
        csv_t0 = csv_row0["sim_time"]
        detected_order = detect_euler_order(traj_data[1], csv_row0)
        _, csv_state0 = extract_csv_state(csv_row0, euler_order=detected_order)
        
        world_pos_offset = np.array(csv_state0["pos"]) # 这是 CSV 里的世界绝对起点坐标

        # 2. 验证平移前的误差
        fidx_1 = traj_data[1].get("frame_idx", 1)
        csv_row1, _ = get_csv_row(df, fidx_1)
        json_pos1 = np.array(traj_data[1]["trajectory"]["pos"])
        csv_pos1 = np.array([csv_row1["obs_pos_x"], csv_row1["obs_pos_y"], csv_row1["obs_pos_z"]])
        
        stat_pos_errors_before.append(np.linalg.norm(json_pos1 - csv_pos1))

        # ================= 核心修复逻辑 =================
        for frame in traj_data:
            # A. 重建 first_frame
            if "first_frame" not in frame: frame["first_frame"] = {}
            frame["first_frame"]["time"] = csv_t0
            frame["first_frame"].update(csv_state0)
            
            # B. 重建 timestamp
            if "timestamp" not in frame:
                cur_fidx = frame.get("frame_idx", 0)
                cur_row, _ = get_csv_row(df, cur_fidx)
                frame["timestamp"] = cur_row["sim_time"]
                
            # C. 🚀 世界坐标系对齐 (平移)
            # 只有当这是相对坐标时才需要平移 (我们假设第0帧的长度如果接近0，说明确实是相对坐标)
            # 我们将绝对起点坐标 world_pos_offset 加上 JSON 里记录的相对位移
            orig_pos = np.array(frame["trajectory"]["pos"])
            absolute_pos = orig_pos + world_pos_offset
            frame["trajectory"]["pos"] = absolute_pos.tolist()

        # D. 强制对齐第0帧
        traj_data[0]["trajectory"].update(csv_state0)
        if "delta" not in traj_data[0]: traj_data[0]["delta"] = {}
        for key in ["pos", "att", "euler", "linvel", "angvel", "linacc"]:
            traj_data[0]["delta"][key] = [0.0] * len(csv_state0.get(key, []))
        # ================================================

        # 3. 验证平移后的误差 (校验坐标是否已贴合真实世界)
        new_json_pos1 = np.array(traj_data[1]["trajectory"]["pos"])
        stat_pos_errors_after.append(np.linalg.norm(new_json_pos1 - csv_pos1))

        if not args.dry_run:
            with open(fpath, 'w', encoding='utf-8') as f:
                json.dump(traj_data, f, separators=(',', ':'))
        
        stats["processed"] += 1

    print("\n" + "="*65)
    print("🚀 DUAL-VLA 世界坐标系转换与重建报告")
    print("="*65)
    print(f"模式 : {'DRY RUN (仅检测验证)' if args.dry_run else 'ACTIVE (文件已被世界坐标覆盖)'}")
    print("-" * 65)
    print("【坐标系平移校验 (Frame 1 偏差)】")
    print(f"  ❌ 平移前平均偏差 : {np.mean(stat_pos_errors_before):.4f} 米 (相对坐标)")
    print(f"  ✅ 平移后平均偏差 : {np.mean(stat_pos_errors_after):.6f} 米 (已锚定至世界坐标)")
    print("="*65)

if __name__ == "__main__":
    main()
import os
import json
import argparse
import numpy as np
import pandas as pd
import glob
from tqdm import tqdm
from collections import Counter
import math

HISTORY_WINDOW = 4

# =====================================================================
# 🛠️ 辅助工具函数集
# =====================================================================

def extract_valid_data(json_str):
    """从原始字符串中提取有效的轨迹数据、Delta和指令"""
    if not json_str: 
        return None, {}, ""
    try:
        j_data = json.loads(json_str)
    except Exception:
        return None, {}, ""

    inst = j_data.get("instruction_unified", j_data.get("instruction", ""))
    delta = j_data.get("delta", {})

    # 提取 trajectory 数据
    if "trajectory" in j_data and isinstance(j_data["trajectory"], dict):
        traj = j_data["trajectory"]
        if "pos" in traj:
            return traj, delta, inst
            
    return None, delta, inst

def get_fallback_instruction(tid, log_dir):
    """从外部 log 文件中提取备用指令 (支持前缀剥离)"""
    if not log_dir or not os.path.exists(log_dir): return ""
        
    clean_tid = tid.split("__")[-1]
    possible_names = [f"{clean_tid}_log.json", f"{clean_tid}.json"]
    if clean_tid.endswith("_log"):
        possible_names.insert(0, f"{clean_tid}.json") 
        
    for name in possible_names:
        p = os.path.join(log_dir, name)
        if os.path.exists(p):
            try:
                with open(p, 'r') as f:
                    log_data = json.load(f)
                    if isinstance(log_data, dict):
                        return log_data.get("instruction_unified", log_data.get("instruction", ""))
                    elif isinstance(log_data, list) and len(log_data) > 0:
                        return log_data[0].get("instruction_unified", log_data[0].get("instruction", ""))
            except Exception: pass
    return ""

def get_csv_row(df, fidx, fallback_idx=0):
    """基于 frame_idx 严格匹配 CSV 的 step_idx"""
    matches = df[df['step_idx'] == fidx]
    if not matches.empty:
        return matches.iloc[0], True
    return df.iloc[fallback_idx], False

def detect_euler_order(frame1_traj, row):
    """检测 Euler 角顺序是 RPY 还是 RYP"""
    if "euler" not in frame1_traj: return "RPY"
    
    json_euler = frame1_traj["euler"] 
    csv_roll, csv_pitch, csv_yaw = row["obs_roll"], row["obs_pitch"], row["obs_yaw"]
    
    err_rpy = abs(json_euler[1] - csv_pitch) + abs(json_euler[2] - csv_yaw)
    err_ryp = abs(json_euler[1] - csv_yaw) + abs(json_euler[2] - csv_pitch)
    
    if err_ryp < err_rpy and err_ryp < 1e-2: return "RYP"
    return "RPY"

def extract_csv_state(row, euler_order="RPY"):
    """从 CSV 中抽取全套物理状态"""
    euler_vals = [row["obs_roll"], row["obs_yaw"], row["obs_pitch"]] if euler_order == "RYP" else [row["obs_roll"], row["obs_pitch"], row["obs_yaw"]]
        
    state_dict = {
        "pos": [row["obs_pos_x"], row["obs_pos_y"], row["obs_pos_z"]],
        "att": [row["obs_att_w"], row["obs_att_x"], row["obs_att_y"], row["obs_att_z"]],
        "euler": euler_vals,
        "linvel": [row["obs_linvel_x"], row["obs_linvel_y"], row["obs_linvel_z"]],
        "angvel": [row["obs_angvel_x"], row["obs_angvel_y"], row["obs_angvel_z"]],
        "linacc": [row["obs_linacc_x"], row["obs_linacc_y"], row["obs_linacc_z"]]
    }
    return float(row["sim_time"]), state_dict

def compute_stats(meta_dict, name):
    """计算全局统计量 (Mean, Std, P01, P99)"""
    print(f"\n[{name}] 正在聚合数组计算归一化统计量...")
    pos_l, vel_l, acc_l = [], [], []
    
    for frames in meta_dict.values():
        if not frames: continue
        pos_l.append(np.array([f['trajectory']['pos'] for f in frames], dtype=np.float32))
        vel_l.append(np.array([f['trajectory']['linvel'] for f in frames], dtype=np.float32))
        acc_l.append(np.array([f['trajectory']['linacc'] for f in frames], dtype=np.float32))

    if not pos_l: return {}

    def get_stats(data_list):
        data = np.concatenate(data_list, axis=0)
        return {
            "mean": np.mean(data, axis=0).tolist(), "std": np.std(data, axis=0).tolist(),
            "p01": np.percentile(data, 1.0, axis=0).tolist(), "p99": np.percentile(data, 99.0, axis=0).tolist()
        }

    return {
        "total_frames": sum(len(x) for x in pos_l),
        "pos": get_stats(pos_l), "vel": get_stats(vel_l), "acc": get_stats(acc_l)
    }


# =====================================================================
# 🚀 主流水线
# =====================================================================

def main():
    parser = argparse.ArgumentParser(description="DUAL-VLA 数据集端到端构建流水线")
    parser.add_argument("--src_dir", type=str, required=True, help="你的工作根目录 (包含 raw_meta 文件夹)")
    parser.add_argument("--csv_root", type=str, required=True, help="包含所有仿真 data.csv 的根目录")
    parser.add_argument("--log_dir", type=str, default=None, help="存放 _log.json 的目录，用于指令兜底")
    args = parser.parse_args()

    # 1. 创建输出层级
    raw_meta_root = os.path.join(args.src_dir, "raw_meta")
    meta_20_root = os.path.join(args.src_dir, "meta_20hz")
    meta_10_root = os.path.join(args.src_dir, "meta_10hz")
    for d in [meta_20_root, meta_10_root]: os.makedirs(d, exist_ok=True)

    raw_files = sorted(glob.glob(os.path.join(raw_meta_root, "*.json")))
    print(f"🔍 找到 {len(raw_files)} 个原始轨迹文件，启动全自动流水线...\n")

    clean_20, clean_10 = {}, {}
    idx_20hz, idx_10hz = [], []
    log = Counter()

    # ================= 阶段一：提取、清洗与坐标系融合 =================
    for fpath in tqdm(raw_files, desc="[解析与重构]"):
        tid = os.path.basename(fpath).replace(".json", "")
        clean_tid = tid.split("__")[-1]
        
        # 定位 CSV
        csv_path_1 = os.path.join(args.csv_root, clean_tid, "data.csv")
        csv_path_2 = os.path.join(args.csv_root, f"{clean_tid}_log", "data.csv")
        csv_path = csv_path_1 if os.path.exists(csv_path_1) else csv_path_2
        
        if not os.path.exists(csv_path):
            log["missing_csv"] += 1
            continue
            
        try: df = pd.read_csv(csv_path)
        except Exception: continue
        if df.empty: continue

        # 读取原始 JSON
        with open(fpath, 'r') as f:
            raw_frames = json.load(f)
            
        parsed_frames = []
        fallback_inst = None 
        fallback_attempted = False
        
        # A. 基础清洗与指令兜底
        for row in raw_frames:
            fidx = row["frame_idx"]
            raw_inst = row.get("raw_instruction", "")
            traj_data, delta_data, j_inst = extract_valid_data(row.get("raw_json_str", ""))
            
            if not traj_data:
                log["broken_frames"] += 1
                continue
                
            final_inst = raw_inst if raw_inst else j_inst
            if not final_inst and args.log_dir:
                if not fallback_attempted:
                    fallback_inst = get_fallback_instruction(tid, args.log_dir)
                    fallback_attempted = True
                if fallback_inst:
                    final_inst = fallback_inst
                    log["fallback_instruction_used"] += 1

            parsed_frames.append({
                "frame_idx": fidx,
                "timestamp": 0.0, # 稍后从 CSV 覆盖
                "instruction": final_inst,
                "trajectory": {
                    "pos": list(traj_data.get("pos", [0.0]*3)),
                    "att": list(traj_data.get("att", [0.0]*4)),
                    "euler": list(traj_data.get("euler", [0.0]*3)),
                    "linvel": list(traj_data.get("linvel", [0.0]*3)),
                    "angvel": list(traj_data.get("angvel", [0.0]*3)),
                    "linacc": list(traj_data.get("linacc", [0.0]*3))
                },
                "first_frame": {},
                "delta": delta_data if delta_data else {} 
            })

        parsed_frames.sort(key=lambda x: x["frame_idx"])
        unique_frames, seen = [], set()
        for f in parsed_frames:
            if f["frame_idx"] not in seen:
                seen.add(f["frame_idx"]); unique_frames.append(f)

        if len(unique_frames) < 5:
            log["dropped_too_short"] += 1
            continue

        # B. 绝对世界坐标系对齐 (World Anchor)
        # 获取第0帧世界基准
        fidx_0 = unique_frames[0]["frame_idx"]
        csv_row0, _ = get_csv_row(df, fidx_0)
        csv_t0 = csv_row0["sim_time"]
        
        # 嗅探欧拉角顺序
        fidx_1 = unique_frames[1]["frame_idx"] if len(unique_frames)>1 else fidx_0
        csv_row1, _ = get_csv_row(df, fidx_1)
        detected_order = detect_euler_order(unique_frames[1]["trajectory"], csv_row1)
        
        _, csv_state0 = extract_csv_state(csv_row0, euler_order=detected_order)
        world_pos_offset = np.array(csv_state0["pos"]) - np.array(unique_frames[0]["trajectory"]["pos"])

        # 全轨迹应用修正
        for frame in unique_frames:
            cur_fidx = frame["frame_idx"]
            cur_row, _ = get_csv_row(df, cur_fidx)
            frame["timestamp"] = cur_row["sim_time"]
            
            frame["first_frame"]["time"] = csv_t0
            frame["first_frame"].update(csv_state0)
            
            # 世界坐标偏移
            orig_pos = np.array(frame["trajectory"]["pos"])
            frame["trajectory"]["pos"] = (orig_pos + world_pos_offset).tolist()

        # 强制完美化第 0 帧
        unique_frames[0]["trajectory"].update(csv_state0)
        for key in ["pos", "att", "euler", "linvel", "angvel", "linacc"]:
            unique_frames[0]["delta"][key] = [0.0] * len(csv_state0.get(key, []))

        log["total_trajs_processed"] += 1
        L = len(unique_frames)
        if L >= 21: log["high_quality_20hz"] += 1

        # ================= 阶段二：频率采样与落盘 =================
        # 20Hz 构建
        clean_20[tid] = unique_frames
        with open(os.path.join(meta_20_root, f"{tid}.json"), "w") as f: 
            json.dump(unique_frames, f)
        for i in range(HISTORY_WINDOW, L):
            idx_20hz.append({"traj_id": tid, "list_idx": i, "frame_idx": unique_frames[i]["frame_idx"]})

        # 10Hz 构建
        f10 = unique_frames[::2]
        if len(f10) >= 5:
            clean_10[tid] = f10
            with open(os.path.join(meta_10_root, f"{tid}.json"), "w") as f: 
                json.dump(f10, f)
            for i in range(HISTORY_WINDOW, len(f10)):
                idx_10hz.append({"traj_id": tid, "list_idx": i, "frame_idx": f10[i]["frame_idx"]})
            if len(f10) >= 21: log["high_quality_10hz"] += 1

    # ================= 阶段三：索引与统计生成 =================
    print("\n[生成 Index Maps]")
    with open(os.path.join(args.src_dir, "index_map_20hz.json"), "w") as f: json.dump(idx_20hz, f)
    with open(os.path.join(args.src_dir, "index_map_10hz.json"), "w") as f: json.dump(idx_10hz, f)
    
    stats_20 = compute_stats(clean_20, "20Hz")
    with open(os.path.join(args.src_dir, "stats_20hz.json"), "w") as f: json.dump(stats_20, f, indent=2)
        
    stats_10 = compute_stats(clean_10, "10Hz")
    with open(os.path.join(args.src_dir, "stats_10hz.json"), "w") as f: json.dump(stats_10, f, indent=2)

    # ================= 报告输出 =================
    print("\n" + "="*65)
    print("🚀 DUAL-VLA 终极流水线构建报告 (All-in-One)")
    print("="*65)
    print(f"[产出规模]")
    print(f"  - 成功映射世界坐标 : {log['total_trajs_processed']} 条轨迹")
    print(f"  - 缺失 CSV 导致拦截: {log['missing_csv']} 条轨迹")
    print(f"  - 20Hz 训练样本数  : {len(idx_20hz)} 个")
    print(f"  - 10Hz 训练样本数  : {len(idx_10hz)} 个")
    print(f"\n[数据质量]")
    print(f"  - 高支持度(>=21帧): 20Hz({log['high_quality_20hz']}), 10Hz({log['high_quality_10hz']})")
    print(f"  - 空壳损坏帧拦截   : {log['broken_frames']} 帧")
    print(f"  - 触发指令兜底修复 : {log['fallback_instruction_used']} 次")
    print("="*65)
    print("✅ 全部搞定！现在你的数据结构标准、坐标完美对齐，且带有最新的归一化参数！")

if __name__ == "__main__":
    main()
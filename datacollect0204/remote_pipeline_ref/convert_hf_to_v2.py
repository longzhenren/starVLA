import os
import json
import glob
import argparse
import numpy as np
import pandas as pd
import io
from PIL import Image
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

# ================= 配置区域 =================
HISTORY_WINDOW = 4  # K
HORIZON = 16        # H
IMAGE_SIZE = (224, 224) 
# ===========================================

def parse_json_safe(json_str):
    try:
        return json.loads(json_str)
    except:
        return None

def decode_image(img_data):
    """解码 HuggingFace 格式的图像"""
    try:
        if img_data is None: return None
        if isinstance(img_data, dict) and 'bytes' in img_data:
            return Image.open(io.BytesIO(img_data['bytes']))
        elif isinstance(img_data, bytes):
            return Image.open(io.BytesIO(img_data))
        return None
    except Exception:
        return None

def process_single_parquet(file_path, dst_dir):
    """
    Worker 函数：处理单个 Parquet 文件
    Returns:
        local_index_map: List[Dict]
        partial_stats: Dict (包含局部 sum, sq_sum, count)
    """
    try:
        df = pd.read_parquet(file_path)
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return [], None

    local_index_map = []
    
    # 局部统计量累加器
    # 假设 linvel/linacc 是 3维向量
    local_stats = {
        "count": 0,
        "vel_sum": np.zeros(3, dtype=np.float64),
        "vel_sq_sum": np.zeros(3, dtype=np.float64),
        "acc_sum": np.zeros(3, dtype=np.float64),
        "acc_sq_sum": np.zeros(3, dtype=np.float64),
    }
    
    if "task_id" not in df.columns:
        return [], None
        
    grouped = df.groupby("task_id")
    
    for traj_id, group in grouped:
        group = group.sort_values("frame_idx")
        
        # 目录准备
        rgb_dir = os.path.join(dst_dir, "images", traj_id)
        depth_dir = os.path.join(dst_dir, "depth_images", traj_id)
        meta_dir = os.path.join(dst_dir, "meta")
        os.makedirs(rgb_dir, exist_ok=True)
        os.makedirs(depth_dir, exist_ok=True)
        os.makedirs(meta_dir, exist_ok=True)
        
        traj_meta_list = []
        
        # 临时列表收集数值用于统计
        traj_vels = []
        traj_accs = []
        
        for _, row in group.iterrows():
            frame_idx = row['frame_idx']
            
            # --- Image Processing (RGB & Depth) ---
            # ... (图像保存逻辑保持不变) ...
            rgb_img = decode_image(row.get('rgb_image'))
            if rgb_img:
                try:
                    if IMAGE_SIZE: rgb_img = rgb_img.resize(IMAGE_SIZE, Image.BILINEAR)
                    rgb_img.save(os.path.join(rgb_dir, f"{frame_idx:06d}.jpg"), quality=95)
                except: pass

            depth_img = decode_image(row.get('depth_image'))
            if depth_img:
                try:
                    if IMAGE_SIZE: depth_img = depth_img.resize(IMAGE_SIZE, Image.BILINEAR)
                    depth_img.save(os.path.join(depth_dir, f"{frame_idx:06d}.png"))
                except: pass

            # --- Meta & Stats Extraction ---
            json_data = parse_json_safe(row['json'])
            if not json_data or "trajectory" not in json_data:
                continue
                
            traj_inner = json_data["trajectory"]
            
            # 提取数值 (确保是 float List)
            linvel = traj_inner["linvel"] if isinstance(traj_inner["linvel"], list) else traj_inner["linvel"].tolist()
            linacc = traj_inner["linacc"] if isinstance(traj_inner["linacc"], list) else traj_inner["linacc"].tolist()
            
            # 收集用于局部统计
            traj_vels.append(linvel)
            traj_accs.append(linacc)
            
            meta_item = {
                "frame_idx": int(frame_idx),
                "pos": traj_inner["pos"].tolist() if hasattr(traj_inner["pos"], "tolist") else traj_inner["pos"],
                "att": traj_inner["att"].tolist() if hasattr(traj_inner["att"], "tolist") else traj_inner["att"],
                "linvel": linvel,
                "linacc": linacc,
                "instruction": json_data.get("instruction_unified", json_data.get("instruction", ""))
            }
            traj_meta_list.append(meta_item)
            
        # --- Save Meta ---
        if traj_meta_list:
            with open(os.path.join(meta_dir, f"{traj_id}.json"), "w") as f:
                json.dump(traj_meta_list, f)
            
            # --- Update Local Stats ---
            # 利用 Numpy 批量计算该轨迹的 sum 和 sq_sum
            if traj_vels:
                v_arr = np.array(traj_vels, dtype=np.float64) # [T, 3]
                a_arr = np.array(traj_accs, dtype=np.float64) # [T, 3]
                
                local_stats["count"] += len(v_arr)
                local_stats["vel_sum"] += np.sum(v_arr, axis=0)
                local_stats["vel_sq_sum"] += np.sum(v_arr ** 2, axis=0)
                local_stats["acc_sum"] += np.sum(a_arr, axis=0)
                local_stats["acc_sq_sum"] += np.sum(a_arr ** 2, axis=0)

            # --- Index Map Logic ---
            N = len(traj_meta_list)
            if N >= HISTORY_WINDOW + 1:
                for i in range(HISTORY_WINDOW, N):
                    local_index_map.append({
                        "traj_id": traj_id,
                        "list_idx": i,
                        "frame_idx": traj_meta_list[i]["frame_idx"]
                    })
    
    return local_index_map, local_stats

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src_dir", type=str, required=True)
    parser.add_argument("--dst_dir", type=str, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    # 1. Scan Files
    parquet_files = glob.glob(os.path.join(args.src_dir, "**/*.parquet"), recursive=True)
    if not parquet_files:
        parquet_files = glob.glob(os.path.join(args.src_dir, "*.parquet"))
    
    print(f"Processing {len(parquet_files)} files with {args.workers} workers...")

    global_index_map = []
    
    # 全局统计量累加器
    global_stats_acc = {
        "count": 0,
        "vel_sum": np.zeros(3, dtype=np.float64),
        "vel_sq_sum": np.zeros(3, dtype=np.float64),
        "acc_sum": np.zeros(3, dtype=np.float64),
        "acc_sq_sum": np.zeros(3, dtype=np.float64),
    }

    # 2. Parallel Processing
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(process_single_parquet, p, args.dst_dir) for p in parquet_files]
        
        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing"):
            try:
                indices, partial_stats = future.result()
                global_index_map.extend(indices)
                
                # 聚合统计量 (Reduce Step)
                if partial_stats and partial_stats["count"] > 0:
                    global_stats_acc["count"] += partial_stats["count"]
                    global_stats_acc["vel_sum"] += partial_stats["vel_sum"]
                    global_stats_acc["vel_sq_sum"] += partial_stats["vel_sq_sum"]
                    global_stats_acc["acc_sum"] += partial_stats["acc_sum"]
                    global_stats_acc["acc_sq_sum"] += partial_stats["acc_sq_sum"]
                    
            except Exception as e:
                print(f"Worker failed: {e}")

    # 3. Calculate Final Mean & Std
    print("Computing final statistics...")
    N = global_stats_acc["count"]
    if N > 0:
        # Mean = Sum / N
        vel_mean = global_stats_acc["vel_sum"] / N
        acc_mean = global_stats_acc["acc_sum"] / N
        
        # Std = sqrt( E[x^2] - (E[x])^2 )
        # 注意：这里使用总体方差公式。如果需要样本方差(N-1)，差异微乎其微。
        vel_var = (global_stats_acc["vel_sq_sum"] / N) - (vel_mean ** 2)
        acc_var = (global_stats_acc["acc_sq_sum"] / N) - (acc_mean ** 2)
        
        # 防止数值误差导致的负数
        vel_std = np.sqrt(np.maximum(vel_var, 0))
        acc_std = np.sqrt(np.maximum(acc_var, 0))
        
        final_stats = {
            "vel_mean": vel_mean.tolist(),
            "vel_std": vel_std.tolist(),
            "acc_mean": acc_mean.tolist(),
            "acc_std": acc_std.tolist(),
            "total_frames": int(N)
        }
        
        # Save Stats
        stats_path = os.path.join(args.dst_dir, "stats.json")
        with open(stats_path, "w") as f:
            json.dump(final_stats, f, indent=2)
        print(f"Stats saved to {stats_path}")
        print(f"  Vel Mean: {vel_mean}")
        print(f"  Vel Std:  {vel_std}")
    else:
        print("Warning: No valid data found to compute stats.")

    # 4. Save Index Map
    print(f"Saving global index map ({len(global_index_map)} samples)...")
    with open(os.path.join(args.dst_dir, "index_map.json"), "w") as f:
        json.dump(global_index_map, f)
        
    print("Done.")

if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
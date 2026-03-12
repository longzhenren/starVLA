import os
import json
import glob
import argparse
import numpy as np
from tqdm import tqdm

def compute_and_save_percentiles(meta_dir, output_file):
    print(f"Scanning directory: {meta_dir}")
    meta_files = glob.glob(os.path.join(meta_dir, "*.json"))
    
    if not meta_files:
        print(f"Error: No JSON files found in {meta_dir}")
        return

    all_vel = []
    all_acc = []

    print(f"Loading {len(meta_files)} trajectories into memory...")
    for fpath in tqdm(meta_files, desc="Reading Data"):
        with open(fpath, 'r') as f:
            frames = json.load(f)
        
        if not frames: continue
        
        # 提取当前轨迹的线速度和线加速度
        vel = np.array([x['linvel'] for x in frames], dtype=np.float32)
        acc = np.array([x['linacc'] for x in frames], dtype=np.float32)
        
        all_vel.append(vel)
        all_acc.append(acc)

    # 内存足够，直接 concat 为一个巨大的 Numpy Array
    print("Concatenating arrays...")
    all_vel = np.concatenate(all_vel, axis=0) # Shape: [Total_Frames, 3]
    all_acc = np.concatenate(all_acc, axis=0) # Shape: [Total_Frames, 3]

    print(f"Total frames loaded: {len(all_vel)}")
    print("Computing 1% and 99% percentiles (this may take a few seconds)...")
    
    # 计算分位数 (axis=0 意味着在样本维度上计算，对xyz独立计算)
    vel_p01 = np.percentile(all_vel, 1.0, axis=0)
    vel_p99 = np.percentile(all_vel, 99.0, axis=0)
    
    acc_p01 = np.percentile(all_acc, 1.0, axis=0)
    acc_p99 = np.percentile(all_acc, 99.0, axis=0)

    # 组装为字典
    results = {
        "vel_p01": vel_p01.tolist(),
        "vel_p99": vel_p99.tolist(),
        "acc_p01": acc_p01.tolist(),
        "acc_p99": acc_p99.tolist(),
        "total_frames": len(all_vel)
    }

    # 保存到 JSON
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved percentiles to: {output_file}")
    print(f"  Vel 1%:  {results['vel_p01']}")
    print(f"  Vel 99%: {results['vel_p99']}")
    print(f"  Acc 1%:  {results['acc_p01']}")
    print(f"  Acc 99%: {results['acc_p99']}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True, help="数据集根目录 (包含 meta_20hz)")
    args = parser.parse_args()

    # 处理 20Hz
    meta_20 = os.path.join(args.data_dir, "meta_20hz")
    if os.path.exists(meta_20):
        out_20 = os.path.join(args.data_dir, "stats_percentiles_20hz.json")
        compute_and_save_percentiles(meta_20, out_20)

    # 处理 10Hz
    meta_10 = os.path.join(args.data_dir, "meta_10hz")
    if os.path.exists(meta_10):
        print("\n" + "="*40 + "\n")
        out_10 = os.path.join(args.data_dir, "stats_percentiles_10hz.json")
        compute_and_save_percentiles(meta_10, out_10)

if __name__ == "__main__":
    main()
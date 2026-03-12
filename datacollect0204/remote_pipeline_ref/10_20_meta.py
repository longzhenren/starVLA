import os
import json
import glob
import argparse
import shutil
import numpy as np
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

# ================= 配置 =================
HISTORY_WINDOW = 4  # K (注意：在10Hz下，时间跨度变大，但逻辑步数K不变)
HORIZON = 16        # H
# =======================================

class StatAccumulator:
    """统计累加器：计算 Mean/Std"""
    def __init__(self, name):
        self.name = name
        self.count = 0
        self.sum = np.zeros(3, dtype=np.float64)
        self.sq_sum = np.zeros(3, dtype=np.float64)

    def update(self, data):
        """data: [N, 3] array"""
        if len(data) == 0: return
        self.count += len(data)
        self.sum += np.sum(data, axis=0)
        self.sq_sum += np.sum(data ** 2, axis=0)

    def merge(self, other):
        self.count += other.count
        self.sum += other.sum
        self.sq_sum += other.sq_sum

    def compute_stats(self):
        if self.count == 0:
            return np.zeros(3), np.zeros(3)
        mean = self.sum / self.count
        var = (self.sq_sum / self.count) - (mean ** 2)
        std = np.sqrt(np.maximum(var, 0))
        return mean, std

def process_stats_worker(meta_files):
    """Worker: 计算一批 meta 文件的统计量"""
    stats = {
        "pos": StatAccumulator("pos"),
        "delta_pos": StatAccumulator("delta_pos"),
        "vel": StatAccumulator("linvel"),
        "acc": StatAccumulator("linacc")
    }

    for fpath in meta_files:
        try:
            with open(fpath, 'r') as f:
                frames = json.load(f)
            if not frames: continue

            # 提取数据
            pos = np.array([x['pos'] for x in frames], dtype=np.float64)
            vel = np.array([x['linvel'] for x in frames], dtype=np.float64)
            acc = np.array([x['linacc'] for x in frames], dtype=np.float64)

            # 更新基础统计
            stats["pos"].update(pos)
            stats["vel"].update(vel)
            stats["acc"].update(acc)

            # 更新 Delta Pos (当前 - 上一帧)
            if len(pos) > 1:
                delta = pos[1:] - pos[:-1]
                stats["delta_pos"].update(delta)

        except Exception as e:
            print(f"Error reading {fpath}: {e}")

    return stats

def resample_worker(src_path, dst_dir):
    """Worker: 读取20Hz meta -> 降采样 -> 写入10Hz meta"""
    try:
        traj_id = os.path.basename(src_path)
        with open(src_path, 'r') as f:
            frames = json.load(f)
        
        # 降采样: 切片 [::2]
        new_frames = frames[::2]
        
        if not new_frames: return None

        # 写入新文件
        dst_path = os.path.join(dst_dir, traj_id)
        with open(dst_path, 'w') as f:
            json.dump(new_frames, f)
            
        return len(new_frames)
    except Exception as e:
        print(f"Resample error {src_path}: {e}")
        return None

def generate_index_map(meta_dir, suffix):
    """生成指定 meta 目录的 index map"""
    print(f"正在生成 Index Map ({suffix})...")
    meta_files = glob.glob(os.path.join(meta_dir, "*.json"))
    index_map = []
    
    for fpath in tqdm(meta_files, desc=f"Indexing {suffix}"):
        traj_id = os.path.basename(fpath).replace(".json", "")
        with open(fpath, 'r') as f:
            frames = json.load(f)
        
        N = len(frames)
        if N >= HISTORY_WINDOW + 1:
            for i in range(HISTORY_WINDOW, N):
                index_map.append({
                    "traj_id": traj_id,
                    "list_idx": i,
                    "frame_idx": frames[i]["frame_idx"] # 保持原始图片索引
                })
    return index_map

def compute_dataset_stats(meta_dir, output_file, workers=8):
    """计算整个目录的统计量"""
    print(f"正在计算统计量: {meta_dir} ...")
    meta_files = glob.glob(os.path.join(meta_dir, "*.json"))
    
    # 分块
    chunk_size = max(1, len(meta_files) // workers)
    chunks = [meta_files[i:i + chunk_size] for i in range(0, len(meta_files), chunk_size)]
    
    global_stats = {
        "pos": StatAccumulator("pos"),
        "delta_pos": StatAccumulator("delta_pos"),
        "vel": StatAccumulator("linvel"),
        "acc": StatAccumulator("linacc")
    }

    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(process_stats_worker, chunk) for chunk in chunks]
        
        for future in tqdm(as_completed(futures), total=len(futures), desc="Computing Stats"):
            partial = future.result()
            for k in global_stats:
                global_stats[k].merge(partial[k])

    # 汇总结果
    results = {}
    for k, v in global_stats.items():
        mean, std = v.compute_stats()
        results[f"{k}_mean"] = mean.tolist()
        results[f"{k}_std"] = std.tolist()
    
    # 保存
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"统计量已保存: {output_file}")
    print(f"  Delta Pos Std: {results['delta_pos_std']}")
    print(f"  Vel Std:       {results['vel_std']}")
    print(f"  Acc Std:       {results['acc_std']}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True, help="数据集根目录 (包含 images, meta)")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    root = args.data_dir
    meta_orig = os.path.join(root, "meta")
    meta_20 = os.path.join(root, "meta_20hz")
    meta_10 = os.path.join(root, "meta_10hz")

    # 1. 目录重构: meta -> meta_20hz
    if os.path.exists(meta_orig) and not os.path.exists(meta_20):
        print(f"=== [1/5] 重命名 meta -> meta_20hz ===")
        os.rename(meta_orig, meta_20)
    elif os.path.exists(meta_20):
        print(f"=== [1/5] meta_20hz 已存在，跳过重命名 ===")
    else:
        print(f"错误: 找不到 meta 目录，也找不到 meta_20hz 目录。请检查路径。")
        return

    # 2. 计算 20Hz 统计量
    print(f"\n=== [2/5] 处理 20Hz 数据统计 ===")
    compute_dataset_stats(meta_20, os.path.join(root, "stats_20hz.json"), args.workers)
    
    # 生成 20Hz Index
    idx_20 = generate_index_map(meta_20, "20Hz")
    with open(os.path.join(root, "index_map_20hz.json"), 'w') as f:
        json.dump(idx_20, f)

    # 3. 生成 10Hz 元数据
    print(f"\n=== [3/5] 生成 10Hz 元数据 (降采样) ===")
    os.makedirs(meta_10, exist_ok=True)
    meta_20_files = glob.glob(os.path.join(meta_20, "*.json"))
    
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(resample_worker, f, meta_10) for f in meta_20_files]
        for _ in tqdm(as_completed(futures), total=len(futures), desc="Resampling"):
            pass

    # 4. 计算 10Hz 统计量 (Delta Pos 会显著变化)
    print(f"\n=== [4/5] 处理 10Hz 数据统计 ===")
    compute_dataset_stats(meta_10, os.path.join(root, "stats_10hz.json"), args.workers)

    # 5. 生成 10Hz Index
    print(f"\n=== [5/5] 生成 10Hz Index Map ===")
    idx_10 = generate_index_map(meta_10, "10Hz")
    with open(os.path.join(root, "index_map_10hz.json"), 'w') as f:
        json.dump(idx_10, f)

    print("\n====== 全部完成 ======")
    print(f"数据集结构已更新: {root}")
    print(f"  - images/ (共享)")
    print(f"  - depth_images/ (共享)")
    print(f"  - meta_20hz/ + index_map_20hz.json + stats_20hz.json")
    print(f"  - meta_10hz/ + index_map_10hz.json + stats_10hz.json")

if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
#!/usr/bin/env python3
# Quick compute global stats without complex imports

import json
import numpy as np
from datasets import load_dataset
from pathlib import Path

def compute_stats(data_dir: str, max_samples: int = 10000):
    """Compute global normalization statistics."""
    print(f"Loading dataset from: {data_dir}")

    # Load dataset
    dataset = load_dataset(
        "parquet",
        data_dir=data_dir,
        split="train",
        streaming=True,
    )

    vel_list = []
    acc_list = []
    sample_count = 0

    print(f"Computing statistics from up to {max_samples} samples...")

    for sample in dataset:
        if sample_count >= max_samples:
            break

        try:
            frame_json = json.loads(sample["json"])
            traj = frame_json["trajectory"]

            vel = [traj["linvel"][0], traj["linvel"][1], traj["linvel"][2]]
            acc = [traj["linacc"][0], traj["linacc"][1], traj["linacc"][2]]

            vel_list.append(vel)
            acc_list.append(acc)
            sample_count += 1

            if sample_count % 1000 == 0:
                print(f"  Processed {sample_count} samples...")
        except Exception as e:
            continue

    vel_array = np.array(vel_list)
    acc_array = np.array(acc_list)

    stats = {
        'vel_mean': np.mean(vel_array, axis=0).tolist(),
        'vel_std': np.std(vel_array, axis=0).tolist(),
        'acc_mean': np.mean(acc_array, axis=0).tolist(),
        'acc_std': np.std(acc_array, axis=0).tolist(),
    }

    print(f"\nComputed statistics from {sample_count} samples:")
    print(f"  vel_mean: {stats['vel_mean']}")
    print(f"  vel_std: {stats['vel_std']}")
    print(f"  acc_mean: {stats['acc_mean']}")
    print(f"  acc_std: {stats['acc_std']}")

    return stats

if __name__ == '__main__':
    import sys

    data_dir = sys.argv[1] if len(sys.argv) > 1 else "/root/shared-nvme/zhangzhibo/uav-flow3"
    output_file = sys.argv[2] if len(sys.argv) > 2 else "/root/starVLA/global_stats.json"
    max_samples = int(sys.argv[3]) if len(sys.argv) > 3 else 10000

    stats = compute_stats(data_dir, max_samples)

    # Save to file
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(stats, f, indent=2)

    print(f"\n✅ Statistics saved to: {output_path}")

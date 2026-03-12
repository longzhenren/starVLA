#!/usr/bin/env python3
"""
数据集分片工具
将大型parquet数据集分成多个分片，每个分片可以独立加载到/dev/shm训练
"""

import os
import json
import random
from pathlib import Path
from typing import List, Dict
import argparse


def get_file_size_gb(file_path: Path) -> float:
    """获取文件大小（GB）"""
    return file_path.stat().st_size / (1024 ** 3)


def create_shards(
    data_dir: str,
    num_shards: int = 3,
    output_dir: str = "/root/starVLA/scripts/dataset_shards",
    shuffle: bool = True,
    seed: int = 42
) -> List[Dict]:
    """
    将数据集分成多个分片

    Args:
        data_dir: 数据目录
        num_shards: 分片数量
        output_dir: 输出目录
        shuffle: 是否打乱文件顺序
        seed: 随机种子

    Returns:
        分片信息列表
    """
    data_path = Path(data_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # 获取所有parquet文件
    parquet_files = list(data_path.glob("*.parquet"))

    if not parquet_files:
        raise ValueError(f"No parquet files found in {data_dir}")

    print(f"Found {len(parquet_files)} parquet files")

    # 获取文件大小
    file_info = []
    total_size = 0
    for f in parquet_files:
        size_gb = get_file_size_gb(f)
        file_info.append({
            "path": str(f),
            "name": f.name,
            "size_gb": size_gb
        })
        total_size += size_gb

    print(f"Total dataset size: {total_size:.2f}GB")
    print(f"Target shard size: {total_size / num_shards:.2f}GB")

    # 打乱文件顺序
    if shuffle:
        random.seed(seed)
        random.shuffle(file_info)
        print(f"Files shuffled with seed={seed}")

    # 使用贪心算法分配文件到分片（尽量使每个分片大小相近）
    shards = [[] for _ in range(num_shards)]
    shard_sizes = [0.0] * num_shards

    # 按文件大小降序排序
    file_info_sorted = sorted(file_info, key=lambda x: x["size_gb"], reverse=True)

    # 贪心分配：每次将文件分配给当前最小的分片
    for file in file_info_sorted:
        # 找到当前最小的分片
        min_idx = shard_sizes.index(min(shard_sizes))
        shards[min_idx].append(file)
        shard_sizes[min_idx] += file["size_gb"]

    # 生成分片配置
    shard_configs = []
    for i, (shard, size) in enumerate(zip(shards, shard_sizes)):
        shard_id = f"shard_{i+1}_of_{num_shards}"
        config = {
            "shard_id": shard_id,
            "shard_index": i,
            "total_shards": num_shards,
            "num_files": len(shard),
            "total_size_gb": size,
            "files": [f["name"] for f in shard],
            "file_paths": [f["path"] for f in shard]
        }
        shard_configs.append(config)

        # 保存分片配置
        config_file = output_path / f"{shard_id}.json"
        with open(config_file, 'w') as f:
            json.dump(config, f, indent=2)

        print(f"\nShard {i+1}/{num_shards}:")
        print(f"  Files: {len(shard)}")
        print(f"  Size: {size:.2f}GB")
        print(f"  Config: {config_file}")

    # 保存总体配置
    summary = {
        "total_files": len(parquet_files),
        "total_size_gb": total_size,
        "num_shards": num_shards,
        "shuffle": shuffle,
        "seed": seed if shuffle else None,
        "shards": [
            {
                "shard_id": s["shard_id"],
                "num_files": s["num_files"],
                "size_gb": s["total_size_gb"]
            }
            for s in shard_configs
        ]
    }

    summary_file = output_path / "shards_summary.json"
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nSummary saved to: {summary_file}")
    print(f"\nShard balance:")
    sizes = [s["total_size_gb"] for s in shard_configs]
    print(f"  Min: {min(sizes):.2f}GB")
    print(f"  Max: {max(sizes):.2f}GB")
    print(f"  Avg: {sum(sizes)/len(sizes):.2f}GB")
    print(f"  Std: {(sum((s - sum(sizes)/len(sizes))**2 for s in sizes) / len(sizes))**0.5:.2f}GB")

    return shard_configs


def main():
    parser = argparse.ArgumentParser(description="Create dataset shards")
    parser.add_argument(
        "--data-dir",
        default="/root/shared-nvme/zhangzhibo/uav-flow3/data",
        help="Data directory containing parquet files"
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=3,
        help="Number of shards to create"
    )
    parser.add_argument(
        "--output-dir",
        default="/root/starVLA/scripts/dataset_shards",
        help="Output directory for shard configs"
    )
    parser.add_argument(
        "--no-shuffle",
        action="store_true",
        help="Do not shuffle files"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for shuffling"
    )

    args = parser.parse_args()

    print("=" * 80)
    print("Dataset Sharding Tool")
    print("=" * 80)

    shards = create_shards(
        data_dir=args.data_dir,
        num_shards=args.num_shards,
        output_dir=args.output_dir,
        shuffle=not args.no_shuffle,
        seed=args.seed
    )

    print("\n" + "=" * 80)
    print("Sharding complete!")
    print("=" * 80)
    print(f"\nNext steps:")
    print(f"1. Review shard configs in: {args.output_dir}")
    print(f"2. Train each shard separately:")
    for i in range(args.num_shards):
        print(f"   python scripts/train_shard.py --shard-id shard_{i+1}_of_{args.num_shards}")


if __name__ == "__main__":
    main()

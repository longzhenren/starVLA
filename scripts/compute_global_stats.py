#!/usr/bin/env python3
# Copyright 2026 UAV-VLA Amur@BUAA-ColaLAB
# Compute Global Normalization Statistics

"""
Compute global normalization statistics for velocity and acceleration.

This script computes mean and std for velocity and acceleration across
the entire dataset, which are used for normalizing actions during training.

Usage:
    python scripts/compute_global_stats.py \
        --data_dir /path/to/parquet_files \
        --output_file global_stats.json \
        --max_samples 10000
"""

import argparse
import json
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from starVLA.dataloader.hf_uav_dataset_v2 import HFUAVDatasetV2, HFUAVDatasetConfig


def main():
    parser = argparse.ArgumentParser(description='Compute global normalization statistics')
    parser.add_argument('--data_dir', type=str, required=True,
                       help='Path to parquet data directory')
    parser.add_argument('--output_file', type=str, default='global_stats.json',
                       help='Output JSON file path')
    parser.add_argument('--max_samples', type=int, default=10000,
                       help='Maximum number of samples to use for statistics')
    parser.add_argument('--dataset_name', type=str, default='AmurBear/uav-flow3',
                       help='HuggingFace dataset name (if not using local data)')
    parser.add_argument('--use_remote', action='store_true',
                       help='Use remote HuggingFace dataset instead of local')

    args = parser.parse_args()

    print("=" * 80)
    print("Computing Global Normalization Statistics")
    print("=" * 80)
    print(f"Data directory: {args.data_dir if not args.use_remote else args.dataset_name}")
    print(f"Max samples: {args.max_samples}")
    print(f"Output file: {args.output_file}")
    print()

    # Create dataset config
    config = HFUAVDatasetConfig(
        data_dir=args.data_dir if not args.use_remote else None,
        dataset_name=args.dataset_name if args.use_remote else "AmurBear/uav-flow3",
        streaming=True,
        horizon=16,
        history_window=4,
        output_mode="PWVA",
        normalize_actions=False,  # Don't normalize yet
    )

    # Create dataset
    print("Loading dataset...")
    dataset = HFUAVDatasetV2(config)

    # Compute statistics
    print(f"Computing statistics from up to {args.max_samples} samples...")
    global_stats = dataset.compute_global_statistics(max_samples=args.max_samples)

    # Save to file
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    stats_dict = global_stats.to_dict()
    with open(output_path, 'w') as f:
        json.dump(stats_dict, f, indent=2)

    print()
    print("=" * 80)
    print("Statistics saved to:", output_path)
    print("=" * 80)
    print()
    print("Statistics:")
    print(f"  vel_mean: {stats_dict['vel_mean']}")
    print(f"  vel_std:  {stats_dict['vel_std']}")
    print(f"  acc_mean: {stats_dict['acc_mean']}")
    print(f"  acc_std:  {stats_dict['acc_std']}")
    print()
    print("You can now use these statistics in your training configuration:")
    print(f"  config.global_stats = GlobalNormalizationStats.from_dict(stats_dict)")
    print()


if __name__ == '__main__':
    main()

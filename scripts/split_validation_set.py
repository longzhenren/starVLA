#!/usr/bin/env python3
# Copyright 2026 UAV-VLA Amur@BUAA-ColaLAB
# Validation Set Splitter for Phase 6

"""
Validation Set Splitter
=======================

Splits the dataset into training and validation sets to ensure no overlap.

Usage:
    python3 scripts/split_validation_set.py \\
        --data_dir /media/user/APP/parquet_files/ \\
        --train_ratio 0.995 \\
        --output_dir /media/user/APP/parquet_files_split/
"""

import argparse
from pathlib import Path
import shutil
import random
from tqdm import tqdm


def split_dataset(
    data_dir: str,
    train_ratio: float = 0.995,
    output_dir: str = None,
    seed: int = 42,
):
    """
    Split dataset into train and validation sets.

    Args:
        data_dir: Input data directory
        train_ratio: Ratio of training data (default: 0.995 = 99.5%)
        output_dir: Output directory (default: data_dir + '_split')
        seed: Random seed for reproducibility
    """
    data_path = Path(data_dir)

    if output_dir is None:
        output_dir = str(data_path) + '_split'

    output_path = Path(output_dir)
    train_path = output_path / 'train'
    val_path = output_path / 'val'

    # Create output directories
    train_path.mkdir(parents=True, exist_ok=True)
    val_path.mkdir(parents=True, exist_ok=True)

    print(f"Input directory: {data_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Train ratio: {train_ratio}")
    print(f"Random seed: {seed}")

    # Find all parquet files
    parquet_files = sorted(list(data_path.glob("*.parquet")))

    if not parquet_files:
        print("No parquet files found!")
        return

    print(f"Found {len(parquet_files)} parquet files")

    # Set random seed
    random.seed(seed)

    # Shuffle files
    random.shuffle(parquet_files)

    # Split files
    num_train = int(len(parquet_files) * train_ratio)
    train_files = parquet_files[:num_train]
    val_files = parquet_files[num_train:]

    print(f"Train files: {len(train_files)}")
    print(f"Val files: {len(val_files)}")

    # Copy train files
    print("Copying train files...")
    for f in tqdm(train_files):
        shutil.copy2(f, train_path / f.name)

    # Copy val files
    print("Copying val files...")
    for f in tqdm(val_files):
        shutil.copy2(f, val_path / f.name)

    print("Done!")
    print(f"Train data: {train_path}")
    print(f"Val data: {val_path}")


def main():
    parser = argparse.ArgumentParser(description="Split validation set")

    parser.add_argument("--data_dir", type=str, required=True,
                        help="Input data directory")
    parser.add_argument("--train_ratio", type=float, default=0.995,
                        help="Ratio of training data (default: 0.995)")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory (default: data_dir + '_split')")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")

    args = parser.parse_args()

    split_dataset(
        data_dir=args.data_dir,
        train_ratio=args.train_ratio,
        output_dir=args.output_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

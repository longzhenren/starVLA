#!/usr/bin/env python3
"""
UAV Data Preprocessor with Batch-Level Shuffling

This script:
1. Loads all samples from HFUAVDatasetV2
2. Performs batch-level shuffling
3. Saves preprocessed data to disk for fast loading during training

Usage:
    python scripts/preprocess_uav_data.py --config <config_yaml> --output_dir <output_dir>
"""

import os
import sys
import argparse
import pickle
import random
from pathlib import Path
from tqdm import tqdm
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from starVLA.dataloader import disk_uav_dataset
from starVLA.dataloader.disk_uav_dataset import HFUAVDatasetConfig, GlobalNormalizationStats
from omegaconf import OmegaConf


def load_config(config_path: str):
    """Load configuration from YAML file."""
    cfg = OmegaConf.load(config_path)
    return cfg


def create_dataset_config(cfg):
    """Create HFUAVDatasetConfig from training config."""
    data_cfg = cfg.data

    # Load global stats if available
    global_stats = None
    if data_cfg.get("compute_global_stats", False):
        stats_path = os.path.join(data_cfg.data_root_dir, "global_stats.json")
        if os.path.exists(stats_path):
            global_stats = GlobalNormalizationStats.from_json(stats_path)
            print(f"Loaded global stats from {stats_path}")

    # Create dataset config
    dataset_config = HFUAVDatasetConfig(
        dataset_name=None,
        data_dir=data_cfg.data_root_dir,
        split="train",
        streaming=False,  # MUST be False for preprocessing
        horizon=data_cfg.horizon,
        history_window=data_cfg.get("history_window", 0),
        stride=data_cfg.get("stride", 1),
        output_mode=cfg.loss.get("output_mode", "PVA"),
        use_delta_pos=data_cfg.get("use_delta_pos", True),
        use_delta_att=data_cfg.get("use_delta_att", True),
        enable_tail_padding=data_cfg.get("enable_tail_padding", True),
        normalize_actions=data_cfg.get("normalize_actions", True),
        global_stats=global_stats,
    )

    return dataset_config


def preprocess_and_save(config_path: str, output_dir: str, seed: int = 42):
    """
    Preprocess UAV dataset with batch-level shuffling.

    Args:
        config_path: Path to training config YAML
        output_dir: Directory to save preprocessed data
        seed: Random seed for shuffling
    """
    print(f"=== UAV Data Preprocessor ===")
    print(f"Config: {config_path}")
    print(f"Output: {output_dir}")
    print(f"Seed: {seed}")
    print()

    # Load config
    cfg = load_config(config_path)
    dataset_config = create_dataset_config(cfg)

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Save config
    config_save_path = os.path.join(output_dir, "dataset_config.pkl")
    with open(config_save_path, "wb") as f:
        pickle.dump(dataset_config, f)
    print(f"✓ Saved dataset config to {config_save_path}")

    # Load dataset (this will preload all samples)
    print(f"\n[1/3] Loading dataset...")
    dataset = disk_uav_dataset.HFUAVDatasetV2(dataset_config, cache_samples=False)

    # Get all samples
    print(f"\n[2/3] Collecting samples...")
    if hasattr(dataset, '_cached_samples') and dataset._cached_samples is not None:
        samples = dataset._cached_samples
        print(f"✓ Using preloaded samples: {len(samples)} samples")
    else:
        print("ERROR: Dataset did not preload samples. Check streaming=False.")
        return

    # Shuffle samples
    print(f"\n[3/3] Shuffling samples (seed={seed})...")
    random.seed(seed)
    random.shuffle(samples)
    print(f"✓ Shuffled {len(samples)} samples")

    # Save shuffled samples in chunks (to avoid memory issues)
    chunk_size = 10000
    num_chunks = (len(samples) + chunk_size - 1) // chunk_size

    print(f"\n[4/4] Saving preprocessed data ({num_chunks} chunks)...")
    for i in tqdm(range(num_chunks), desc="Saving chunks"):
        start_idx = i * chunk_size
        end_idx = min((i + 1) * chunk_size, len(samples))
        chunk = samples[start_idx:end_idx]

        chunk_path = os.path.join(output_dir, f"chunk_{i:04d}.pkl")
        with open(chunk_path, "wb") as f:
            pickle.dump(chunk, f)

    # Save metadata
    metadata = {
        "num_samples": len(samples),
        "num_chunks": num_chunks,
        "chunk_size": chunk_size,
        "seed": seed,
        "config_path": config_path,
    }
    metadata_path = os.path.join(output_dir, "metadata.pkl")
    with open(metadata_path, "wb") as f:
        pickle.dump(metadata, f)
    print(f"✓ Saved metadata to {metadata_path}")

    print(f"\n=== Preprocessing Complete ===")
    print(f"Total samples: {len(samples)}")
    print(f"Output directory: {output_dir}")
    print(f"Chunks: {num_chunks}")


def main():
    parser = argparse.ArgumentParser(description="Preprocess UAV dataset with batch-level shuffling")
    parser.add_argument("--config", type=str, required=True, help="Path to training config YAML")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for preprocessed data")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for shuffling")

    args = parser.parse_args()

    preprocess_and_save(args.config, args.output_dir, args.seed)


if __name__ == "__main__":
    main()

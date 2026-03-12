#!/usr/bin/env python3
# Copyright 2026 UAV-VLA Amur@BUAA-ColaLAB
# Phase 6 Evaluation Script

"""
Phase 6 Evaluation Script
=========================

Evaluates trained Phase 6 models using Mode A (camera-based) or Mode B (closed-loop).

Usage:
    # Mode A evaluation (fast, no PX4 required)
    python scripts/evaluate_phase6.py \\
        --checkpoint outputs/exp6_1_qwen3_2b_oft_pwva_50k/checkpoint-10000 \\
        --config /tmp/phase6_configs/exp6_1_qwen3_2b_oft_pwva_50k.yaml \\
        --mode A \\
        --num_samples 100

    # Mode B evaluation (closed-loop with PX4)
    python scripts/evaluate_phase6.py \\
        --checkpoint outputs/exp6_1_qwen3_2b_oft_pwva_50k/checkpoint-10000 \\
        --config /tmp/phase6_configs/exp6_1_qwen3_2b_oft_pwva_50k.yaml \\
        --mode B \\
        --mavlink_connection udpin:127.0.0.1:14580

    # Evaluate all checkpoints in a directory
    python scripts/evaluate_phase6.py \\
        --checkpoint_dir outputs/exp6_1_qwen3_2b_oft_pwva_50k \\
        --config /tmp/phase6_configs/exp6_1_qwen3_2b_oft_pwva_50k.yaml \\
        --mode A
"""

import argparse
import json
import logging
from pathlib import Path
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from starVLA.evaluation.model_inference import ModelInference
from starVLA.evaluation.mode_a_evaluator import ModeAEvaluator
from starVLA.evaluation.mode_b_evaluator import ModeBEvaluator
from starVLA.evaluation.metrics import EvaluationMetrics
from starVLA.dataloader.hf_uav_dataset import get_hf_uav_dataset

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def create_val_dataset(config_path: str, num_samples: int = 1000):
    """Create validation dataset from config."""
    from omegaconf import OmegaConf

    config = OmegaConf.load(config_path)

    # Determine delta mode based on state_manager config
    state_manager_cfg = config.get("state_manager", {})
    input_mode = state_manager_cfg.get("input_mode", "PVA")

    use_delta_pos = "W" in input_mode
    use_delta_att = "W" in input_mode
    include_att = "W" in input_mode

    # Create validation dataset
    val_dataset = get_hf_uav_dataset(
        data_dir=config.datasets.vla_data.get("data_dir"),
        horizon=config.datasets.vla_data.get("horizon", 5),
        max_samples=num_samples,
        cache_samples=True,
        use_depth=config.datasets.vla_data.get("use_depth", False),
        use_delta_pos=use_delta_pos,
        use_delta_att=use_delta_att,
        include_att=include_att,
    )

    return val_dataset


def evaluate_checkpoint(
    checkpoint_path: str,
    config_path: str,
    mode: str = "A",
    num_samples: int = 100,
    mavlink_connection: str = "udpin:127.0.0.1:14580",
    device: str = "cuda:0",
    output_dir: str = "outputs/evaluations",
):
    """Evaluate a single checkpoint."""
    logger.info(f"Evaluating checkpoint: {checkpoint_path}")
    logger.info(f"Mode: {mode}")

    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load model
    logger.info("Loading model...")
    model_inf = ModelInference(
        checkpoint_path=checkpoint_path,
        config_path=config_path,
        device=device,
    )

    # Create validation dataset (for Mode A)
    if mode == "A":
        logger.info("Creating validation dataset...")
        val_dataset = create_val_dataset(config_path, num_samples=num_samples)

        # Create evaluator
        evaluator = ModeAEvaluator(
            model_inference=model_inf,
            val_dataset=val_dataset,
            device=device,
        )

        # Run evaluation
        results = evaluator.evaluate(num_samples=num_samples)

    elif mode == "B":
        # Create evaluator
        evaluator = ModeBEvaluator(
            model_inference=model_inf,
            mavlink_connection=mavlink_connection,
            device=device,
        )

        # Load test scenarios (you need to define these)
        test_scenarios = []  # TODO: Load from file or generate
        logger.warning("Mode B evaluation requires test scenarios to be defined")

        # Run evaluation
        results = evaluator.evaluate(test_scenarios=test_scenarios)

    else:
        raise ValueError(f"Invalid mode: {mode}. Must be 'A' or 'B'")

    # Save results
    checkpoint_name = Path(checkpoint_path).name
    results_file = output_path / f"{checkpoint_name}_mode{mode}_results.json"

    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)

    logger.info(f"Results saved to: {results_file}")

    return results


def evaluate_all_checkpoints(
    checkpoint_dir: str,
    config_path: str,
    mode: str = "A",
    num_samples: int = 100,
    device: str = "cuda:0",
    output_dir: str = "outputs/evaluations",
):
    """Evaluate all checkpoints in a directory."""
    checkpoint_dir = Path(checkpoint_dir)

    # Find all checkpoint directories
    checkpoint_dirs = sorted([
        d for d in checkpoint_dir.iterdir()
        if d.is_dir() and d.name.startswith("checkpoint-")
    ])

    if not checkpoint_dirs:
        logger.error(f"No checkpoints found in {checkpoint_dir}")
        return

    logger.info(f"Found {len(checkpoint_dirs)} checkpoints")

    all_results = {}

    for ckpt_dir in checkpoint_dirs:
        try:
            results = evaluate_checkpoint(
                checkpoint_path=str(ckpt_dir),
                config_path=config_path,
                mode=mode,
                num_samples=num_samples,
                device=device,
                output_dir=output_dir,
            )
            all_results[ckpt_dir.name] = results
        except Exception as e:
            logger.error(f"Failed to evaluate {ckpt_dir}: {e}")

    # Save summary
    summary_file = Path(output_dir) / f"{checkpoint_dir.name}_summary.json"
    with open(summary_file, 'w') as f:
        json.dump(all_results, f, indent=2)

    logger.info(f"Summary saved to: {summary_file}")

    # Print summary table
    print("\n" + "="*80)
    print("Evaluation Summary")
    print("="*80)
    print(f"{'Checkpoint':<30} {'nDTW':<10} {'ATE':<10} {'FDE':<10} {'SR':<10}")
    print("-"*80)

    for ckpt_name, results in all_results.items():
        print(f"{ckpt_name:<30} "
              f"{results['ndtw_mean']:<10.4f} "
              f"{results['ate_mean']:<10.4f} "
              f"{results['fde_mean']:<10.4f} "
              f"{results['success_rate']:<10.2%}")

    print("="*80)


def main():
    parser = argparse.ArgumentParser(description="Evaluate Phase 6 models")

    # Checkpoint arguments
    parser.add_argument("--checkpoint", type=str, help="Path to checkpoint directory")
    parser.add_argument("--checkpoint_dir", type=str, help="Path to directory containing multiple checkpoints")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML file")

    # Evaluation arguments
    parser.add_argument("--mode", type=str, choices=["A", "B"], default="A",
                        help="Evaluation mode: A (camera-based) or B (closed-loop)")
    parser.add_argument("--num_samples", type=int, default=100,
                        help="Number of samples to evaluate (Mode A only)")
    parser.add_argument("--mavlink_connection", type=str, default="udpin:127.0.0.1:14580",
                        help="MAVLink connection string (Mode B only)")

    # Device arguments
    parser.add_argument("--device", type=str, default="cuda:0",
                        help="Device to run evaluation on")

    # Output arguments
    parser.add_argument("--output_dir", type=str, default="outputs/evaluations",
                        help="Output directory for results")

    args = parser.parse_args()

    # Validate arguments
    if not args.checkpoint and not args.checkpoint_dir:
        parser.error("Must specify either --checkpoint or --checkpoint_dir")

    if args.checkpoint and args.checkpoint_dir:
        parser.error("Cannot specify both --checkpoint and --checkpoint_dir")

    # Run evaluation
    if args.checkpoint:
        evaluate_checkpoint(
            checkpoint_path=args.checkpoint,
            config_path=args.config,
            mode=args.mode,
            num_samples=args.num_samples,
            mavlink_connection=args.mavlink_connection,
            device=args.device,
            output_dir=args.output_dir,
        )
    else:
        evaluate_all_checkpoints(
            checkpoint_dir=args.checkpoint_dir,
            config_path=args.config,
            mode=args.mode,
            num_samples=args.num_samples,
            device=args.device,
            output_dir=args.output_dir,
        )


if __name__ == "__main__":
    main()

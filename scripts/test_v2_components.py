#!/usr/bin/env python3
# Copyright 2026 UAV-VLA Amur@BUAA-ColaLAB
# Test V2 Architecture Components

"""
Test script for UAV-VLA V2 architecture components.

This script tests:
1. Data loader V2 with history actions
2. Global normalization statistics
3. Model adapter with history support
4. Stateful predictor with temporal integration

Usage:
    python scripts/test_v2_components.py \
        --data_dir /path/to/parquet_files \
        --num_samples 10
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import torch

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def test_data_loader_v2(data_dir: str, num_samples: int = 10):
    """Test V2 data loader with history actions."""
    print("\n" + "=" * 80)
    print("TEST 1: Data Loader V2")
    print("=" * 80)

    from starVLA.dataloader.hf_uav_dataset_v2 import HFUAVDatasetV2, HFUAVDatasetConfig

    # Create config
    config = HFUAVDatasetConfig(
        data_dir=data_dir,
        horizon=16,
        history_window=4,
        output_mode="PWVA",
        enable_tail_padding=True,
        normalize_actions=False,
        max_samples=num_samples,
    )

    # Create dataset
    print(f"Creating dataset with config:")
    print(f"  horizon: {config.horizon}")
    print(f"  history_window: {config.history_window}")
    print(f"  output_mode: {config.output_mode}")
    print(f"  enable_tail_padding: {config.enable_tail_padding}")

    dataset = HFUAVDatasetV2(config)

    # Test iteration
    print(f"\nIterating over {num_samples} samples...")
    sample_count = 0
    for sample in dataset:
        sample_count += 1
        if sample_count == 1:
            print(f"\nFirst sample structure:")
            print(f"  image: {type(sample['image'])}, len={len(sample['image'])}")
            print(f"  lang: {sample['lang'][:50]}...")
            print(f"  state: {sample['state'].shape}")
            print(f"  history_actions: {sample['history_actions'].shape}")
            print(f"  action: {sample['action'].shape}")
            print(f"  action_mask: {sample['action_mask'].shape}")
            print(f"  action_mask values: {sample['action_mask']}")

        if sample_count >= num_samples:
            break

    print(f"\n✅ Data loader test passed! Loaded {sample_count} samples")
    return True


def test_global_stats(data_dir: str, max_samples: int = 100):
    """Test global normalization statistics computation."""
    print("\n" + "=" * 80)
    print("TEST 2: Global Normalization Statistics")
    print("=" * 80)

    from starVLA.dataloader.hf_uav_dataset_v2 import HFUAVDatasetV2, HFUAVDatasetConfig

    config = HFUAVDatasetConfig(
        data_dir=data_dir,
        horizon=16,
        history_window=4,
        output_mode="PWVA",
    )

    dataset = HFUAVDatasetV2(config)

    print(f"Computing statistics from {max_samples} samples...")
    global_stats = dataset.compute_global_statistics(max_samples=max_samples)

    print(f"\nComputed statistics:")
    print(f"  vel_mean: {global_stats.vel_mean}")
    print(f"  vel_std: {global_stats.vel_std}")
    print(f"  acc_mean: {global_stats.acc_mean}")
    print(f"  acc_std: {global_stats.acc_std}")

    # Test serialization
    stats_dict = global_stats.to_dict()
    print(f"\n✅ Statistics computation passed!")

    # Test with normalization enabled
    print(f"\nTesting with normalization enabled...")
    config.normalize_actions = True
    config.global_stats = global_stats
    dataset_normalized = HFUAVDatasetV2(config)

    for i, sample in enumerate(dataset_normalized):
        if i == 0:
            print(f"  Normalized action sample: {sample['action'][0]}")
        if i >= 1:
            break

    print(f"✅ Normalization test passed!")
    return global_stats


def test_model_adapter():
    """Test model adapter with history actions support."""
    print("\n" + "=" * 80)
    print("TEST 3: Model Adapter")
    print("=" * 80)

    from starVLA.model.adapters.history_actions_adapter import HistoryActionsModelAdapter

    # Create a dummy base model
    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(12, 12)

        def forward(self, batch_images, instructions, actions, state=None, **kwargs):
            # Dummy forward pass
            B = len(batch_images)
            H = actions.shape[1]
            predictions = torch.randn(B, H, 12)
            return {
                'action_loss': torch.tensor(0.5),
                'predictions': predictions
            }

    base_model = DummyModel()
    print("Created dummy base model")

    # Wrap with adapter
    adapter = HistoryActionsModelAdapter(base_model, history_window=4)
    print("Wrapped with HistoryActionsModelAdapter")

    # Test forward pass
    B, K, H, D = 2, 4, 16, 12
    batch_images = [[None] for _ in range(B)]
    instructions = ["test instruction"] * B
    actions = torch.randn(B, H, D)
    action_mask = torch.ones(B, H)
    action_mask[:, -3:] = 0  # Last 3 timesteps are padding
    state = torch.randn(B, 1, D)
    history_actions = torch.randn(B, K, D)

    print(f"\nTest inputs:")
    print(f"  batch_images: {len(batch_images)} samples")
    print(f"  actions: {actions.shape}")
    print(f"  action_mask: {action_mask.shape}, valid={action_mask.sum().item()}/{action_mask.numel()}")
    print(f"  state: {state.shape}")
    print(f"  history_actions: {history_actions.shape}")

    output = adapter(
        batch_images=batch_images,
        instructions=instructions,
        actions=actions,
        action_mask=action_mask,
        state=state,
        history_actions=history_actions,
    )

    print(f"\nOutput:")
    print(f"  action_loss: {output['action_loss'].item():.4f}")
    if 'masked_action_loss' in output:
        print(f"  masked_action_loss: {output['masked_action_loss'].item():.4f}")

    print(f"\n✅ Model adapter test passed!")
    return True


def test_stateful_predictor():
    """Test stateful predictor with temporal integration."""
    print("\n" + "=" * 80)
    print("TEST 4: Stateful Predictor")
    print("=" * 80)

    from starVLA.inference.stateful_predictor import (
        StatefulPredictor,
        TemporalIntegrationConfig,
        StatefulPredictorSimple
    )

    # Create a dummy model
    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def predict(self, images, instructions, states, history_actions):
            B = states.shape[0]
            H = 16
            D = 12
            return torch.randn(B, H, D)

        def eval(self):
            return self

    model = DummyModel()
    print("Created dummy model")

    # Test temporal integration modes
    for weight_mode in ['uniform', 'linear_decay', 'exponential_decay']:
        print(f"\nTesting weight_mode: {weight_mode}")

        config = TemporalIntegrationConfig(
            horizon=16,
            history_window=4,
            weight_mode=weight_mode,
            decay_rate=0.3,
        )

        predictor = StatefulPredictor(config, model, device='cpu')
        predictor.reset()

        # Simulate inference loop
        num_steps = 10
        trajectory = []

        for t in range(num_steps):
            state = np.random.randn(1, 12).astype(np.float32)
            image = None  # Dummy image
            instruction = "test instruction"

            action, raw_pred = predictor.predict_and_integrate(
                state=state,
                image=image,
                instruction=instruction,
                return_raw_prediction=True
            )

            trajectory.append(action)
            predictor.update_history(action)

        trajectory = np.array(trajectory)
        print(f"  Generated trajectory: {trajectory.shape}")
        print(f"  Mean action: {trajectory.mean(axis=0)[:3]}")
        print(f"  Std action: {trajectory.std(axis=0)[:3]}")

    print(f"\n✅ Stateful predictor test passed!")

    # Test simple predictor (without temporal integration)
    print(f"\nTesting StatefulPredictorSimple...")
    simple_predictor = StatefulPredictorSimple(history_window=4, model=model, device='cpu')
    simple_predictor.reset()

    for t in range(5):
        state = np.random.randn(1, 12).astype(np.float32)
        action = simple_predictor.predict(state, None, "test")
        simple_predictor.update_history(action)

    print(f"✅ Simple predictor test passed!")
    return True


def main():
    parser = argparse.ArgumentParser(description='Test V2 architecture components')
    parser.add_argument('--data_dir', type=str, required=True,
                       help='Path to parquet data directory')
    parser.add_argument('--num_samples', type=int, default=10,
                       help='Number of samples to test')
    parser.add_argument('--max_stats_samples', type=int, default=100,
                       help='Max samples for statistics computation')
    parser.add_argument('--skip_data', action='store_true',
                       help='Skip data loader tests (useful if no data available)')

    args = parser.parse_args()

    print("=" * 80)
    print("UAV-VLA V2 Architecture Component Tests")
    print("=" * 80)
    print(f"Data directory: {args.data_dir}")
    print(f"Num samples: {args.num_samples}")

    results = {}

    # Test 1: Data loader
    if not args.skip_data:
        try:
            results['data_loader'] = test_data_loader_v2(args.data_dir, args.num_samples)
        except Exception as e:
            print(f"\n❌ Data loader test failed: {e}")
            results['data_loader'] = False

        # Test 2: Global stats
        try:
            global_stats = test_global_stats(args.data_dir, args.max_stats_samples)
            results['global_stats'] = True
        except Exception as e:
            print(f"\n❌ Global stats test failed: {e}")
            results['global_stats'] = False
    else:
        print("\n⏭️  Skipping data loader tests")
        results['data_loader'] = None
        results['global_stats'] = None

    # Test 3: Model adapter
    try:
        results['model_adapter'] = test_model_adapter()
    except Exception as e:
        print(f"\n❌ Model adapter test failed: {e}")
        import traceback
        traceback.print_exc()
        results['model_adapter'] = False

    # Test 4: Stateful predictor
    try:
        results['stateful_predictor'] = test_stateful_predictor()
    except Exception as e:
        print(f"\n❌ Stateful predictor test failed: {e}")
        import traceback
        traceback.print_exc()
        results['stateful_predictor'] = False

    # Summary
    print("\n" + "=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)
    for test_name, result in results.items():
        if result is None:
            status = "⏭️  SKIPPED"
        elif result:
            status = "✅ PASSED"
        else:
            status = "❌ FAILED"
        print(f"{status}: {test_name}")

    all_passed = all(r in [True, None] for r in results.values())
    if all_passed:
        print("\n🎉 All tests passed!")
        return 0
    else:
        print("\n⚠️  Some tests failed. Please check the output above.")
        return 1


if __name__ == '__main__':
    sys.exit(main())

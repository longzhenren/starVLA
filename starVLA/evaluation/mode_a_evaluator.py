# Copyright 2026 UAV-VLA Amur@BUAA-ColaLAB
# Mode A Evaluator: Camera-based evaluation without PX4

"""
Mode A Evaluator
================

Evaluates model performance using camera-based data collection.
Does not require PX4 SITL or physics simulation.

Advantages:
- Fast and stable
- No PX4 dependencies
- Suitable for large-scale evaluation

Limitations:
- No physics simulation
- No velocity/acceleration feedback
- Open-loop evaluation only

Usage:
    from starVLA.evaluation import ModeAEvaluator

    evaluator = ModeAEvaluator(
        model_inference=model_inf,
        val_dataset=val_dataset,
        device="cuda:0"
    )

    results = evaluator.evaluate(num_samples=100)
"""

import torch
import numpy as np
from typing import Dict, List, Optional
from tqdm import tqdm
import logging

from .model_inference import ModelInference
from .metrics import EvaluationMetrics

logger = logging.getLogger(__name__)


class ModeAEvaluator:
    """Mode A evaluator: camera-based evaluation."""

    def __init__(
        self,
        model_inference: ModelInference,
        val_dataset,
        metrics: Optional[EvaluationMetrics] = None,
        device: str = "cuda:0",
    ):
        """
        Initialize Mode A evaluator.

        Args:
            model_inference: Model inference interface
            val_dataset: Validation dataset
            metrics: Evaluation metrics (optional)
            device: Device to run evaluation on
        """
        self.model_inference = model_inference
        self.val_dataset = val_dataset
        self.metrics = metrics or EvaluationMetrics(success_threshold=0.5)
        self.device = device

    def evaluate(
        self,
        num_samples: Optional[int] = None,
        save_predictions: bool = False,
    ) -> Dict:
        """
        Evaluate model on validation dataset.

        Args:
            num_samples: Number of samples to evaluate (None = all)
            save_predictions: If True, save predicted trajectories

        Returns:
            Dictionary of evaluation results
        """
        logger.info("Starting Mode A evaluation...")

        pred_trajs = []
        gt_trajs = []
        predictions = []

        # Iterate over validation dataset
        num_evaluated = 0
        for sample in tqdm(self.val_dataset, desc="Evaluating"):
            if num_samples and num_evaluated >= num_samples:
                break

            # Extract data
            image = sample["image"]
            instruction = sample["lang"]
            gt_action = sample["action"]  # [horizon, action_dim]
            state = sample.get("state", None)  # [1, state_dim]

            # Predict action
            pred_action = self.model_inference.predict(
                image=image,
                instruction=instruction,
                state=state,
                return_numpy=True,
            )

            # Extract position trajectories (first 3 dimensions)
            pred_traj = pred_action[:, :3]  # [horizon, 3]
            gt_traj = gt_action[:, :3]  # [horizon, 3]

            # Convert delta to absolute positions if needed
            if self.model_inference.config.state_manager.input_mode in ["PW", "PWVA"]:
                # Delta mode: accumulate deltas to get absolute positions
                pred_traj = np.cumsum(pred_traj, axis=0)
                gt_traj = np.cumsum(gt_traj, axis=0)

            pred_trajs.append(pred_traj)
            gt_trajs.append(gt_traj)

            if save_predictions:
                predictions.append({
                    "pred_action": pred_action,
                    "gt_action": gt_action,
                    "pred_traj": pred_traj,
                    "gt_traj": gt_traj,
                    "instruction": instruction,
                })

            num_evaluated += 1

        # Compute metrics
        logger.info(f"Computing metrics for {num_evaluated} samples...")
        results = self.metrics.compute_all_metrics(pred_trajs, gt_trajs)

        # Add predictions if requested
        if save_predictions:
            results["predictions"] = predictions

        logger.info(f"Mode A evaluation complete:")
        logger.info(f"  nDTW: {results['ndtw_mean']:.4f} ± {results['ndtw_std']:.4f}")
        logger.info(f"  ATE: {results['ate_mean']:.4f} ± {results['ate_std']:.4f}")
        logger.info(f"  FDE: {results['fde_mean']:.4f} ± {results['fde_std']:.4f}")
        logger.info(f"  Success Rate: {results['success_rate']:.2%}")

        return results

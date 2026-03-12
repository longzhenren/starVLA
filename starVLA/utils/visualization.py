# Copyright 2026 UAV-VLA Amur@BUAA-ColaLAB
# Trajectory Visualization for WandB and Local Plots

"""
Trajectory visualization utilities for UAV-VLA training.

Provides:
- 3D trajectory plots for WandB logging
- Prediction vs ground truth comparison
- Error heatmaps
- Training curve visualization
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from typing import Dict, List, Optional, Tuple, Union
import io
from PIL import Image
import logging

logger = logging.getLogger(__name__)

# Check if wandb is available
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


def plot_trajectory_3d(
    pred: np.ndarray,
    target: np.ndarray,
    title: str = "Trajectory Comparison",
    figsize: Tuple[int, int] = (10, 8),
    position_indices: Tuple[int, int] = (0, 3),
) -> plt.Figure:
    """
    Create 3D trajectory comparison plot.

    Args:
        pred: Predicted trajectory [T, D] or [B, T, D]
        target: Ground truth trajectory [T, D] or [B, T, D]
        title: Plot title
        figsize: Figure size
        position_indices: (start, end) indices for position in state vector

    Returns:
        matplotlib Figure
    """
    # Handle batch dimension
    if pred.ndim == 3:
        pred = pred[0]
        target = target[0]

    start, end = position_indices
    pred_pos = pred[:, start:end]
    target_pos = target[:, start:end]

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')

    # Plot ground truth
    ax.plot(
        target_pos[:, 0], target_pos[:, 1], target_pos[:, 2],
        'b-', linewidth=2, label='Ground Truth', alpha=0.8
    )
    ax.scatter(
        target_pos[0, 0], target_pos[0, 1], target_pos[0, 2],
        c='blue', s=100, marker='o', label='GT Start'
    )
    ax.scatter(
        target_pos[-1, 0], target_pos[-1, 1], target_pos[-1, 2],
        c='blue', s=100, marker='s', label='GT End'
    )

    # Plot prediction
    ax.plot(
        pred_pos[:, 0], pred_pos[:, 1], pred_pos[:, 2],
        'r--', linewidth=2, label='Prediction', alpha=0.8
    )
    ax.scatter(
        pred_pos[0, 0], pred_pos[0, 1], pred_pos[0, 2],
        c='red', s=100, marker='o'
    )
    ax.scatter(
        pred_pos[-1, 0], pred_pos[-1, 1], pred_pos[-1, 2],
        c='red', s=100, marker='s'
    )

    # Labels and legend
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title(title)
    ax.legend(loc='upper left')

    # Equal aspect ratio
    max_range = np.array([
        target_pos[:, 0].max() - target_pos[:, 0].min(),
        target_pos[:, 1].max() - target_pos[:, 1].min(),
        target_pos[:, 2].max() - target_pos[:, 2].min(),
    ]).max() / 2.0

    mid_x = (target_pos[:, 0].max() + target_pos[:, 0].min()) / 2
    mid_y = (target_pos[:, 1].max() + target_pos[:, 1].min()) / 2
    mid_z = (target_pos[:, 2].max() + target_pos[:, 2].min()) / 2

    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)

    plt.tight_layout()
    return fig


def plot_trajectory_2d(
    pred: np.ndarray,
    target: np.ndarray,
    title: str = "Trajectory Comparison (Top View)",
    figsize: Tuple[int, int] = (10, 8),
    position_indices: Tuple[int, int] = (0, 3),
) -> plt.Figure:
    """
    Create 2D trajectory comparison plot (XY top view).

    Args:
        pred: Predicted trajectory [T, D]
        target: Ground truth trajectory [T, D]
        title: Plot title
        figsize: Figure size
        position_indices: (start, end) indices for position

    Returns:
        matplotlib Figure
    """
    if pred.ndim == 3:
        pred = pred[0]
        target = target[0]

    start, end = position_indices
    pred_pos = pred[:, start:end]
    target_pos = target[:, start:end]

    fig, axes = plt.subplots(1, 3, figsize=figsize)

    # XY view
    ax = axes[0]
    ax.plot(target_pos[:, 0], target_pos[:, 1], 'b-', linewidth=2, label='Ground Truth')
    ax.plot(pred_pos[:, 0], pred_pos[:, 1], 'r--', linewidth=2, label='Prediction')
    ax.scatter(target_pos[0, 0], target_pos[0, 1], c='green', s=100, marker='o', zorder=5, label='Start')
    ax.scatter(target_pos[-1, 0], target_pos[-1, 1], c='purple', s=100, marker='s', zorder=5, label='End')
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_title('XY View (Top)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.axis('equal')

    # XZ view
    ax = axes[1]
    ax.plot(target_pos[:, 0], target_pos[:, 2], 'b-', linewidth=2, label='Ground Truth')
    ax.plot(pred_pos[:, 0], pred_pos[:, 2], 'r--', linewidth=2, label='Prediction')
    ax.scatter(target_pos[0, 0], target_pos[0, 2], c='green', s=100, marker='o', zorder=5)
    ax.scatter(target_pos[-1, 0], target_pos[-1, 2], c='purple', s=100, marker='s', zorder=5)
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Z (m)')
    ax.set_title('XZ View (Side)')
    ax.grid(True, alpha=0.3)

    # YZ view
    ax = axes[2]
    ax.plot(target_pos[:, 1], target_pos[:, 2], 'b-', linewidth=2, label='Ground Truth')
    ax.plot(pred_pos[:, 1], pred_pos[:, 2], 'r--', linewidth=2, label='Prediction')
    ax.scatter(target_pos[0, 1], target_pos[0, 2], c='green', s=100, marker='o', zorder=5)
    ax.scatter(target_pos[-1, 1], target_pos[-1, 2], c='purple', s=100, marker='s', zorder=5)
    ax.set_xlabel('Y (m)')
    ax.set_ylabel('Z (m)')
    ax.set_title('YZ View (Front)')
    ax.grid(True, alpha=0.3)

    plt.suptitle(title)
    plt.tight_layout()
    return fig


def plot_error_over_horizon(
    pred: np.ndarray,
    target: np.ndarray,
    title: str = "Position Error Over Horizon",
    figsize: Tuple[int, int] = (10, 6),
    position_indices: Tuple[int, int] = (0, 3),
) -> plt.Figure:
    """
    Plot position error over prediction horizon.

    Args:
        pred: Predicted trajectory [B, T, D] or [T, D]
        target: Ground truth trajectory [B, T, D] or [T, D]
        title: Plot title
        figsize: Figure size
        position_indices: (start, end) indices for position

    Returns:
        matplotlib Figure
    """
    if pred.ndim == 2:
        pred = pred[np.newaxis, ...]
        target = target[np.newaxis, ...]

    start, end = position_indices
    pred_pos = pred[..., start:end]
    target_pos = target[..., start:end]

    # Compute per-step errors
    errors = np.sqrt(np.sum((pred_pos - target_pos) ** 2, axis=-1))  # [B, T]
    mean_errors = np.mean(errors, axis=0)  # [T]
    std_errors = np.std(errors, axis=0)  # [T]

    horizon = len(mean_errors)
    steps = np.arange(1, horizon + 1)

    fig, ax = plt.subplots(figsize=figsize)

    ax.plot(steps, mean_errors, 'b-', linewidth=2, label='Mean Error')
    ax.fill_between(
        steps,
        mean_errors - std_errors,
        mean_errors + std_errors,
        alpha=0.3,
        label='±1 Std'
    )

    ax.set_xlabel('Prediction Step')
    ax.set_ylabel('Position Error (m)')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


def plot_component_errors(
    pred: np.ndarray,
    target: np.ndarray,
    output_mode: str = "PWVA",
    title: str = "Per-Component RMSE",
    figsize: Tuple[int, int] = (12, 6),
) -> plt.Figure:
    """
    Plot per-component RMSE (position, attitude, velocity, acceleration).

    Args:
        pred: Predicted trajectory [B, T, D]
        target: Ground truth trajectory [B, T, D]
        output_mode: Output mode (PW, PWVA)
        title: Plot title
        figsize: Figure size

    Returns:
        matplotlib Figure
    """
    if pred.ndim == 2:
        pred = pred[np.newaxis, ...]
        target = target[np.newaxis, ...]

    components = []
    offset = 0

    if "P" in output_mode:
        components.append(("Position (m)", (offset, offset + 3)))
        offset += 3
    if "W" in output_mode:
        components.append(("Attitude (rad)", (offset, offset + 3)))
        offset += 3
    if "V" in output_mode:
        components.append(("Velocity (m/s)", (offset, offset + 3)))
        offset += 3
    if "A" in output_mode:
        components.append(("Acceleration (m/s²)", (offset, offset + 3)))
        offset += 3

    fig, axes = plt.subplots(1, len(components), figsize=figsize)
    if len(components) == 1:
        axes = [axes]

    for ax, (name, (start, end)) in zip(axes, components):
        pred_comp = pred[..., start:end]
        target_comp = target[..., start:end]

        # Per-axis RMSE over horizon
        rmse_x = np.sqrt(np.mean((pred_comp[..., 0] - target_comp[..., 0]) ** 2, axis=0))
        rmse_y = np.sqrt(np.mean((pred_comp[..., 1] - target_comp[..., 1]) ** 2, axis=0))
        rmse_z = np.sqrt(np.mean((pred_comp[..., 2] - target_comp[..., 2]) ** 2, axis=0))

        steps = np.arange(1, len(rmse_x) + 1)

        ax.plot(steps, rmse_x, 'r-', linewidth=2, label='X')
        ax.plot(steps, rmse_y, 'g-', linewidth=2, label='Y')
        ax.plot(steps, rmse_z, 'b-', linewidth=2, label='Z')

        ax.set_xlabel('Prediction Step')
        ax.set_ylabel(f'RMSE')
        ax.set_title(name)
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.suptitle(title)
    plt.tight_layout()
    return fig


def plot_metrics_summary(
    metrics: Dict[str, float],
    title: str = "Evaluation Metrics",
    figsize: Tuple[int, int] = (10, 6),
) -> plt.Figure:
    """
    Create bar chart of evaluation metrics.

    Args:
        metrics: Dictionary of metric names and values
        title: Plot title
        figsize: Figure size

    Returns:
        matplotlib Figure
    """
    # Filter and organize metrics
    metric_names = []
    metric_values = []

    for name, value in sorted(metrics.items()):
        if isinstance(value, (int, float)) and not np.isnan(value):
            # Clean up name
            display_name = name.replace("eval/", "").replace("_mean", "").upper()
            metric_names.append(display_name)
            metric_values.append(value)

    fig, ax = plt.subplots(figsize=figsize)

    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(metric_names)))
    bars = ax.bar(metric_names, metric_values, color=colors)

    # Add value labels
    for bar, value in zip(bars, metric_values):
        height = bar.get_height()
        ax.annotate(
            f'{value:.4f}',
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha='center', va='bottom',
            fontsize=10,
        )

    ax.set_ylabel('Value')
    ax.set_title(title)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    return fig


def fig_to_image(fig: plt.Figure) -> Image.Image:
    """Convert matplotlib figure to PIL Image."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    buf.seek(0)
    image = Image.open(buf).copy()
    buf.close()
    plt.close(fig)
    return image


def fig_to_wandb(fig: plt.Figure) -> "wandb.Image":
    """Convert matplotlib figure to WandB Image."""
    if not WANDB_AVAILABLE:
        raise RuntimeError("WandB not available")
    image = fig_to_image(fig)
    return wandb.Image(image)


class TrajectoryVisualizer:
    """
    Trajectory visualization manager for training.

    Handles periodic visualization and WandB logging.
    """

    def __init__(
        self,
        output_mode: str = "PWVA",
        log_interval: int = 100,
        num_samples: int = 4,
        save_local: bool = False,
        local_dir: str = "visualizations",
    ):
        """
        Initialize visualizer.

        Args:
            output_mode: Output mode (PW, PWVA)
            log_interval: Steps between visualizations
            num_samples: Number of samples to visualize
            save_local: Save figures locally
            local_dir: Directory for local saves
        """
        self.output_mode = output_mode
        self.log_interval = log_interval
        self.num_samples = num_samples
        self.save_local = save_local
        self.local_dir = local_dir

        # Determine position indices
        self.position_indices = (0, 3) if "P" in output_mode else None

        if save_local:
            import os
            os.makedirs(local_dir, exist_ok=True)

    def visualize_batch(
        self,
        pred: np.ndarray,
        target: np.ndarray,
        step: int,
        metrics: Optional[Dict[str, float]] = None,
    ) -> Dict[str, "wandb.Image"]:
        """
        Create visualizations for a batch.

        Args:
            pred: Predicted trajectories [B, T, D]
            target: Ground truth trajectories [B, T, D]
            step: Current training step
            metrics: Optional metrics dictionary

        Returns:
            Dictionary of WandB images
        """
        images = {}

        if self.position_indices is None:
            return images

        # Sample trajectories
        num_vis = min(self.num_samples, pred.shape[0])

        for i in range(num_vis):
            # 3D trajectory
            fig = plot_trajectory_3d(
                pred[i], target[i],
                title=f"Trajectory {i+1} (Step {step})",
                position_indices=self.position_indices,
            )
            images[f"trajectory_3d_{i}"] = fig_to_wandb(fig)

            if self.save_local:
                fig.savefig(f"{self.local_dir}/traj3d_step{step}_{i}.png")
            plt.close(fig)

        # 2D multi-view for first sample
        fig = plot_trajectory_2d(
            pred[0], target[0],
            title=f"Trajectory Views (Step {step})",
            position_indices=self.position_indices,
        )
        images["trajectory_2d"] = fig_to_wandb(fig)
        if self.save_local:
            fig.savefig(f"{self.local_dir}/traj2d_step{step}.png")
        plt.close(fig)

        # Error over horizon
        fig = plot_error_over_horizon(
            pred, target,
            title=f"Position Error (Step {step})",
            position_indices=self.position_indices,
        )
        images["error_horizon"] = fig_to_wandb(fig)
        if self.save_local:
            fig.savefig(f"{self.local_dir}/error_step{step}.png")
        plt.close(fig)

        # Component errors
        fig = plot_component_errors(
            pred, target,
            output_mode=self.output_mode,
            title=f"Component RMSE (Step {step})",
        )
        images["component_errors"] = fig_to_wandb(fig)
        if self.save_local:
            fig.savefig(f"{self.local_dir}/components_step{step}.png")
        plt.close(fig)

        # Metrics summary
        if metrics:
            fig = plot_metrics_summary(
                metrics,
                title=f"Metrics (Step {step})",
            )
            images["metrics_summary"] = fig_to_wandb(fig)
            if self.save_local:
                fig.savefig(f"{self.local_dir}/metrics_step{step}.png")
            plt.close(fig)

        return images

    def log_to_wandb(
        self,
        pred: np.ndarray,
        target: np.ndarray,
        step: int,
        metrics: Optional[Dict[str, float]] = None,
    ):
        """
        Log visualizations to WandB.

        Args:
            pred: Predicted trajectories
            target: Ground truth trajectories
            step: Current training step
            metrics: Optional metrics
        """
        if not WANDB_AVAILABLE:
            logger.warning("WandB not available, skipping visualization")
            return

        images = self.visualize_batch(pred, target, step, metrics)

        # Log to WandB
        wandb.log({f"vis/{k}": v for k, v in images.items()}, step=step)

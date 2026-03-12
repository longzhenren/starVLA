# Copyright 2026 UAV-VLA Amur@BUAA-ColaLAB
# Model Adapter for History Actions Support

"""
Model adapter to support history actions input for QwenGR00T and QwenOFT.

This adapter wraps the original model and adds support for:
- history_actions input [B, K, action_dim]
- action_mask for padded actions [B, H]
- Backward compatibility with original interface

Usage:
    model = Qwen_GR00T(config)
    model = HistoryActionsModelAdapter(model, config)

    # Training
    loss = model(
        batch_images=images,
        instructions=instructions,
        actions=actions,
        action_mask=action_mask,  # NEW
        state=state,
        history_actions=history_actions,  # NEW
    )

    # Inference
    predictions = model.predict(
        images=images,
        instructions=instructions,
        states=states,
        history_actions=history_actions,  # NEW
    )
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Optional, Tuple, Dict


class HistoryActionsModelAdapter(nn.Module):
    """
    Adapter to add history actions support to existing VLA models.

    This adapter:
    1. Concatenates history_actions with state to form extended state
    2. Handles action_mask for masked loss computation
    3. Maintains backward compatibility with original interface
    """

    def __init__(
        self,
        base_model: nn.Module,
        history_window: int = 4,
        use_history_projection: bool = False,
        projection_dim: Optional[int] = None,
    ):
        """
        Args:
            base_model: Original VLA model (QwenGR00T or QwenOFT)
            history_window: History window size K
            use_history_projection: If True, project history actions before concatenation
            projection_dim: Projection dimension (if use_history_projection=True)
        """
        super().__init__()
        self.base_model = base_model
        self.history_window = history_window
        self.use_history_projection = use_history_projection

        # Optional: Project history actions to a different dimension
        if use_history_projection and projection_dim is not None:
            # This will be initialized when we know action_dim
            self.history_projection = None
            self.projection_dim = projection_dim
        else:
            self.history_projection = None

    def _process_history_actions(
        self,
        history_actions: torch.Tensor,
        state: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Process history actions and optionally concatenate with state.

        Args:
            history_actions: [B, K, action_dim]
            state: [B, 1, state_dim] or None

        Returns:
            processed_state: [B, 1, state_dim + K*action_dim] or [B, 1, K*action_dim]
        """
        B, K, action_dim = history_actions.shape

        # Initialize projection layer if needed
        if self.use_history_projection and self.history_projection is None:
            self.history_projection = nn.Linear(
                K * action_dim,
                self.projection_dim
            ).to(history_actions.device)

        # Flatten history actions [B, K, action_dim] -> [B, K*action_dim]
        history_flat = history_actions.reshape(B, -1)

        # Optional projection
        if self.history_projection is not None:
            history_flat = self.history_projection(history_flat)

        # Concatenate with state if provided
        if state is not None:
            # state: [B, 1, state_dim] -> [B, state_dim]
            state_flat = state.squeeze(1)
            # Concatenate: [B, state_dim + K*action_dim]
            combined = torch.cat([state_flat, history_flat], dim=-1)
        else:
            combined = history_flat

        # Reshape to [B, 1, D]
        combined = combined.unsqueeze(1)

        return combined

    def forward(
        self,
        batch_images: List[List],
        instructions: List[str],
        actions: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
        state: Optional[torch.Tensor] = None,
        history_actions: Optional[torch.Tensor] = None,
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass with history actions support.

        Args:
            batch_images: [B, [PIL Images]]
            instructions: [B, str]
            actions: [B, H, action_dim]
            action_mask: [B, H] - 1=valid, 0=padding (optional)
            state: [B, 1, state_dim] (optional)
            history_actions: [B, K, action_dim] (optional)

        Returns:
            Dict with 'action_loss' and optionally 'masked_action_loss'
        """
        # Process history actions if provided
        if history_actions is not None:
            processed_state = self._process_history_actions(history_actions, state)
        else:
            processed_state = state

        # Call base model
        if hasattr(self.base_model, 'forward'):
            output = self.base_model(
                batch_images=batch_images,
                instructions=instructions,
                actions=actions,
                state=processed_state,
                **kwargs
            )
        else:
            raise AttributeError("Base model must have forward() method")

        # If action_mask is provided, compute masked loss
        if action_mask is not None and 'action_loss' in output:
            # Get predictions from base model (if available)
            # This requires base model to return predictions
            if 'predictions' in output:
                predictions = output['predictions']  # [B, H, action_dim]

                # Compute per-timestep loss
                per_step_loss = torch.nn.functional.mse_loss(
                    predictions, actions, reduction='none'
                )  # [B, H, action_dim]

                # Average over action_dim
                per_step_loss = per_step_loss.mean(dim=-1)  # [B, H]

                # Apply mask
                masked_loss = (per_step_loss * action_mask).sum() / (action_mask.sum() + 1e-8)

                output['masked_action_loss'] = masked_loss
                output['original_action_loss'] = output['action_loss']
                output['action_loss'] = masked_loss  # Replace with masked loss

        return output

    def predict(
        self,
        images: List,
        instructions: List[str],
        states: Optional[torch.Tensor] = None,
        history_actions: Optional[torch.Tensor] = None,
        **kwargs
    ) -> torch.Tensor:
        """
        Predict actions with history actions support.

        Args:
            images: List of PIL Images or [B, [PIL Images]]
            instructions: [B, str]
            states: [B, 1, state_dim] (optional)
            history_actions: [B, K, action_dim] (optional)

        Returns:
            predictions: [B, H, action_dim]
        """
        # Process history actions if provided
        if history_actions is not None:
            processed_states = self._process_history_actions(history_actions, states)
        else:
            processed_states = states

        # Call base model predict
        if hasattr(self.base_model, 'predict_action'):
            predictions = self.base_model.predict_action(
                batch_images=images if isinstance(images[0], list) else [images],
                instructions=instructions,
                state=processed_states,
                **kwargs
            )
        elif hasattr(self.base_model, 'predict'):
            predictions = self.base_model.predict(
                images=images,
                instructions=instructions,
                states=processed_states,
                **kwargs
            )
        else:
            raise AttributeError("Base model must have predict_action() or predict() method")

        return predictions

    def __getattr__(self, name):
        """Forward attribute access to base model."""
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.base_model, name)


def wrap_model_with_history_support(
    model: nn.Module,
    history_window: int = 4,
    use_history_projection: bool = False,
    projection_dim: Optional[int] = None,
) -> HistoryActionsModelAdapter:
    """
    Wrap a VLA model with history actions support.

    Args:
        model: Original VLA model
        history_window: History window size K
        use_history_projection: If True, project history actions
        projection_dim: Projection dimension

    Returns:
        Wrapped model with history actions support
    """
    return HistoryActionsModelAdapter(
        base_model=model,
        history_window=history_window,
        use_history_projection=use_history_projection,
        projection_dim=projection_dim,
    )

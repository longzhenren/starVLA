# Copyright 2026 UAV-VLA Amur@BUAA-ColaLAB
# Stateful Predictor with History Buffer and Temporal Integration

"""
Stateful Predictor for UAV-VLA with temporal integration.

Key features:
- History buffer: Maintains past K actions for model input
- Temporal integration: Weighted averaging of overlapping predictions
- Smooth trajectory: Reduces jitter and improves flight stability

Architecture:
    t-K  ...  t-1  |  t  |  t+1  ...  t+H
    <-history->    curr  <--future-->

At each timestep t:
1. Input: state[t], history_actions[t-K:t] -> Predict: actions[t+1:t+H+1]
2. Store prediction in temporal buffer
3. For action at t+1, average all predictions that cover t+1
4. Execute averaged action at t+1
5. Update history buffer with executed action
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from collections import deque
from dataclasses import dataclass


@dataclass
class TemporalIntegrationConfig:
    """Configuration for temporal integration."""
    horizon: int = 16  # Prediction horizon H
    history_window: int = 4  # History window K

    # Temporal integration weights
    # Options: 'uniform', 'linear_decay', 'exponential_decay'
    weight_mode: str = 'linear_decay'

    # For exponential decay: weight = exp(-decay_rate * distance)
    # where distance is how far the prediction is from current timestep
    decay_rate: float = 0.3


class StatefulPredictor:
    """
    Stateful predictor with history buffer and temporal integration.

    Usage:
        predictor = StatefulPredictor(config, model, global_stats)

        # Initialize with K zero actions
        predictor.reset()

        # At each timestep
        action = predictor.predict_and_integrate(state, image, instruction)
        predictor.update_history(action)
    """

    def __init__(
        self,
        config: TemporalIntegrationConfig,
        model,  # VLA model
        global_stats=None,  # GlobalNormalizationStats
        device='cuda'
    ):
        self.config = config
        self.model = model
        self.global_stats = global_stats
        self.device = device

        # History buffer: stores past K executed actions
        self.history_buffer = deque(maxlen=config.history_window)

        # Temporal buffer: stores future predictions
        # Structure: {timestep: [(action, weight), ...]}
        self.temporal_buffer = {}

        # Current timestep counter
        self.current_timestep = 0

        # Action dimension (inferred from first prediction)
        self.action_dim = None

    def reset(self, initial_action: Optional[np.ndarray] = None):
        """
        Reset predictor state.

        Args:
            initial_action: Initial action to fill history buffer [action_dim]
                          If None, use zeros
        """
        self.history_buffer.clear()
        self.temporal_buffer.clear()
        self.current_timestep = 0

        # Fill history buffer with initial action or zeros
        if initial_action is not None:
            self.action_dim = initial_action.shape[0]
            for _ in range(self.config.history_window):
                self.history_buffer.append(initial_action.copy())
        else:
            # Will be filled with zeros on first prediction
            pass

    def _get_temporal_weights(self, distance: int) -> float:
        """
        Get temporal integration weight based on distance.

        Args:
            distance: How many steps ahead the prediction was made
                     (0 = predicted at current step, 1 = predicted 1 step ago, etc.)

        Returns:
            Weight value (higher = more important)
        """
        if self.config.weight_mode == 'uniform':
            return 1.0
        elif self.config.weight_mode == 'linear_decay':
            # Linear decay: weight = 1 - distance / H
            return max(0.0, 1.0 - distance / self.config.horizon)
        elif self.config.weight_mode == 'exponential_decay':
            # Exponential decay: weight = exp(-decay_rate * distance)
            return np.exp(-self.config.decay_rate * distance)
        else:
            return 1.0

    def _integrate_predictions(self, timestep: int) -> np.ndarray:
        """
        Integrate all predictions for a given timestep using weighted average.

        Args:
            timestep: Target timestep to integrate

        Returns:
            Integrated action [action_dim]
        """
        if timestep not in self.temporal_buffer:
            # No predictions available, return last action from history
            if len(self.history_buffer) > 0:
                return self.history_buffer[-1].copy()
            else:
                # Fallback: return zeros
                return np.zeros(self.action_dim, dtype=np.float32)

        predictions = self.temporal_buffer[timestep]

        if len(predictions) == 0:
            # No predictions, return last action
            return self.history_buffer[-1].copy()

        # Weighted average
        weighted_sum = np.zeros(self.action_dim, dtype=np.float32)
        weight_sum = 0.0

        for action, weight in predictions:
            weighted_sum += action * weight
            weight_sum += weight

        if weight_sum > 0:
            integrated_action = weighted_sum / weight_sum
        else:
            integrated_action = predictions[0][0]  # Fallback to first prediction

        return integrated_action

    def _store_predictions(self, predictions: np.ndarray, prediction_timestep: int):
        """
        Store predictions in temporal buffer.

        Args:
            predictions: Predicted actions [H, action_dim]
            prediction_timestep: Timestep when prediction was made
        """
        H = predictions.shape[0]

        for i in range(H):
            future_timestep = prediction_timestep + i + 1
            distance = i  # How far ahead this prediction is
            weight = self._get_temporal_weights(distance)

            if future_timestep not in self.temporal_buffer:
                self.temporal_buffer[future_timestep] = []

            self.temporal_buffer[future_timestep].append((predictions[i].copy(), weight))

    def _cleanup_temporal_buffer(self):
        """Remove past predictions from temporal buffer to save memory."""
        # Keep only future predictions (timestep > current_timestep)
        past_timesteps = [t for t in self.temporal_buffer.keys() if t <= self.current_timestep]
        for t in past_timesteps:
            del self.temporal_buffer[t]

    def predict_and_integrate(
        self,
        state: np.ndarray,
        image,  # PIL Image or list of PIL Images
        instruction: str,
        return_raw_prediction: bool = False
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Predict future actions and integrate with temporal buffer.

        Args:
            state: Current state [1, state_dim]
            image: Current image (PIL Image or list)
            instruction: Natural language instruction
            return_raw_prediction: If True, also return raw model prediction

        Returns:
            integrated_action: Action to execute at next timestep [action_dim]
            raw_prediction: Raw model prediction [H, action_dim] (if return_raw_prediction=True)
        """
        import torch

        # Initialize history buffer with zeros if empty
        if len(self.history_buffer) == 0:
            # Infer action_dim from state_dim (assuming same dimension)
            if self.action_dim is None:
                self.action_dim = state.shape[-1]

            for _ in range(self.config.history_window):
                self.history_buffer.append(np.zeros(self.action_dim, dtype=np.float32))

        # Prepare history actions [K, action_dim]
        history_actions = np.array(list(self.history_buffer), dtype=np.float32)

        # Prepare model input
        if not isinstance(image, list):
            image = [image]

        # Create sample dict (similar to training data format)
        sample = {
            'image': image,
            'lang': instruction,
            'state': state,
            'history_actions': history_actions,
        }

        # Model inference
        self.model.eval()
        with torch.no_grad():
            # Convert to tensors
            state_tensor = torch.from_numpy(state).float().to(self.device)
            history_tensor = torch.from_numpy(history_actions).float().to(self.device)

            # Call model (assuming model.predict method exists)
            # This needs to be implemented in the model
            if hasattr(self.model, 'predict'):
                predictions = self.model.predict(
                    images=[image],
                    instructions=[instruction],
                    states=state_tensor.unsqueeze(0),
                    history_actions=history_tensor.unsqueeze(0)
                )
                predictions = predictions[0].cpu().numpy()  # [H, action_dim]
            else:
                # Fallback: use forward method
                # This is a placeholder - actual implementation depends on model interface
                raise NotImplementedError("Model must implement predict() method for inference")

        # Store predictions in temporal buffer
        self._store_predictions(predictions, self.current_timestep)

        # Integrate predictions for next timestep
        next_timestep = self.current_timestep + 1
        integrated_action = self._integrate_predictions(next_timestep)

        # Cleanup old predictions
        self._cleanup_temporal_buffer()

        if return_raw_prediction:
            return integrated_action, predictions
        else:
            return integrated_action, None

    def update_history(self, executed_action: np.ndarray):
        """
        Update history buffer with executed action.

        Args:
            executed_action: Action that was executed [action_dim]
        """
        self.history_buffer.append(executed_action.copy())
        self.current_timestep += 1

    def get_state_dict(self) -> Dict:
        """
        Get predictor state for saving/loading.

        Returns:
            State dictionary
        """
        return {
            'history_buffer': list(self.history_buffer),
            'temporal_buffer': {
                k: [(a.tolist(), w) for a, w in v]
                for k, v in self.temporal_buffer.items()
            },
            'current_timestep': self.current_timestep,
            'action_dim': self.action_dim,
        }

    def load_state_dict(self, state_dict: Dict):
        """
        Load predictor state.

        Args:
            state_dict: State dictionary from get_state_dict()
        """
        self.history_buffer = deque(
            [np.array(a, dtype=np.float32) for a in state_dict['history_buffer']],
            maxlen=self.config.history_window
        )
        self.temporal_buffer = {
            int(k): [(np.array(a, dtype=np.float32), w) for a, w in v]
            for k, v in state_dict['temporal_buffer'].items()
        }
        self.current_timestep = state_dict['current_timestep']
        self.action_dim = state_dict['action_dim']


class StatefulPredictorSimple:
    """
    Simplified stateful predictor without temporal integration.

    This version only maintains history buffer and uses the first predicted action.
    Useful for baseline comparison.
    """

    def __init__(self, history_window: int, model, device='cuda'):
        self.history_window = history_window
        self.model = model
        self.device = device
        self.history_buffer = deque(maxlen=history_window)
        self.action_dim = None

    def reset(self, initial_action: Optional[np.ndarray] = None):
        """Reset history buffer."""
        self.history_buffer.clear()
        if initial_action is not None:
            self.action_dim = initial_action.shape[0]
            for _ in range(self.history_window):
                self.history_buffer.append(initial_action.copy())

    def predict(self, state: np.ndarray, image, instruction: str) -> np.ndarray:
        """
        Predict next action (without temporal integration).

        Returns:
            action: Next action [action_dim]
        """
        import torch

        # Initialize history buffer if empty
        if len(self.history_buffer) == 0:
            if self.action_dim is None:
                self.action_dim = state.shape[-1]
            for _ in range(self.history_window):
                self.history_buffer.append(np.zeros(self.action_dim, dtype=np.float32))

        # Prepare history actions
        history_actions = np.array(list(self.history_buffer), dtype=np.float32)

        # Model inference
        self.model.eval()
        with torch.no_grad():
            state_tensor = torch.from_numpy(state).float().to(self.device)
            history_tensor = torch.from_numpy(history_actions).float().to(self.device)

            if hasattr(self.model, 'predict'):
                predictions = self.model.predict(
                    images=[image] if not isinstance(image, list) else image,
                    instructions=[instruction],
                    states=state_tensor.unsqueeze(0),
                    history_actions=history_tensor.unsqueeze(0)
                )
                action = predictions[0, 0].cpu().numpy()  # Use first predicted action
            else:
                raise NotImplementedError("Model must implement predict() method")

        return action

    def update_history(self, executed_action: np.ndarray):
        """Update history buffer."""
        self.history_buffer.append(executed_action.copy())

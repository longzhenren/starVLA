# Copyright 2026 UAV-VLA Embodied AI Laboratory
# StateManager: P/V/A state composition and management for UAV control

"""
StateManager: Manages Position/Velocity/Acceleration state composition.

Supports dynamic state assembly based on input_mode configuration:
- P: Position only [x, y, z]
- V: Velocity only [vx, vy, vz]
- A: Acceleration only [ax, ay, az]
- PV: Position + Velocity [x, y, z, vx, vy, vz]
- VA: Velocity + Acceleration [vx, vy, vz, ax, ay, az]
- PVA: Position + Velocity + Acceleration [x, y, z, vx, vy, vz, ax, ay, az]

All states are in LOCAL FRAME (relative to trajectory origin).
"""

from typing import Dict, List, Optional, Tuple, Literal
from dataclasses import dataclass, field
import numpy as np
import torch


# Column name mappings from UAV CSV data
STATE_COLUMNS = {
    # Observation (current state)
    "position": ["obs_pos_x", "obs_pos_y", "obs_pos_z"],
    "velocity": ["obs_linvel_x", "obs_linvel_y", "obs_linvel_z"],
    "acceleration": ["obs_linacc_x", "obs_linacc_y", "obs_linacc_z"],
    "orientation_quat": ["obs_att_w", "obs_att_x", "obs_att_y", "obs_att_z"],
    "orientation_euler": ["obs_roll", "obs_pitch", "obs_yaw"],
    "angular_velocity": ["obs_angvel_x", "obs_angvel_y", "obs_angvel_z"],
}

ACTION_COLUMNS = {
    # Action = future observation states (NOT cmd_* columns)
    # Actions are composed from future obs_* data at horizon steps
    "position": ["obs_pos_x", "obs_pos_y", "obs_pos_z"],
    "velocity": ["obs_linvel_x", "obs_linvel_y", "obs_linvel_z"],
    "acceleration": ["obs_linacc_x", "obs_linacc_y", "obs_linacc_z"],
    "orientation_euler": ["obs_roll", "obs_pitch", "obs_yaw"],
    "angular_velocity": ["obs_angvel_x", "obs_angvel_y", "obs_angvel_z"],
}

# Supported input/output modes
SUPPORTED_MODES = ["P", "V", "A", "PV", "VA", "PVA"]

# Dimension mappings
MODE_DIMS = {
    "P": 3,
    "V": 3,
    "A": 3,
    "PV": 6,
    "VA": 6,
    "PVA": 9,
}


@dataclass
class StateManagerConfig:
    """Configuration for StateManager."""
    input_mode: str = "PVA"  # State input mode
    output_mode: str = "PVA"  # Action output mode
    include_yaw: bool = False  # Whether to include relative yaw
    dt: float = 0.2  # Time step (5Hz default)
    normalize: bool = True  # Whether to normalize states
    normalize_mode: str = "minmax"  # Normalization mode: minmax, zscore, none

    # Normalization bounds (will be computed from data if not provided)
    pos_bounds: Optional[Tuple[float, float]] = None  # (min, max) for position
    vel_bounds: Optional[Tuple[float, float]] = None  # (min, max) for velocity
    acc_bounds: Optional[Tuple[float, float]] = None  # (min, max) for acceleration
    yaw_bounds: Tuple[float, float] = (-np.pi, np.pi)  # Yaw is always in [-pi, pi]


class StateManager:
    """
    Manages P/V/A state composition for UAV control.

    Key responsibilities:
    1. Compose state vectors from raw observation columns
    2. Compose action vectors from raw command columns
    3. Support dynamic mode switching (P, PV, PVA, etc.)
    4. Handle normalization/denormalization
    5. Validate physical consistency

    All states/actions are expected to be in LOCAL FRAME.
    Use LocalFrameTransformer before passing data to StateManager.
    """

    def __init__(self, config: StateManagerConfig):
        """
        Initialize StateManager.

        Args:
            config: StateManagerConfig with mode and normalization settings
        """
        self.config = config
        self._validate_modes()

        # Compute dimensions
        self.state_dim = self._compute_dim(config.input_mode, config.include_yaw)
        self.action_dim = self._compute_dim(config.output_mode, config.include_yaw)

        # Initialize normalization stats (will be set by set_statistics)
        self._stats = None

    def _validate_modes(self):
        """Validate input/output modes."""
        if self.config.input_mode not in SUPPORTED_MODES:
            raise ValueError(f"Unsupported input_mode: {self.config.input_mode}. "
                           f"Supported: {SUPPORTED_MODES}")
        if self.config.output_mode not in SUPPORTED_MODES:
            raise ValueError(f"Unsupported output_mode: {self.config.output_mode}. "
                           f"Supported: {SUPPORTED_MODES}")

    def _compute_dim(self, mode: str, include_yaw: bool = False) -> int:
        """Compute state/action dimension based on mode."""
        dim = MODE_DIMS.get(mode, 0)
        if include_yaw:
            dim += 1
        return dim

    @property
    def input_dim(self) -> int:
        """Return state input dimension."""
        return self.state_dim

    @property
    def output_dim(self) -> int:
        """Return action output dimension."""
        return self.action_dim

    def get_state_columns(self) -> List[str]:
        """Get list of required state columns based on input_mode."""
        columns = []
        mode = self.config.input_mode

        if "P" in mode:
            columns.extend(STATE_COLUMNS["position"])
        if "V" in mode:
            columns.extend(STATE_COLUMNS["velocity"])
        if "A" in mode:
            columns.extend(STATE_COLUMNS["acceleration"])
        if self.config.include_yaw:
            columns.append("obs_yaw")

        return columns

    def get_action_columns(self) -> List[str]:
        """Get list of required action columns based on output_mode.

        Note: Actions use obs_* columns (future observation states),
        NOT cmd_* columns.
        """
        columns = []
        mode = self.config.output_mode

        if "P" in mode:
            columns.extend(ACTION_COLUMNS["position"])
        if "V" in mode:
            columns.extend(ACTION_COLUMNS["velocity"])
        if "A" in mode:
            columns.extend(ACTION_COLUMNS["acceleration"])
        if self.config.include_yaw:
            columns.append("obs_yaw")

        return columns

    def compose_state(self, obs_data: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Compose state vector from observation data.

        Args:
            obs_data: Dictionary mapping column names to values.
                     Each value can be scalar or array of shape [T] for trajectory.

        Returns:
            state: np.ndarray of shape [D] or [T, D] where D = state_dim
        """
        components = []
        mode = self.config.input_mode

        # Extract position
        if "P" in mode:
            pos = np.stack([
                obs_data["obs_pos_x"],
                obs_data["obs_pos_y"],
                obs_data["obs_pos_z"]
            ], axis=-1)
            components.append(pos)

        # Extract velocity
        if "V" in mode:
            vel = np.stack([
                obs_data["obs_linvel_x"],
                obs_data["obs_linvel_y"],
                obs_data["obs_linvel_z"]
            ], axis=-1)
            components.append(vel)

        # Extract acceleration
        if "A" in mode:
            acc = np.stack([
                obs_data["obs_linacc_x"],
                obs_data["obs_linacc_y"],
                obs_data["obs_linacc_z"]
            ], axis=-1)
            components.append(acc)

        # Extract yaw if requested
        if self.config.include_yaw:
            yaw = obs_data["obs_yaw"]
            if yaw.ndim == 0:
                yaw = yaw.reshape(1)
            elif yaw.ndim == 1:
                yaw = yaw.reshape(-1, 1)
            components.append(yaw)

        # Concatenate all components
        state = np.concatenate(components, axis=-1)

        # Normalize if enabled
        if self.config.normalize and self._stats is not None:
            state = self._normalize(state, "state")

        return state.astype(np.float32)

    def compose_action(self, obs_data: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Compose action vector from future observation data.

        Actions are future observation states (NOT cmd_* columns).
        The obs_data should contain future timestep observations.

        Args:
            obs_data: Dictionary mapping column names to values.
                     Each value can be scalar or array of shape [T] for trajectory.

        Returns:
            action: np.ndarray of shape [D] or [T, D] where D = action_dim
        """
        components = []
        mode = self.config.output_mode

        # Extract position
        if "P" in mode:
            pos = np.stack([
                obs_data["obs_pos_x"],
                obs_data["obs_pos_y"],
                obs_data["obs_pos_z"]
            ], axis=-1)
            components.append(pos)

        # Extract velocity
        if "V" in mode:
            vel = np.stack([
                obs_data["obs_linvel_x"],
                obs_data["obs_linvel_y"],
                obs_data["obs_linvel_z"]
            ], axis=-1)
            components.append(vel)

        # Extract acceleration
        if "A" in mode:
            acc = np.stack([
                obs_data["obs_linacc_x"],
                obs_data["obs_linacc_y"],
                obs_data["obs_linacc_z"]
            ], axis=-1)
            components.append(acc)

        # Extract yaw if requested
        if self.config.include_yaw:
            yaw = obs_data["obs_yaw"]
            if yaw.ndim == 0:
                yaw = yaw.reshape(1)
            elif yaw.ndim == 1:
                yaw = yaw.reshape(-1, 1)
            components.append(yaw)

        # Concatenate all components
        action = np.concatenate(components, axis=-1)

        # Normalize if enabled
        if self.config.normalize and self._stats is not None:
            action = self._normalize(action, "action")

        return action.astype(np.float32)

    def set_statistics(self, stats: Dict[str, Dict[str, float]]):
        """
        Set normalization statistics.

        Args:
            stats: Dictionary with keys 'state' and 'action', each containing
                   'mean', 'std', 'min', 'max' arrays matching state/action dims
        """
        self._stats = stats

    def compute_statistics(self, trajectories: List[Dict]) -> Dict:
        """
        Compute normalization statistics from a list of trajectories.

        Args:
            trajectories: List of trajectory dictionaries with state/action data

        Returns:
            stats: Dictionary with normalization statistics
        """
        all_states = []
        all_actions = []

        for traj in trajectories:
            if "state" in traj:
                all_states.append(traj["state"])
            if "action" in traj:
                all_actions.append(traj["action"])

        stats = {}

        if all_states:
            states = np.concatenate(all_states, axis=0)
            stats["state"] = {
                "mean": np.mean(states, axis=0),
                "std": np.std(states, axis=0) + 1e-8,
                "min": np.min(states, axis=0),
                "max": np.max(states, axis=0),
            }

        if all_actions:
            actions = np.concatenate(all_actions, axis=0)
            stats["action"] = {
                "mean": np.mean(actions, axis=0),
                "std": np.std(actions, axis=0) + 1e-8,
                "min": np.min(actions, axis=0),
                "max": np.max(actions, axis=0),
            }

        self._stats = stats
        return stats

    def _normalize(self, data: np.ndarray, data_type: str) -> np.ndarray:
        """
        Normalize data using stored statistics.

        Args:
            data: Input array of shape [..., D]
            data_type: 'state' or 'action'

        Returns:
            Normalized array
        """
        if self._stats is None or data_type not in self._stats:
            return data

        s = self._stats[data_type]

        if self.config.normalize_mode == "minmax":
            # Scale to [-1, 1]
            data_range = s["max"] - s["min"]
            data_range = np.where(data_range < 1e-8, 1.0, data_range)
            normalized = 2.0 * (data - s["min"]) / data_range - 1.0
        elif self.config.normalize_mode == "zscore":
            # Z-score normalization
            normalized = (data - s["mean"]) / s["std"]
        else:
            normalized = data

        return np.clip(normalized, -10.0, 10.0)  # Clip extreme values

    def denormalize(self, data: np.ndarray, data_type: str) -> np.ndarray:
        """
        Denormalize data using stored statistics.

        Args:
            data: Normalized array of shape [..., D]
            data_type: 'state' or 'action'

        Returns:
            Denormalized array
        """
        if self._stats is None or data_type not in self._stats:
            return data

        s = self._stats[data_type]

        if self.config.normalize_mode == "minmax":
            data_range = s["max"] - s["min"]
            denormalized = (data + 1.0) / 2.0 * data_range + s["min"]
        elif self.config.normalize_mode == "zscore":
            denormalized = data * s["std"] + s["mean"]
        else:
            denormalized = data

        return denormalized

    def validate_physics_consistency(
        self,
        state_seq: np.ndarray,
        dt: Optional[float] = None
    ) -> Dict[str, float]:
        """
        Validate physical consistency of a state sequence.

        For PVA mode, checks:
        - v_{t+1} ≈ v_t + a_t * dt
        - p_{t+1} ≈ p_t + v_t * dt + 0.5 * a_t * dt^2

        Args:
            state_seq: State sequence of shape [T, D]
            dt: Time step (uses config.dt if not provided)

        Returns:
            Dictionary with consistency metrics
        """
        if dt is None:
            dt = self.config.dt

        mode = self.config.input_mode
        results = {}

        if mode == "PVA":
            # Extract P, V, A
            p = state_seq[:, 0:3]
            v = state_seq[:, 3:6]
            a = state_seq[:, 6:9]

            # Check velocity consistency: v_{t+1} = v_t + a_t * dt
            v_pred = v[:-1] + a[:-1] * dt
            v_actual = v[1:]
            v_error = np.mean(np.abs(v_pred - v_actual))
            results["velocity_consistency_error"] = float(v_error)

            # Check position consistency: p_{t+1} = p_t + v_t * dt + 0.5 * a_t * dt^2
            p_pred = p[:-1] + v[:-1] * dt + 0.5 * a[:-1] * dt**2
            p_actual = p[1:]
            p_error = np.mean(np.abs(p_pred - p_actual))
            results["position_consistency_error"] = float(p_error)

        elif mode == "PV":
            p = state_seq[:, 0:3]
            v = state_seq[:, 3:6]

            # Check position consistency: p_{t+1} = p_t + v_t * dt
            p_pred = p[:-1] + v[:-1] * dt
            p_actual = p[1:]
            p_error = np.mean(np.abs(p_pred - p_actual))
            results["position_consistency_error"] = float(p_error)

        return results

    def get_component_indices(self, mode: Optional[str] = None) -> Dict[str, Tuple[int, int]]:
        """
        Get indices for each component in the state/action vector.

        Args:
            mode: Mode string (uses input_mode if not provided)

        Returns:
            Dictionary mapping component names to (start, end) indices
        """
        if mode is None:
            mode = self.config.input_mode

        indices = {}
        offset = 0

        if "P" in mode:
            indices["position"] = (offset, offset + 3)
            offset += 3
        if "V" in mode:
            indices["velocity"] = (offset, offset + 3)
            offset += 3
        if "A" in mode:
            indices["acceleration"] = (offset, offset + 3)
            offset += 3
        if self.config.include_yaw:
            indices["yaw"] = (offset, offset + 1)
            offset += 1

        return indices

    def split_components(
        self,
        data: np.ndarray,
        mode: Optional[str] = None
    ) -> Dict[str, np.ndarray]:
        """
        Split state/action vector into named components.

        Args:
            data: Array of shape [..., D]
            mode: Mode string (uses input_mode if not provided)

        Returns:
            Dictionary mapping component names to arrays
        """
        indices = self.get_component_indices(mode)
        components = {}

        for name, (start, end) in indices.items():
            components[name] = data[..., start:end]

        return components

    def __repr__(self) -> str:
        return (f"StateManager(input_mode={self.config.input_mode}, "
                f"output_mode={self.config.output_mode}, "
                f"state_dim={self.state_dim}, action_dim={self.action_dim}, "
                f"include_yaw={self.config.include_yaw})")


def create_state_manager(
    input_mode: str = "PVA",
    output_mode: str = "PVA",
    include_yaw: bool = False,
    dt: float = 0.2,
    normalize: bool = True,
    normalize_mode: str = "minmax"
) -> StateManager:
    """
    Factory function to create StateManager.

    Args:
        input_mode: State input mode (P, V, A, PV, VA, PVA)
        output_mode: Action output mode (P, V, A, PV, VA, PVA)
        include_yaw: Whether to include relative yaw
        dt: Time step in seconds (default 0.2 = 5Hz)
        normalize: Whether to normalize states/actions
        normalize_mode: Normalization mode (minmax, zscore, none)

    Returns:
        Configured StateManager instance
    """
    config = StateManagerConfig(
        input_mode=input_mode,
        output_mode=output_mode,
        include_yaw=include_yaw,
        dt=dt,
        normalize=normalize,
        normalize_mode=normalize_mode,
    )
    return StateManager(config)

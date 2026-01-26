# Copyright 2026 UAV-VLA Embodied AI Laboratory
# LocalFrameTransformer: GPS/World coordinate to Local Cartesian frame transformation

"""
LocalFrameTransformer: Converts global GPS/world coordinates to local Cartesian frame.

The local frame is anchored at the first frame of each trajectory:
- Origin: Position at t=0
- X-axis: Aligned with initial heading (or world X if heading not available)
- Z-axis: Up (same as world Z)
- Y-axis: Completes right-hand coordinate system

Key transformations:
1. Position: p_local = R @ (p_global - p_origin)
2. Velocity: v_local = R @ v_global
3. Acceleration: a_local = R @ a_global
4. Yaw: yaw_local = yaw_global - yaw_origin (wrapped to [-π, π])
"""

from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd


def wrap_angle(angle: np.ndarray) -> np.ndarray:
    """Wrap angle to [-π, π]."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def rotation_matrix_z(yaw: float) -> np.ndarray:
    """
    Create 3x3 rotation matrix for rotation around Z-axis.

    Args:
        yaw: Rotation angle in radians

    Returns:
        3x3 rotation matrix
    """
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([
        [c, -s, 0],
        [s,  c, 0],
        [0,  0, 1]
    ])


def quaternion_to_euler(q: np.ndarray) -> Tuple[float, float, float]:
    """
    Convert quaternion [w, x, y, z] to Euler angles [roll, pitch, yaw].

    Args:
        q: Quaternion array [w, x, y, z]

    Returns:
        Tuple of (roll, pitch, yaw) in radians
    """
    w, x, y, z = q[0], q[1], q[2], q[3]

    # Roll (x-axis rotation)
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    # Pitch (y-axis rotation)
    sinp = 2 * (w * y - z * x)
    if np.abs(sinp) >= 1:
        pitch = np.sign(sinp) * np.pi / 2
    else:
        pitch = np.arcsin(sinp)

    # Yaw (z-axis rotation)
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)

    return roll, pitch, yaw


class LocalFrameTransformer:
    """
    Transforms trajectory data from global/world frame to local frame.

    The local frame is anchored at the trajectory's first frame:
    - Origin at initial position
    - Heading aligned with initial yaw (optional)

    This is the "Spatial Anchor Trick" for embodied AI models,
    making the model invariant to absolute world position.
    """

    def __init__(
        self,
        align_heading: bool = True,
        origin_idx: int = 0,
        preserve_z: bool = True
    ):
        """
        Initialize LocalFrameTransformer.

        Args:
            align_heading: Whether to align X-axis with initial heading
            origin_idx: Index of frame to use as origin (default: 0)
            preserve_z: Whether to preserve Z (altitude) in world frame
        """
        self.align_heading = align_heading
        self.origin_idx = origin_idx
        self.preserve_z = preserve_z

        # Will be set by set_origin()
        self._origin_pos = None
        self._origin_yaw = None
        self._rotation_matrix = None

    def set_origin(
        self,
        origin_pos: np.ndarray,
        origin_yaw: Optional[float] = None
    ):
        """
        Set the origin for local frame transformation.

        Args:
            origin_pos: Origin position [x, y, z]
            origin_yaw: Origin yaw angle in radians (optional)
        """
        self._origin_pos = np.asarray(origin_pos, dtype=np.float64)
        self._origin_yaw = origin_yaw if origin_yaw is not None else 0.0

        if self.align_heading and origin_yaw is not None:
            # Rotation to align heading with X-axis
            self._rotation_matrix = rotation_matrix_z(-origin_yaw)
        else:
            self._rotation_matrix = np.eye(3)

    def set_origin_from_dataframe(
        self,
        df: pd.DataFrame,
        idx: Optional[int] = None
    ):
        """
        Set origin from a trajectory DataFrame.

        Args:
            df: Trajectory DataFrame with obs_pos_x/y/z and obs_yaw columns
            idx: Frame index to use as origin (default: self.origin_idx)
        """
        if idx is None:
            idx = self.origin_idx

        row = df.iloc[idx]
        origin_pos = np.array([
            row["obs_pos_x"],
            row["obs_pos_y"],
            row["obs_pos_z"]
        ])

        # Get yaw from Euler angles or quaternion
        if "obs_yaw" in df.columns:
            origin_yaw = row["obs_yaw"]
        elif all(c in df.columns for c in ["obs_att_w", "obs_att_x", "obs_att_y", "obs_att_z"]):
            q = np.array([row["obs_att_w"], row["obs_att_x"], row["obs_att_y"], row["obs_att_z"]])
            _, _, origin_yaw = quaternion_to_euler(q)
        else:
            origin_yaw = 0.0

        self.set_origin(origin_pos, origin_yaw)

    def transform_position(self, pos: np.ndarray) -> np.ndarray:
        """
        Transform position from global to local frame.

        Args:
            pos: Position array of shape [..., 3]

        Returns:
            Local position array of same shape
        """
        if self._origin_pos is None:
            raise RuntimeError("Origin not set. Call set_origin() first.")

        # Translate to origin
        pos_centered = pos - self._origin_pos

        # Rotate if heading alignment is enabled
        if self.align_heading:
            # Handle both single point and trajectory
            original_shape = pos_centered.shape
            if pos_centered.ndim == 1:
                pos_local = self._rotation_matrix @ pos_centered
            else:
                # Reshape for batch matrix multiply: [N, 3] @ [3, 3].T = [N, 3]
                pos_local = pos_centered @ self._rotation_matrix.T
        else:
            pos_local = pos_centered

        # Optionally preserve world Z
        if self.preserve_z:
            if pos_local.ndim == 1:
                pos_local[2] = pos[2]
            else:
                pos_local[..., 2] = pos[..., 2]

        return pos_local.astype(np.float32)

    def transform_velocity(self, vel: np.ndarray) -> np.ndarray:
        """
        Transform velocity from global to local frame.

        Args:
            vel: Velocity array of shape [..., 3]

        Returns:
            Local velocity array of same shape
        """
        if self._rotation_matrix is None:
            return vel.astype(np.float32)

        if self.align_heading:
            if vel.ndim == 1:
                vel_local = self._rotation_matrix @ vel
            else:
                vel_local = vel @ self._rotation_matrix.T
        else:
            vel_local = vel

        return vel_local.astype(np.float32)

    def transform_acceleration(self, acc: np.ndarray) -> np.ndarray:
        """
        Transform acceleration from global to local frame.

        Same as velocity transformation since acceleration is a vector.

        Args:
            acc: Acceleration array of shape [..., 3]

        Returns:
            Local acceleration array of same shape
        """
        return self.transform_velocity(acc)

    def transform_yaw(self, yaw: np.ndarray) -> np.ndarray:
        """
        Transform yaw from global to local frame (relative to origin yaw).

        Args:
            yaw: Yaw array of shape [...]

        Returns:
            Local yaw array of same shape, wrapped to [-π, π]
        """
        if self._origin_yaw is None:
            return wrap_angle(yaw).astype(np.float32)

        yaw_local = yaw - self._origin_yaw
        return wrap_angle(yaw_local).astype(np.float32)

    def transform_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform entire trajectory DataFrame to local frame.

        Args:
            df: Trajectory DataFrame with global coordinates

        Returns:
            New DataFrame with local coordinates
        """
        # Set origin from first frame
        self.set_origin_from_dataframe(df)

        # Create copy
        df_local = df.copy()

        # Transform observation positions
        if all(c in df.columns for c in ["obs_pos_x", "obs_pos_y", "obs_pos_z"]):
            pos_global = df[["obs_pos_x", "obs_pos_y", "obs_pos_z"]].values
            pos_local = self.transform_position(pos_global)
            df_local["obs_pos_x"] = pos_local[:, 0]
            df_local["obs_pos_y"] = pos_local[:, 1]
            df_local["obs_pos_z"] = pos_local[:, 2]

        # Transform command positions
        if all(c in df.columns for c in ["cmd_x", "cmd_y", "cmd_z"]):
            cmd_pos_global = df[["cmd_x", "cmd_y", "cmd_z"]].values
            cmd_pos_local = self.transform_position(cmd_pos_global)
            df_local["cmd_x"] = cmd_pos_local[:, 0]
            df_local["cmd_y"] = cmd_pos_local[:, 1]
            df_local["cmd_z"] = cmd_pos_local[:, 2]

        # Transform observation velocities
        if all(c in df.columns for c in ["obs_linvel_x", "obs_linvel_y", "obs_linvel_z"]):
            vel_global = df[["obs_linvel_x", "obs_linvel_y", "obs_linvel_z"]].values
            vel_local = self.transform_velocity(vel_global)
            df_local["obs_linvel_x"] = vel_local[:, 0]
            df_local["obs_linvel_y"] = vel_local[:, 1]
            df_local["obs_linvel_z"] = vel_local[:, 2]

        # Transform command velocities
        if all(c in df.columns for c in ["cmd_vx", "cmd_vy", "cmd_vz"]):
            cmd_vel_global = df[["cmd_vx", "cmd_vy", "cmd_vz"]].values
            cmd_vel_local = self.transform_velocity(cmd_vel_global)
            df_local["cmd_vx"] = cmd_vel_local[:, 0]
            df_local["cmd_vy"] = cmd_vel_local[:, 1]
            df_local["cmd_vz"] = cmd_vel_local[:, 2]

        # Transform observation accelerations
        if all(c in df.columns for c in ["obs_linacc_x", "obs_linacc_y", "obs_linacc_z"]):
            acc_global = df[["obs_linacc_x", "obs_linacc_y", "obs_linacc_z"]].values
            acc_local = self.transform_acceleration(acc_global)
            df_local["obs_linacc_x"] = acc_local[:, 0]
            df_local["obs_linacc_y"] = acc_local[:, 1]
            df_local["obs_linacc_z"] = acc_local[:, 2]

        # Transform command accelerations
        if all(c in df.columns for c in ["cmd_ax", "cmd_ay", "cmd_az"]):
            cmd_acc_global = df[["cmd_ax", "cmd_ay", "cmd_az"]].values
            cmd_acc_local = self.transform_acceleration(cmd_acc_global)
            df_local["cmd_ax"] = cmd_acc_local[:, 0]
            df_local["cmd_ay"] = cmd_acc_local[:, 1]
            df_local["cmd_az"] = cmd_acc_local[:, 2]

        # Transform yaw angles
        if "obs_yaw" in df.columns:
            df_local["obs_yaw"] = self.transform_yaw(df["obs_yaw"].values)
        if "cmd_yaw" in df.columns:
            df_local["cmd_yaw"] = self.transform_yaw(df["cmd_yaw"].values)

        return df_local

    def inverse_transform_position(self, pos_local: np.ndarray) -> np.ndarray:
        """
        Transform position from local back to global frame.

        Args:
            pos_local: Local position array of shape [..., 3]

        Returns:
            Global position array of same shape
        """
        if self._origin_pos is None:
            raise RuntimeError("Origin not set. Call set_origin() first.")

        # Inverse rotation
        if self.align_heading:
            R_inv = self._rotation_matrix.T
            if pos_local.ndim == 1:
                pos_rotated = R_inv @ pos_local
            else:
                pos_rotated = pos_local @ R_inv.T
        else:
            pos_rotated = pos_local

        # Handle Z preservation
        if self.preserve_z:
            if pos_rotated.ndim == 1:
                pos_rotated[2] = pos_local[2]
            else:
                pos_rotated[..., 2] = pos_local[..., 2]

        # Translate back
        pos_global = pos_rotated + self._origin_pos

        return pos_global.astype(np.float32)

    @property
    def origin_position(self) -> Optional[np.ndarray]:
        """Get the origin position."""
        return self._origin_pos

    @property
    def origin_yaw(self) -> Optional[float]:
        """Get the origin yaw angle."""
        return self._origin_yaw

    def __repr__(self) -> str:
        return (f"LocalFrameTransformer(align_heading={self.align_heading}, "
                f"origin_idx={self.origin_idx}, preserve_z={self.preserve_z})")

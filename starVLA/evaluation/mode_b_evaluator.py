# Copyright 2026 UAV-VLA Amur@BUAA-ColaLAB
# Mode B Evaluator: Closed-loop evaluation with PX4 SITL

"""
Mode B Evaluator
================

Evaluates model performance using closed-loop control with PX4 SITL.
Integrates with PegasusSimulator for physics simulation.

Integration Pattern (from mavlink_sim_vehicle.py):
- Uses PX4MavlinkBackend for PX4 SITL management
- MAVLink UDP connection: udpout:127.0.0.1:{14580 + uav_id}
- Telemetry listener: udpin:0.0.0.0:{14740 + uav_id}
- OFFBOARD mode control with continuous setpoints

Advantages:
- Physics simulation
- Closed-loop control
- Realistic flight dynamics

Limitations:
- Requires PX4 SITL setup
- Slower than Mode A
- More complex setup

Usage:
    from starVLA.evaluation import ModeBEvaluator

    evaluator = ModeBEvaluator(
        model_inference=model_inf,
        uav_id=0,
        px4_dir="/home/user/PX4-Autopilot",
        device="cuda:0"
    )

    results = evaluator.evaluate(
        test_scenarios=["forward_5m", "circle_10m"],
        num_trials=10
    )
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm
import logging
import time
import threading
from pymavlink import mavutil

from .model_inference import ModelInference
from .metrics import EvaluationMetrics

logger = logging.getLogger(__name__)


class ModeBEvaluator:
    """
    Mode B evaluator: closed-loop evaluation with PX4 SITL.

    Integrates with PegasusSimulator's PX4MavlinkBackend for PX4 SITL management.
    Uses MAVLink UDP connection for control and telemetry.
    """

    def __init__(
        self,
        model_inference: ModelInference,
        uav_id: int = 0,
        px4_dir: str = "/home/user/PX4-Autopilot",
        px4_autolaunch: bool = True,
        metrics: Optional[EvaluationMetrics] = None,
        device: str = "cuda:0",
        control_frequency: float = 5.0,  # Hz
    ):
        """
        Initialize Mode B evaluator.

        Args:
            model_inference: Model inference interface
            uav_id: UAV ID (default: 0)
            px4_dir: Path to PX4-Autopilot directory
            px4_autolaunch: Auto-launch PX4 SITL (default: True)
            metrics: Evaluation metrics (optional)
            device: Device to run evaluation on
            control_frequency: Control loop frequency (Hz)
        """
        self.model_inference = model_inference
        self.uav_id = uav_id
        self.px4_dir = px4_dir
        self.px4_autolaunch = px4_autolaunch
        self.metrics = metrics or EvaluationMetrics(success_threshold=0.5)
        self.device = device
        self.control_frequency = control_frequency
        self.dt = 1.0 / control_frequency

        # MAVLink port configuration (from mavlink_sim_vehicle.py)
        self._px4_local_port = 14580 + uav_id  # PX4 listens here (control)
        self._ctrl_local_port = 14740 + uav_id  # We listen here (telemetry)

        # MAVLink connections
        self._mavlink_conn = None  # Control connection (udpout)
        self._telemetry_conn = None  # Telemetry connection (udpin)
        self._mavlink_lock = threading.Lock()

        # PX4 state from telemetry
        self._px4_state = {
            "position": np.zeros(3),  # NED frame
            "velocity": np.zeros(3),  # NED frame
            "attitude_euler": np.zeros(3),  # [roll, pitch, yaw] from MAVLink ATTITUDE msg
        }
        self._state_lock = threading.Lock()

        # Control state
        self.armed = False
        self.mode = "MANUAL"
        self.reach_threshold = 0.5  # meters

        # Telemetry listener thread
        self._telemetry_running = False
        self._telemetry_thread = None

        # Initialize PX4 backend and MAVLink
        self.px4_backend = None
        self._init_px4_backend()
        self._init_mavlink()
        self._start_telemetry_listener()

    def _init_px4_backend(self):
        """
        Initialize PX4MavlinkBackend from PegasusSimulator (optional).

        Note: PX4MavlinkBackend requires Isaac Sim environment (carb module).
        If not available, Mode B will connect to an already-running PX4 SITL instance.
        """
        if not self.px4_autolaunch:
            logger.info("PX4 auto-launch disabled, assuming PX4 is already running")
            self.px4_backend = None
            return

        try:
            import sys
            import os
            # Add PegasusSimulator to path
            pegasus_path = os.path.expanduser("~/PegasusSimulator-5.1-rl/extensions/pegasus.simulator/")
            if pegasus_path not in sys.path:
                sys.path.insert(0, pegasus_path)

            from pegasus.simulator.logic.backends.px4_mavlink_backend import (
                PX4MavlinkBackend,
                PX4MavlinkBackendConfig,
            )

            # Create PX4 backend config
            px4_cfg_dict = {
                "px4_instance_id": self.uav_id,
                "px4_autolaunch": True,
                "px4_dir": self.px4_dir,
                "px4_vehicle_model": "gazebo-classic_iris_pg",
            }
            mavlink_config = PX4MavlinkBackendConfig(px4_cfg_dict)
            self.px4_backend = PX4MavlinkBackend(mavlink_config)

            logger.info(f"PX4MavlinkBackend initialized for UAV {self.uav_id}")

        except ImportError as e:
            logger.warning(f"PX4MavlinkBackend not available (requires Isaac Sim): {e}")
            logger.info("Mode B will connect to existing PX4 SITL instance via MAVLink")
            self.px4_backend = None
        except Exception as e:
            logger.error(f"Failed to initialize PX4 backend: {e}")
            logger.warning("Mode B evaluation will attempt to connect to existing PX4 instance")
            self.px4_backend = None

    def _init_mavlink(self):
        """Initialize MAVLink control connection (UDP out to PX4)."""
        try:
            # Use UDP connection to PX4 onboard port
            conn_str = f"udpout:127.0.0.1:{self._px4_local_port}"
            logger.info(f"Creating MAVLink control connection: {conn_str}")

            self._mavlink_conn = mavutil.mavlink_connection(
                conn_str,
                source_system=255,  # GCS system ID
                source_component=0,
            )

            # Set target system (PX4)
            self._mavlink_conn.target_system = self.uav_id + 1  # MAV_SYS_ID = px4_instance + 1
            self._mavlink_conn.target_component = 1

            logger.info(f"MAVLink control connection established to port {self._px4_local_port}")

        except Exception as e:
            logger.error(f"Failed to initialize MAVLink: {e}")
            logger.warning("Mode B evaluation requires PX4 SITL running")
            self._mavlink_conn = None

    def _start_telemetry_listener(self):
        """Start telemetry listener thread."""
        self._telemetry_running = True
        self._telemetry_thread = threading.Thread(target=self._telemetry_loop, daemon=True)
        self._telemetry_thread.start()
        logger.info(f"Telemetry listener started on port {self._ctrl_local_port}")

    def _telemetry_loop(self):
        """Receive PX4 telemetry (Position, Velocity, Attitude)."""
        conn_str = f"udpin:0.0.0.0:{self._ctrl_local_port}"
        logger.info(f"Listening for telemetry on {conn_str}")

        telemetry_streams_requested = False

        while self._telemetry_running:
            try:
                if self._telemetry_conn is None:
                    self._telemetry_conn = mavutil.mavlink_connection(conn_str)
                    telemetry_streams_requested = False

                msg = self._telemetry_conn.recv_match(blocking=True, timeout=1.0)
                if not msg:
                    continue

                # Request data streams on first heartbeat
                if not telemetry_streams_requested and msg.get_type() == "HEARTBEAT":
                    # Request LOCAL_POSITION_NED @ 50Hz
                    self._telemetry_conn.mav.command_long_send(
                        self._telemetry_conn.target_system,
                        self._telemetry_conn.target_component,
                        mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL,
                        0,
                        32,
                        20000,
                        0,
                        0,
                        0,
                        0,
                        0,
                    )
                    # Request ATTITUDE @ 50Hz
                    self._telemetry_conn.mav.command_long_send(
                        self._telemetry_conn.target_system,
                        self._telemetry_conn.target_component,
                        mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL,
                        0,
                        30,
                        20000,
                        0,
                        0,
                        0,
                        0,
                        0,
                    )
                    telemetry_streams_requested = True
                    logger.info("Requested telemetry streams (LOCAL_POSITION_NED, ATTITUDE)")

                # Update state from telemetry
                if msg.get_type() == "LOCAL_POSITION_NED":
                    with self._state_lock:
                        self._px4_state["position"] = np.array([msg.x, msg.y, msg.z])
                        self._px4_state["velocity"] = np.array([msg.vx, msg.vy, msg.vz])

                elif msg.get_type() == "ATTITUDE":
                    with self._state_lock:
                        self._px4_state["attitude_euler"] = np.array(
                            [msg.roll, msg.pitch, msg.yaw]
                        )

            except Exception as e:
                time.sleep(1.0)
                self._telemetry_conn = None

    def _setup_offboard_mode(self) -> bool:
        """
        Setup OFFBOARD mode for position control.

        Returns:
            True if successful, False otherwise
        """
        if self._mavlink_conn is None:
            logger.error("MAVLink connection not initialized")
            return False

        try:
            target_sys = self.uav_id + 1  # MAV_SYS_ID = px4_instance + 1
            target_comp = 1

            # Get current position for initial setpoints
            with self._state_lock:
                current_pos = self._px4_state["position"].copy()

            logger.info("Setting up OFFBOARD mode...")

            # Step 1: Send initial setpoints (required before switching to OFFBOARD)
            logger.info("Sending 50 initial setpoints...")
            for _ in range(50):
                self._send_position_setpoint(current_pos[0], current_pos[1], current_pos[2])
                time.sleep(0.02)

            # Step 2: Send ARM command
            logger.info("Sending ARM command...")
            self._mavlink_conn.mav.command_long_send(
                target_sys,
                target_comp,
                mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
                0,
                1, 0, 0, 0, 0, 0, 0,  # arm
            )
            self.armed = True
            time.sleep(0.5)

            # Step 3: Switch to OFFBOARD mode
            logger.info("Switching to OFFBOARD mode...")
            self._mavlink_conn.mav.set_mode_send(
                target_sys,
                mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
                393216,  # OFFBOARD mode (PX4 custom mode)
            )
            self.mode = "OFFBOARD"
            time.sleep(0.2)

            logger.info("OFFBOARD mode setup complete")
            return True

        except Exception as e:
            logger.error(f"Failed to setup OFFBOARD mode: {e}")
            return False

    def _send_position_setpoint(self, x: float, y: float, z: float):
        """
        Send position setpoint via MAVLink SET_POSITION_TARGET_LOCAL_NED.

        Args:
            x, y, z: Target position in NED frame (meters)
        """
        if self._mavlink_conn is None:
            return

        try:
            self._mavlink_conn.mav.set_position_target_local_ned_send(
                0,  # time_boot_ms
                self._mavlink_conn.target_system,
                self._mavlink_conn.target_component,
                mavutil.mavlink.MAV_FRAME_LOCAL_NED,
                0b0000111111111000,  # type_mask (only position)
                x, y, z,  # position
                0, 0, 0,  # velocity
                0, 0, 0,  # acceleration
                0, 0,  # yaw, yaw_rate
            )
        except Exception as e:
            logger.error(f"Failed to send position setpoint: {e}")

    def _get_current_state(self) -> Optional[np.ndarray]:
        """
        Get current UAV state from telemetry.

        Returns:
            State vector based on model's input mode, or None
        """
        try:
            with self._state_lock:
                position = self._px4_state["position"].copy()
                velocity = self._px4_state["velocity"].copy()

            # For acceleration, we can estimate from velocity change
            # or use zeros (PX4 doesn't provide direct acceleration in telemetry)
            acceleration = np.zeros(3)

            # Compose state based on model's input mode
            input_mode = self.model_inference.config.state_manager.input_mode
            attitude_delta = np.zeros(3)
            if input_mode == "PWVA":
                state = np.concatenate([position, attitude_delta, velocity, acceleration])
            elif input_mode == "PW":
                state = np.concatenate([position, attitude_delta])
            else:
                state = np.concatenate([position, attitude_delta, velocity, acceleration])

            return state.reshape(1, -1)

        except Exception as e:
            logger.error(f"Failed to get current state: {e}")
            return None

    def _execute_trajectory(
        self,
        instruction: str,
        max_steps: int = 100,
    ) -> Tuple[np.ndarray, bool]:
        """
        Execute a trajectory using closed-loop OFFBOARD control.

        Args:
            instruction: Text instruction
            max_steps: Maximum number of control steps

        Returns:
            (executed_trajectory, success_flag)
        """
        if self._mavlink_conn is None:
            logger.error("MAVLink not initialized")
            return np.array([]), False

        # Setup OFFBOARD mode if not already done
        if self.mode != "OFFBOARD":
            if not self._setup_offboard_mode():
                logger.error("Failed to setup OFFBOARD mode")
                return np.array([]), False

        trajectory = []
        success = False

        for step in range(max_steps):
            # Get current state
            state = self._get_current_state()
            if state is None:
                logger.error("Failed to get current state")
                break

            # Get current position
            current_pos = state[0, :3]
            trajectory.append(current_pos)

            # Predict next action
            # Note: For closed-loop, we only use the first predicted action
            pred_actions = self.model_inference.predict(
                image=None,  # Mode B doesn't use images in this implementation
                instruction=instruction,
                state=state,
                return_numpy=True,
            )

            # Extract first action (next position target)
            next_action = pred_actions[0]  # [action_dim]

            # Convert delta to absolute position if needed
            input_mode = self.model_inference.config.state_manager.input_mode
            if input_mode in ["PW", "PWVA"]:
                # Delta mode: add delta to current position
                target_pos = current_pos + next_action[:3]
            else:
                # Absolute mode: use predicted position directly
                target_pos = next_action[:3]

            # Send position setpoint (continuously)
            self._send_position_setpoint(target_pos[0], target_pos[1], target_pos[2])

            # Wait for control period
            time.sleep(self.dt)

            # Check if reached goal (simple heuristic)
            if step > 10 and np.linalg.norm(next_action[:3]) < 0.1:
                success = True
                break

        trajectory = np.array(trajectory)
        return trajectory, success

    def _disarm(self):
        """Disarm the UAV."""
        if self._mavlink_conn is None:
            return

        try:
            target_sys = self.uav_id + 1
            target_comp = 1

            self._mavlink_conn.mav.command_long_send(
                target_sys,
                target_comp,
                mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
                0,
                0, 0, 0, 0, 0, 0, 0,  # disarm
            )
            self.armed = False
            logger.info("UAV disarmed")

        except Exception as e:
            logger.error(f"Failed to disarm: {e}")

    def cleanup(self):
        """Cleanup resources."""
        logger.info("Cleaning up Mode B evaluator...")

        # Stop telemetry listener
        self._telemetry_running = False
        if self._telemetry_thread is not None:
            self._telemetry_thread.join(timeout=2.0)

        # Disarm UAV
        self._disarm()

        # Close MAVLink connections
        if self._mavlink_conn is not None:
            self._mavlink_conn.close()
        if self._telemetry_conn is not None:
            self._telemetry_conn.close()

        logger.info("Cleanup complete")

    def evaluate(
        self,
        test_scenarios: List[Dict],
        num_trials: int = 1,
    ) -> Dict:
        """
        Evaluate model on test scenarios using closed-loop control.

        Args:
            test_scenarios: List of test scenarios, each with:
                - instruction: Text instruction
                - gt_trajectory: Ground truth trajectory [T, 3]
            num_trials: Number of trials per scenario

        Returns:
            Dictionary of evaluation results
        """
        if self._mavlink_conn is None:
            logger.error("MAVLink not initialized. Cannot run Mode B evaluation.")
            return {
                "error": "MAVLink not initialized",
                "ndtw_mean": 0.0,
                "success_rate": 0.0,
            }

        logger.info(f"Starting Mode B evaluation with {len(test_scenarios)} scenarios...")

        pred_trajs = []
        gt_trajs = []
        success_flags = []

        try:
            for scenario in tqdm(test_scenarios, desc="Evaluating scenarios"):
                instruction = scenario["instruction"]
                gt_traj = scenario["gt_trajectory"]

                for trial in range(num_trials):
                    # Execute trajectory
                    pred_traj, success = self._execute_trajectory(
                        instruction=instruction,
                        max_steps=len(gt_traj) * 2,  # Allow more steps
                    )

                    if len(pred_traj) > 0:
                        # Resample to match ground truth length
                        if len(pred_traj) != len(gt_traj):
                            indices = np.linspace(0, len(pred_traj) - 1, len(gt_traj)).astype(int)
                            pred_traj = pred_traj[indices]

                        pred_trajs.append(pred_traj)
                        gt_trajs.append(gt_traj)
                        success_flags.append(success)

            # Compute metrics
            logger.info(f"Computing metrics for {len(pred_trajs)} trials...")
            results = self.metrics.compute_all_metrics(pred_trajs, gt_trajs)

            # Override success rate with closed-loop success
            results["success_rate"] = np.mean(success_flags) if success_flags else 0.0

            logger.info(f"Mode B evaluation complete:")
            logger.info(f"  nDTW: {results['ndtw_mean']:.4f} ± {results['ndtw_std']:.4f}")
            logger.info(f"  ATE: {results['ate_mean']:.4f} ± {results['ate_std']:.4f}")
            logger.info(f"  FDE: {results['fde_mean']:.4f} ± {results['fde_std']:.4f}")
            logger.info(f"  Success Rate: {results['success_rate']:.2%}")

        finally:
            # Cleanup resources
            self.cleanup()

        return results

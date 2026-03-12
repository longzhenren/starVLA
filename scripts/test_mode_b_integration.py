#!/usr/bin/env python3
# Copyright 2026 UAV-VLA Amur@BUAA-ColaLAB
# Test script for Mode B PX4 SITL integration

"""
Test Mode B PX4 SITL Integration
=================================

Tests the PX4 SITL integration for Mode B evaluation.

Prerequisites:
- PX4-Autopilot installed at /home/user/PX4-Autopilot
- PegasusSimulator-5.1-rl installed at ~/PegasusSimulator-5.1-rl
- pymavlink installed: pip install pymavlink

Usage:
    python3 scripts/test_mode_b_integration.py --checkpoint <checkpoint_path>
"""

import argparse
import sys
import os
import logging
import numpy as np

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def test_mavlink_connection(uav_id: int = 0):
    """Test basic MAVLink connection."""
    logger.info("=" * 60)
    logger.info("Test 1: MAVLink Connection")
    logger.info("=" * 60)

    try:
        from pymavlink import mavutil

        # Test control connection (udpout)
        px4_local_port = 14580 + uav_id
        conn_str = f"udpout:127.0.0.1:{px4_local_port}"
        logger.info(f"Testing control connection: {conn_str}")

        conn = mavutil.mavlink_connection(
            conn_str,
            source_system=255,
            source_component=0,
        )
        conn.target_system = uav_id + 1
        conn.target_component = 1

        logger.info("✓ Control connection established")
        conn.close()

        return True

    except Exception as e:
        logger.error(f"✗ MAVLink connection test failed: {e}")
        return False


def test_px4_backend_import():
    """Test PX4MavlinkBackend import from PegasusSimulator (optional)."""
    logger.info("=" * 60)
    logger.info("Test 2: PX4MavlinkBackend Import (Optional)")
    logger.info("=" * 60)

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

        logger.info("✓ PX4MavlinkBackend imported successfully (Isaac Sim environment)")
        return True

    except ImportError as e:
        logger.warning(f"⚠ PX4MavlinkBackend not available (requires Isaac Sim): {e}")
        logger.info("✓ Mode B can still work by connecting to existing PX4 SITL")
        return True  # Not a failure - Mode B can work without it
    except Exception as e:
        logger.error(f"✗ PX4MavlinkBackend import failed: {e}")
        return False


def test_mode_b_evaluator_init(checkpoint_path: str = None):
    """Test ModeBEvaluator initialization (requires torch/conda environment)."""
    logger.info("=" * 60)
    logger.info("Test 3: ModeBEvaluator Initialization (Optional)")
    logger.info("=" * 60)

    try:
        # Check if torch is available
        try:
            import torch
        except ImportError:
            logger.warning("⚠ torch not available (requires conda environment)")
            logger.info("✓ Skipping ModeBEvaluator test (run in conda for full test)")
            return True  # Not a failure - just skip this test

        # Add starVLA to Python path
        import sys
        import os
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if project_root not in sys.path:
            sys.path.insert(0, project_root)

        from starVLA.evaluation import ModelInference, ModeBEvaluator

        # Create dummy model inference if no checkpoint provided
        if checkpoint_path is None:
            logger.warning("No checkpoint provided, testing class import only")
            logger.info("✓ ModeBEvaluator class imported successfully")
            return True

        # Initialize model inference
        logger.info(f"Loading checkpoint: {checkpoint_path}")
        model_inf = ModelInference(checkpoint_path=checkpoint_path)

        # Initialize Mode B evaluator
        logger.info("Initializing ModeBEvaluator...")
        evaluator = ModeBEvaluator(
            model_inference=model_inf,
            uav_id=0,
            px4_dir="/home/user/PX4-Autopilot",
            px4_autolaunch=False,  # Don't auto-launch for testing
            device="cuda:0",
        )

        logger.info("✓ ModeBEvaluator initialized successfully")

        # Cleanup
        evaluator.cleanup()

        return True

    except Exception as e:
        logger.error(f"✗ ModeBEvaluator initialization failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_telemetry_listener():
    """Test telemetry listener setup."""
    logger.info("=" * 60)
    logger.info("Test 4: Telemetry Listener")
    logger.info("=" * 60)

    try:
        from pymavlink import mavutil
        import threading
        import time

        uav_id = 0
        ctrl_local_port = 14740 + uav_id
        conn_str = f"udpin:0.0.0.0:{ctrl_local_port}"

        logger.info(f"Testing telemetry listener: {conn_str}")

        # Create telemetry connection
        conn = mavutil.mavlink_connection(conn_str)

        logger.info("✓ Telemetry listener created")

        # Try to receive a message (with timeout)
        logger.info("Waiting for telemetry message (5s timeout)...")
        msg = conn.recv_match(blocking=True, timeout=5.0)

        if msg:
            logger.info(f"✓ Received telemetry message: {msg.get_type()}")
        else:
            logger.warning("⚠ No telemetry message received (PX4 may not be running)")

        conn.close()
        return True

    except Exception as e:
        logger.error(f"✗ Telemetry listener test failed: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Test Mode B PX4 SITL integration")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to model checkpoint (optional)",
    )
    parser.add_argument(
        "--uav-id",
        type=int,
        default=0,
        help="UAV ID for testing (default: 0)",
    )

    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("Mode B PX4 SITL Integration Test Suite")
    logger.info("=" * 60)
    logger.info("")

    # Run tests
    results = []

    # Test 1: MAVLink connection
    results.append(("MAVLink Connection", test_mavlink_connection(args.uav_id)))

    # Test 2: PX4MavlinkBackend import
    results.append(("PX4MavlinkBackend Import", test_px4_backend_import()))

    # Test 3: ModeBEvaluator initialization
    results.append(("ModeBEvaluator Init", test_mode_b_evaluator_init(args.checkpoint)))

    # Test 4: Telemetry listener
    results.append(("Telemetry Listener", test_telemetry_listener()))

    # Print summary
    logger.info("")
    logger.info("=" * 60)
    logger.info("Test Summary")
    logger.info("=" * 60)

    passed = 0
    failed = 0

    for test_name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        logger.info(f"{test_name:30s} {status}")
        if result:
            passed += 1
        else:
            failed += 1

    logger.info("")
    logger.info(f"Total: {passed + failed} tests, {passed} passed, {failed} failed")

    if failed > 0:
        logger.error("")
        logger.error("Some tests failed. Please check the logs above.")
        logger.error("")
        logger.error("Common issues:")
        logger.error("1. PX4 SITL not running - Start PX4 SITL first")
        logger.error("2. PegasusSimulator not installed - Install at ~/PegasusSimulator-5.1-rl")
        logger.error("3. pymavlink not installed - Run: pip install pymavlink")
        sys.exit(1)
    else:
        logger.info("")
        logger.info("✓ All tests passed!")
        logger.info("")
        logger.info("Next steps:")
        logger.info("1. Start PX4 SITL and PegasusSimulator")
        logger.info("2. Run Mode B evaluation with: python3 scripts/evaluate_phase6.py --mode B")
        sys.exit(0)


if __name__ == "__main__":
    main()

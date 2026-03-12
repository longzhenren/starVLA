"""
测试脚本 - 模式B（Pymavlink控制）
Test Script for Mode B (Pymavlink Control)
"""

import sys
import os
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from starVLA.evaluation.interfaces.pymavlink_control import PymavlinkControlInterface
import numpy as np


def test_pymavlink_control_interface():
    """测试Pymavlink控制接口"""
    print("="*60)
    print("Testing Pymavlink Control Interface (Mode B)")
    print("="*60)

    # 配置
    config = {
        "http_base": "http://127.0.0.1:8081",
        "control_dt": 0.05,
        "use_delta": False
    }

    # 创建接口
    env = PymavlinkControlInterface(env_id=0, config=config)

    # 测试1：初始化
    print("\n[Test 1] Initialization")
    try:
        success = env.initialize()
        print(f"  Result: {'✓ PASS' if success else '✗ FAIL'}")
    except Exception as e:
        print(f"  Result: ✗ FAIL - {e}")

    # 测试2：重置环境
    print("\n[Test 2] Reset Environment")
    task_config = {
        "initial_position": [0, 0, 1],
        "target_position": [5, 5, 2],
        "instruction": "Fly to the target position"
    }

    try:
        observation = env.reset(task_config)
        print(f"  Observation keys: {list(observation.keys())}")
        print(f"  State shape: {observation['state'].shape}")
        print("  Result: ✓ PASS")
    except Exception as e:
        print(f"  Result: ✗ FAIL - {e}")

    # 测试3：发送PVA setpoint
    print("\n[Test 3] Send PVA Setpoint")
    try:
        pos = np.array([1, 1, 1.5])
        vel = np.array([0.5, 0.5, 0])
        acc = np.array([0, 0, 0])

        env._send_pva_setpoint(pos, vel, acc)
        print("  Result: ✓ PASS")
    except Exception as e:
        print(f"  Result: ✗ FAIL - {e}")

    # 测试4：获取状态
    print("\n[Test 4] Get State")
    try:
        state = env.get_state()
        print(f"  Position: {state['position']}")
        print(f"  Velocity: {state['velocity']}")
        print(f"  Result: ✓ PASS")
    except Exception as e:
        print(f"  Result: ✗ FAIL - {e}")

    # 测试5：关闭环境
    print("\n[Test 5] Close Environment")
    try:
        env.close()
        print(f"  Result: ✓ PASS")
    except Exception as e:
        print(f"  Result: ✗ FAIL - {e}")

    print("\n" + "="*60)
    print("Pymavlink Control Interface Test Complete")
    print("="*60)


if __name__ == "__main__":
    test_pymavlink_control_interface()

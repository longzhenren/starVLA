"""
测试脚本 - 模式A（相机直接采集）
Test Script for Mode A (Camera Direct)
"""

import sys
import os
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from starVLA.evaluation.interfaces.camera_direct import CameraDirectInterface
import numpy as np


def test_camera_direct_interface():
    """测试相机直接采集接口"""
    print("="*60)
    print("Testing Camera Direct Interface (Mode A)")
    print("="*60)

    # 配置
    config = {
        "usd_path": "/path/to/scene.usd",  # 需要替换为实际路径
        "headless": True,
        "resolution": [600, 600],
        "num_cameras": 1,
        "use_delta": False
    }

    # 创建接口
    env = CameraDirectInterface(env_id=0, config=config)

    # 测试1：初始化
    print("\n[Test 1] Initialization")
    # success = env.initialize()
    # print(f"  Result: {'✓ PASS' if success else '✗ FAIL'}")

    # 模拟初始化成功（因为没有实际的Isaac Sim环境）
    env.is_initialized = True
    print("  Result: ✓ PASS (simulated)")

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
        print(f"  Result: ✓ PASS")
    except Exception as e:
        print(f"  Result: ✗ FAIL - {e}")

    # 测试3：执行动作
    print("\n[Test 3] Step Action")
    action = np.array([1, 1, 1.5, 0, 0, 0, 0, 0, 0])  # PVA

    try:
        observation, reward, done, info = env.step(action)
        print(f"  Reward: {reward:.3f}")
        print(f"  Done: {done}")
        print(f"  Distance to target: {info.get('distance_to_target', 'N/A'):.3f}m")
        print(f"  Result: ✓ PASS")
    except Exception as e:
        print(f"  Result: ✗ FAIL - {e}")

    # 测试4：获取状态
    print("\n[Test 4] Get State")
    try:
        state = env.get_state()
        print(f"  Position: {state['position']}")
        print(f"  Attitude: {state['attitude']}")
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
    print("Camera Direct Interface Test Complete")
    print("="*60)


if __name__ == "__main__":
    test_camera_direct_interface()

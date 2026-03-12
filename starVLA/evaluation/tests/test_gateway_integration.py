"""
集成测试 - SSH隧道 + HTTP网关
Integration Test - SSH Tunnel + HTTP Gateway

测试完整的分布式评估系统：
1. 启动HTTP网关（环境机器）
2. 建立SSH隧道（模型机器 -> 环境机器）
3. 通过隧道访问HTTP网关API
4. 测试环境创建、图像采集、状态查询等功能
"""

import sys
import os
import time
import requests
import json
import base64
import numpy as np
from pathlib import Path
from PIL import Image
from io import BytesIO
import threading

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))


class GatewayIntegrationTest:
    """网关集成测试"""

    def __init__(self, gateway_url: str = "http://127.0.0.1:8081"):
        """
        初始化测试

        Args:
            gateway_url: HTTP网关URL（通过SSH隧道访问）
        """
        self.gateway_url = gateway_url
        self.test_results = []

    def test_health_check(self) -> bool:
        """测试1：健康检查"""
        print("\n" + "="*60)
        print("[Test 1] Health Check")
        print("="*60)

        try:
            response = requests.get(f"{self.gateway_url}/health", timeout=5)
            if response.status_code == 200:
                data = response.json()
                print(f"  ✓ Gateway is healthy")
                print(f"  Timestamp: {data.get('timestamp')}")
                return True
            else:
                print(f"  ✗ Health check failed: {response.status_code}")
                return False
        except Exception as e:
            print(f"  ✗ Health check failed: {e}")
            return False

    def test_create_environment(self, env_id: int = 0, mode: str = "camera_direct") -> bool:
        """测试2：创建环境"""
        print("\n" + "="*60)
        print(f"[Test 2] Create Environment (ID={env_id}, Mode={mode})")
        print("="*60)

        try:
            config = {
                "mode": mode,
                "config": {
                    "usd_path": "/home/user/export/Demo_Environment1.usda",
                    "headless": True,
                    "resolution": [600, 600],
                    "use_delta": False
                }
            }

            response = requests.post(
                f"{self.gateway_url}/environment/{env_id}",
                json=config,
                timeout=30
            )

            if response.status_code == 200:
                data = response.json()
                if data.get("success"):
                    print(f"  ✓ Environment {env_id} created successfully")
                    return True
                else:
                    print(f"  ✗ Failed to create environment")
                    return False
            else:
                print(f"  ✗ Request failed: {response.status_code}")
                return False

        except Exception as e:
            print(f"  ✗ Create environment failed: {e}")
            return False

    def test_list_environments(self) -> bool:
        """测试3：列出所有环境"""
        print("\n" + "="*60)
        print("[Test 3] List Environments")
        print("="*60)

        try:
            response = requests.get(f"{self.gateway_url}/environments", timeout=5)
            if response.status_code == 200:
                data = response.json()
                env_ids = data.get("environments", [])
                print(f"  ✓ Active environments: {env_ids}")
                return True
            else:
                print(f"  ✗ List environments failed: {response.status_code}")
                return False
        except Exception as e:
            print(f"  ✗ List environments failed: {e}")
            return False

    def test_reset_environment(self, env_id: int = 0) -> bool:
        """测试4：重置环境"""
        print("\n" + "="*60)
        print(f"[Test 4] Reset Environment (ID={env_id})")
        print("="*60)

        try:
            task_config = {
                "initial_position": [0, 0, 1],
                "target_position": [5, 5, 2],
                "instruction": "Fly to the target position"
            }

            response = requests.post(
                f"{self.gateway_url}/environment/{env_id}/reset",
                json=task_config,
                timeout=30
            )

            if response.status_code == 200:
                data = response.json()
                print(f"  ✓ Environment reset successfully")
                print(f"  Observation keys: {list(data.keys())}")
                return True
            else:
                print(f"  ✗ Reset failed: {response.status_code}")
                return False

        except Exception as e:
            print(f"  ✗ Reset environment failed: {e}")
            return False

    def test_get_state(self, env_id: int = 0) -> bool:
        """测试5：获取状态"""
        print("\n" + "="*60)
        print(f"[Test 5] Get State (ID={env_id})")
        print("="*60)

        try:
            response = requests.get(
                f"{self.gateway_url}/environment/{env_id}/state",
                timeout=5
            )

            if response.status_code == 200:
                data = response.json()
                print(f"  ✓ State retrieved successfully")
                print(f"  Position: {data.get('position')}")
                print(f"  Velocity: {data.get('velocity')}")
                return True
            else:
                print(f"  ✗ Get state failed: {response.status_code}")
                return False

        except Exception as e:
            print(f"  ✗ Get state failed: {e}")
            return False

    def test_get_image(self, env_id: int = 0) -> bool:
        """测试6：获取图像"""
        print("\n" + "="*60)
        print(f"[Test 6] Get Image (ID={env_id})")
        print("="*60)

        try:
            response = requests.get(
                f"{self.gateway_url}/uav/{env_id}/image",
                timeout=30
            )

            if response.status_code == 200:
                data = response.json()

                has_rgb = 'rgb' in data and data['rgb'] is not None
                has_depth = 'depth' in data and data['depth'] is not None

                print(f"  RGB image: {'✓' if has_rgb else '✗'}")
                print(f"  Depth image: {'✓' if has_depth else '✗'}")

                if has_rgb:
                    # 解码并保存RGB图像
                    img_data = base64.b64decode(data['rgb'])
                    img = Image.open(BytesIO(img_data))
                    print(f"  RGB size: {img.size}")

                return has_rgb or has_depth
            else:
                print(f"  ✗ Get image failed: {response.status_code}")
                return False

        except Exception as e:
            print(f"  ✗ Get image failed: {e}")
            return False

    def test_close_environment(self, env_id: int = 0) -> bool:
        """测试7：关闭环境"""
        print("\n" + "="*60)
        print(f"[Test 7] Close Environment (ID={env_id})")
        print("="*60)

        try:
            response = requests.delete(
                f"{self.gateway_url}/environment/{env_id}",
                timeout=10
            )

            if response.status_code == 200:
                data = response.json()
                if data.get("success"):
                    print(f"  ✓ Environment {env_id} closed successfully")
                    return True
                else:
                    print(f"  ✗ Failed to close environment")
                    return False
            else:
                print(f"  ✗ Close failed: {response.status_code}")
                return False

        except Exception as e:
            print(f"  ✗ Close environment failed: {e}")
            return False

    def run_all_tests(self):
        """运行所有测试"""
        print("="*60)
        print("Gateway Integration Test Suite")
        print("="*60)
        print(f"Gateway URL: {self.gateway_url}")

        results = {
            "health_check": self.test_health_check(),
            "create_environment": self.test_create_environment(),
            "list_environments": self.test_list_environments(),
            "reset_environment": self.test_reset_environment(),
            "get_state": self.test_get_state(),
            "get_image": self.test_get_image(),
            "close_environment": self.test_close_environment(),
        }

        # 汇总结果
        print("\n" + "="*60)
        print("Test Results Summary")
        print("="*60)

        total = len(results)
        passed = sum(1 for v in results.values() if v)

        for test_name, result in results.items():
            status = "✓ PASS" if result else "✗ FAIL"
            print(f"  {test_name}: {status}")

        print(f"\nTotal: {passed}/{total} tests passed")
        print("="*60)

        return passed == total


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description="Gateway Integration Test")
    parser.add_argument("--gateway-url", type=str, default="http://127.0.0.1:8081",
                       help="HTTP Gateway URL")
    args = parser.parse_args()

    tester = GatewayIntegrationTest(gateway_url=args.gateway_url)
    success = tester.run_all_tests()

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()

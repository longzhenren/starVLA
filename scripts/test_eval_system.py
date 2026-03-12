#!/usr/bin/env python3
"""
评估系统验证脚本
使用2000步checkpoint测试评估环境是否正常工作
"""

import requests
import json
import time
import sys

def test_http_interface():
    """测试HTTP接口"""
    print("=" * 50)
    print("测试1: HTTP接口")
    print("=" * 50)

    try:
        # 测试health endpoint
        response = requests.get("http://127.0.0.1:8081/health", timeout=5)
        print(f"✓ Health check: {response.json()}")

        # 测试pose endpoint
        response = requests.get("http://127.0.0.1:8081/uav/0/pose", timeout=5)
        pose_data = response.json()
        print(f"✓ UAV pose: position={pose_data['position'][:3]}")

        # 测试image endpoint
        response = requests.get("http://127.0.0.1:8081/uav/0/image", timeout=10)
        image_data = response.json()
        print(f"✓ Image capture: size={image_data.get('width', 'N/A')}x{image_data.get('height', 'N/A')}")

        return True
    except Exception as e:
        print(f"✗ HTTP接口测试失败: {e}")
        return False

def test_control_interface():
    """测试控制接口"""
    print("\n" + "=" * 50)
    print("测试2: 控制接口")
    print("=" * 50)

    try:
        # 测试health endpoint
        response = requests.get("http://127.0.0.1:5009/health", timeout=5)
        print(f"✓ Control health check: {response.json()}")

        # 测试get_position命令
        response = requests.post(
            "http://127.0.0.1:5009/command",
            json={"cmd": "get_position"},
            timeout=5
        )
        result = response.json()
        print(f"✓ Get position: {result.get('position', 'N/A')}")

        return True
    except Exception as e:
        print(f"✗ 控制接口测试失败: {e}")
        return False

def test_camera_resolution():
    """测试相机分辨率"""
    print("\n" + "=" * 50)
    print("测试3: 相机分辨率（应为600x600）")
    print("=" * 50)

    try:
        response = requests.get("http://127.0.0.1:8081/uav/0/image", timeout=10)
        image_data = response.json()
        width = image_data.get('width', 0)
        height = image_data.get('height', 0)

        if width == 600 and height == 600:
            print(f"✓ 相机分辨率正确: {width}x{height}")
            return True
        else:
            print(f"✗ 相机分辨率错误: {width}x{height} (期望: 600x600)")
            return False
    except Exception as e:
        print(f"✗ 相机分辨率测试失败: {e}")
        return False

def main():
    print("评估系统验证测试")
    print("=" * 50)
    print("评估环境: http://127.0.0.1:8081")
    print("控制接口: http://127.0.0.1:5009")
    print("=" * 50)
    print()

    results = []

    # 运行测试
    results.append(("HTTP接口", test_http_interface()))
    results.append(("控制接口", test_control_interface()))
    results.append(("相机分辨率", test_camera_resolution()))

    # 总结
    print("\n" + "=" * 50)
    print("测试总结")
    print("=" * 50)

    passed = sum(1 for _, result in results if result)
    total = len(results)

    for name, result in results:
        status = "✓ 通过" if result else "✗ 失败"
        print(f"{name}: {status}")

    print(f"\n总计: {passed}/{total} 测试通过")

    if passed == total:
        print("\n✓ 评估系统验证成功！")
        return 0
    else:
        print("\n✗ 评估系统验证失败")
        return 1

if __name__ == "__main__":
    sys.exit(main())

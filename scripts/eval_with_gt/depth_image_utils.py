#!/usr/bin/env python3
"""
深度图获取工具
为Mode B评估系统添加深度图支持
"""

import base64
import io
import urllib.request
import urllib.error
import json
from typing import Optional, Dict, Any
from PIL import Image
import numpy as np


def _http_json(method: str, url: str, data: Optional[Dict] = None, timeout: float = 10.0) -> tuple:
    """HTTP JSON请求封装"""
    headers = {'Content-Type': 'application/json'}

    if data is not None:
        data = json.dumps(data).encode('utf-8')

    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    try:
        with opener.open(req, timeout=timeout) as resp:
            result = json.loads(resp.read().decode('utf-8'))
            return resp.code, result
    except urllib.error.HTTPError as e:
        return e.code, {}
    except Exception:
        return 0, {}


def fetch_depth_image(image_base: str, uav_id: int, timeout: float = 2.0) -> Optional[np.ndarray]:
    """
    从HTTP API获取深度图像

    Args:
        image_base: PegasusSimulator HTTP基础URL
        uav_id: UAV ID
        timeout: 超时时间（秒）

    Returns:
        深度图像numpy数组 (H, W)，单位：米，如果失败则返回None
    """
    try:
        code, data = _http_json("GET", f"{image_base}/uav/{uav_id}/depth", timeout=timeout)
        if code == 200 and isinstance(data, dict) and "data" in data:
            # 解码base64深度图
            depth_b64 = data["data"]
            depth_bytes = base64.b64decode(depth_b64)

            # 深度图通常保存为16位PNG或32位浮点数
            # 这里假设是16位PNG，需要根据实际情况调整
            depth_img = Image.open(io.BytesIO(depth_bytes))
            depth_array = np.array(depth_img, dtype=np.float32)

            # 如果是16位整数，需要转换为米
            # 假设深度范围是0-65535映射到0-100米
            if depth_array.max() > 1000:  # 可能是16位整数
                depth_array = depth_array / 65535.0 * 100.0

            return depth_array
        return None
    except Exception as e:
        print(f"[WARN] Failed to fetch depth image: {e}")
        return None


def fetch_rgbd_images(image_base: str, uav_id: int, timeout: float = 2.0) -> Optional[Dict[str, Any]]:
    """
    同时获取RGB和深度图像

    Args:
        image_base: PegasusSimulator HTTP基础URL
        uav_id: UAV ID
        timeout: 超时时间（秒）

    Returns:
        字典包含 {"rgb": PIL.Image, "depth": np.ndarray}，如果失败则返回None
    """
    try:
        # 获取RGB图像
        code, data = _http_json("GET", f"{image_base}/uav/{uav_id}/image", timeout=timeout)
        if code != 200 or not isinstance(data, dict) or "data" not in data:
            return None

        img_b64 = data["data"]
        img_bytes = base64.b64decode(img_b64)
        rgb_image = Image.open(io.BytesIO(img_bytes))

        # 获取深度图像
        depth_array = fetch_depth_image(image_base, uav_id, timeout)

        return {
            "rgb": rgb_image,
            "depth": depth_array
        }
    except Exception as e:
        print(f"[WARN] Failed to fetch RGBD images: {e}")
        return None


def save_depth_image(depth_array: np.ndarray, save_path: str, normalize: bool = True):
    """
    保存深度图像为PNG文件

    Args:
        depth_array: 深度图像numpy数组
        save_path: 保存路径
        normalize: 是否归一化到0-255范围
    """
    if normalize:
        # 归一化到0-255
        depth_min = depth_array.min()
        depth_max = depth_array.max()
        if depth_max > depth_min:
            depth_normalized = ((depth_array - depth_min) / (depth_max - depth_min) * 255).astype(np.uint8)
        else:
            depth_normalized = np.zeros_like(depth_array, dtype=np.uint8)
        depth_img = Image.fromarray(depth_normalized, mode='L')
    else:
        # 保存为16位PNG
        depth_uint16 = (depth_array * 65535 / 100.0).clip(0, 65535).astype(np.uint16)
        depth_img = Image.fromarray(depth_uint16, mode='I;16')

    depth_img.save(save_path)


def visualize_depth(depth_array: np.ndarray) -> Image.Image:
    """
    将深度图可视化为彩色图像（使用jet colormap）

    Args:
        depth_array: 深度图像numpy数组

    Returns:
        彩色可视化的PIL图像
    """
    import matplotlib.pyplot as plt
    from matplotlib import cm

    # 归一化
    depth_min = depth_array.min()
    depth_max = depth_array.max()
    if depth_max > depth_min:
        depth_normalized = (depth_array - depth_min) / (depth_max - depth_min)
    else:
        depth_normalized = np.zeros_like(depth_array)

    # 应用jet colormap
    colored = cm.jet(depth_normalized)
    colored_uint8 = (colored[:, :, :3] * 255).astype(np.uint8)

    return Image.fromarray(colored_uint8, mode='RGB')


def main():
    """测试深度图获取功能"""
    import argparse

    parser = argparse.ArgumentParser(description="测试深度图获取功能")
    parser.add_argument("--image-base", type=str, default="http://127.0.0.1:8081",
                       help="PegasusSimulator HTTP基础URL")
    parser.add_argument("--uav-id", type=int, default=0,
                       help="UAV ID")
    parser.add_argument("--output", type=str, default="test_depth.png",
                       help="输出文件路径")
    parser.add_argument("--visualize", action="store_true",
                       help="生成彩色可视化")

    args = parser.parse_args()

    print(f"正在从 {args.image_base} 获取 UAV{args.uav_id} 的深度图...")

    # 获取深度图
    depth_array = fetch_depth_image(args.image_base, args.uav_id)

    if depth_array is not None:
        print(f"成功获取深度图: shape={depth_array.shape}, "
              f"min={depth_array.min():.3f}m, max={depth_array.max():.3f}m, "
              f"mean={depth_array.mean():.3f}m")

        if args.visualize:
            # 保存彩色可视化
            vis_img = visualize_depth(depth_array)
            vis_img.save(args.output)
            print(f"彩色可视化已保存到: {args.output}")
        else:
            # 保存原始深度图
            save_depth_image(depth_array, args.output, normalize=True)
            print(f"深度图已保存到: {args.output}")
    else:
        print("获取深度图失败")
        print("\n可能的原因：")
        print("1. PegasusSimulator未启动或HTTP API不可用")
        print("2. rospy_isaacsim.py未添加深度图支持")
        print("3. 深度相机未配置或未发布深度图话题")
        return 1

    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())

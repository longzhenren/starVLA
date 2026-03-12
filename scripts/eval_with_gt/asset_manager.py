#!/usr/bin/env python3
"""
Asset Manager for Mode B Evaluation with Objects
基于batch_collector_v6.py的DynamicAssetManager逻辑
支持动态加载/删除USD asset
"""

import os
import random
import urllib.request
import urllib.error
import json
from pathlib import Path
from typing import Optional, List, Dict


class AssetManager:
    """Asset管理器 - 负责临时资产的加载和删除"""

    def __init__(self, asset_root: str = None, image_base: str = "http://127.0.0.1:8081"):
        """
        初始化Asset管理器

        Args:
            asset_root: Asset资源根目录（默认为scripts/eval_with_gt/new_asset/new_asset）
            image_base: PegasusSimulator HTTP基础URL
        """
        if asset_root is None:
            # 默认使用eval_with_gt下的asset目录
            script_dir = Path(__file__).parent
            asset_root = script_dir / "new_asset" / "new_asset"

        self.asset_root = Path(asset_root)
        self.image_base = image_base
        self.loaded_assets = []  # 当前已加载的asset prim路径列表
        self.asset_counter = 0

        # Asset类型关键词映射
        self.asset_keywords = {
            "dog": "dog",
            "person": "dog",  # person也使用dog模型
            "human": "dog",
            "car": "car",
            "vehicle": "car",
            "automobile": "car",
        }

        print(f"[AssetManager] Initialized with asset_root: {self.asset_root}")

    def add_asset(self, asset_type: str, position: List[float],
                  rotation: Optional[List[float]] = None) -> bool:
        """
        加载asset到场景指定位置

        Args:
            asset_type: Asset类型（如 "dog", "car"）
            position: [x, y, z] 位置（米）
            rotation: [roll, pitch, yaw] 旋转（度），可选

        Returns:
            bool: 是否成功加载
        """
        # 查找对应的USD文件
        usd_file = self._find_asset_file(asset_type)
        if not usd_file:
            print(f"[AssetManager] Asset file not found for type: {asset_type}")
            return False

        # 生成唯一的prim路径
        self.asset_counter += 1
        prim_path = f"/World/TempAsset_{self.asset_counter:04d}"

        # z坐标设置为0.0（地面）
        position = [position[0], position[1], 0.0]

        # 通过HTTP API加载asset
        success = self._add_usd_via_http(str(usd_file), prim_path, position, rotation)

        if success:
            self.loaded_assets.append(prim_path)
            print(f"[AssetManager] Loaded: {prim_path} @ {position}")

        return success

    def delete_asset(self, prim_path: str) -> bool:
        """
        删除指定的asset

        Args:
            prim_path: Asset的prim路径

        Returns:
            bool: 是否成功删除
        """
        success = self._delete_usd_via_http(prim_path)

        if success and prim_path in self.loaded_assets:
            self.loaded_assets.remove(prim_path)
            print(f"[AssetManager] Deleted: {prim_path}")

        return success

    def clear_all_assets(self) -> bool:
        """
        清除所有已加载的临时资产

        Returns:
            bool: 是否全部成功删除
        """
        all_success = True
        for prim_path in list(self.loaded_assets):
            if not self.delete_asset(prim_path):
                all_success = False

        self.loaded_assets = []
        print(f"[AssetManager] Cleared all assets")
        return all_success

    def load_asset_for_task(self, instruction: str, position: List[float],
                           rotation: Optional[List[float]] = None) -> bool:
        """
        根据任务指令加载对应的asset

        Args:
            instruction: 任务指令文本
            position: Asset位置 [x, y, z]（米）
            rotation: Asset旋转 [roll, pitch, yaw]（度），可选

        Returns:
            bool: 是否成功加载
        """
        # 从instruction解析asset类型
        asset_type = self._parse_asset_type(instruction)
        if not asset_type:
            print(f"[AssetManager] Cannot parse asset type from: {instruction}")
            return False

        return self.add_asset(asset_type, position, rotation)

    def _parse_asset_type(self, instruction: str) -> Optional[str]:
        """
        从instruction文本解析asset类型

        Args:
            instruction: 任务指令文本

        Returns:
            Asset类型（如 "dog", "car"），如果无法解析则返回None
        """
        instruction_lower = instruction.lower()

        # 查找匹配的关键词
        for keyword, asset_type in self.asset_keywords.items():
            if keyword in instruction_lower:
                return asset_type

        return None

    def _find_asset_file(self, asset_type: str) -> Optional[Path]:
        """
        查找指定类型的asset文件（随机选择）

        Args:
            asset_type: Asset类型（如 "dog", "car"）

        Returns:
            USD文件路径，如果未找到则返回None
        """
        # 查找所有匹配的USD文件
        pattern = f"{asset_type}*.usd"
        matching_files = list(self.asset_root.glob(pattern))

        if not matching_files:
            return None

        # 随机选择一个
        selected_file = random.choice(matching_files)
        return selected_file

    def _add_usd_via_http(self, usd_path: str, prim_path: str,
                          position: List[float],
                          rotation: Optional[List[float]] = None) -> bool:
        """
        通过HTTP API加载USD asset

        Args:
            usd_path: USD文件路径
            prim_path: 场景中的prim路径
            position: [x, y, z] 位置
            rotation: [roll, pitch, yaw] 旋转（度），可选

        Returns:
            bool: 是否成功
        """
        url = f"{self.image_base}/asset/add"

        payload = {
            "usd_path": usd_path,
            "prim_path": prim_path,
            "position": position,
        }

        if rotation is not None:
            payload["rotation"] = rotation

        try:
            data = json.dumps(payload).encode('utf-8')
            headers = {'Content-Type': 'application/json'}
            req = urllib.request.Request(url, data=data, method='POST', headers=headers)

            with urllib.request.urlopen(req, timeout=10.0) as resp:
                result = json.loads(resp.read().decode('utf-8'))
                return result.get('status') == 'success'

        except Exception as e:
            print(f"[AssetManager] HTTP add failed: {e}")
            return False

    def _delete_usd_via_http(self, prim_path: str) -> bool:
        """
        通过HTTP API删除USD asset

        Args:
            prim_path: 场景中的prim路径

        Returns:
            bool: 是否成功
        """
        url = f"{self.image_base}/asset/delete"

        payload = {
            "prim_path": prim_path
        }

        try:
            data = json.dumps(payload).encode('utf-8')
            headers = {'Content-Type': 'application/json'}
            req = urllib.request.Request(url, data=data, method='POST', headers=headers)

            with urllib.request.urlopen(req, timeout=10.0) as resp:
                result = json.loads(resp.read().decode('utf-8'))
                return result.get('status') == 'success'

        except Exception as e:
            print(f"[AssetManager] HTTP delete failed: {e}")
            return False


def main():
    """测试Asset管理器"""
    manager = AssetManager()

    # 测试解析asset类型
    test_instructions = [
        "Turn to the direction of the person.",
        "Fly to the right side of the dog",
        "Move past the car from the left side",
        "Land near the vehicle",
    ]

    print("Testing asset type parsing:")
    for instr in test_instructions:
        asset_type = manager._parse_asset_type(instr)
        print(f"  '{instr}' -> {asset_type}")

    # 测试查找asset文件
    print("\nTesting asset file search:")
    for asset_type in ["dog", "car"]:
        asset_file = manager._find_asset_file(asset_type)
        print(f"  {asset_type}: {asset_file}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
USD 资产批量质检脚本 (Asset Sanity Checker)
================================================
目的：遍历所有 USD 模型，确保没有中心点偏移、缩放异常或材质损坏的烂模型。
逻辑：每次在 target_pos 放置一个不同的 USD 模型，保持相机在初始位置拍摄两帧，保存到文件夹。
"""

import os
import json
import glob
import time
import base64
import requests
from io import BytesIO
from PIL import Image

SERVER_URL = "http://127.0.0.1:8082"
TEST_JSON = "test_data.json"
ASSET_ROOT = "/home/user/vla/starVLA/eval_system/new_asset" # 你的 USD 素材库
OUTPUT_DIR = "./asset_inspection_output"

def check_server():
    try:
        r = requests.get(f"{SERVER_URL}/health", timeout=5)
        return r.status_code == 200
    except:
        return False

def render_asset(pos, euler, instruction, target_pos, usd_path, save_prefix):
    """请求服务器重置并渲染特定资产"""
    # 1. 强制重置场景并加载指定的 USD 资产
    reset_payload = {
        "slots": [{
            "slot_id": 0,
            "position": pos,
            "euler_rad": euler,
            "euler_order": "xyz",
            "instruction": instruction,
            "target_position": target_pos,
            "asset_path": usd_path
        }]
    }
    
    r = requests.post(f"{SERVER_URL}/batch_reset", json=reset_payload)
    if r.status_code != 200:
        print(f"❌ 加载资产失败 {usd_path}: {r.text}")
        return

    # 2. 连续渲染 2 帧 (因为有些物理效果或光追需要一两帧来沉淀)
    for frame_idx in range(2):
        render_payload = {
            "poses": [{
                "slot_id": 0,
                "position": pos,
                "euler_rad": euler,
                "euler_order": "xyz"
            }]
        }
        
        r = requests.post(f"{SERVER_URL}/batch_render", json=render_payload)
        if r.status_code == 200:
            b64 = r.json()[0].get('rgb', '')
            if b64:
                img = Image.open(BytesIO(base64.b64decode(b64))).convert('RGB')
                fname = f"{save_prefix}_f{frame_idx}.jpg"
                img.save(os.path.join(OUTPUT_DIR, fname), quality=85)
                print(f"  📸 保存: {fname}")

def main():
    if not os.path.exists(TEST_JSON):
        print(f"❌ 找不到测试文件: {TEST_JSON}")
        return

    if not check_server():
        print("❌ 服务器未响应，请确保 unified_sim_server_fastapi.py 正在运行！")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    with open(TEST_JSON, 'r', encoding='utf-8') as f:
        task_data = json.load(f)

    # 提取首帧数据作为机位
    ref_traj = task_data['reference']['trajectory']
    pos_0 = ref_traj[0][:3]
    euler_0 = ref_traj[0][3:6]
    
    raw_target = task_data.get('target_pos', [0.0, 0.0, 0.0])
    target_pos = [float(raw_target[0]), float(raw_target[1]), 0.0]
    
    # 获取所有的 USD 文件
    usd_files = sorted(glob.glob(os.path.join(ASSET_ROOT, "*.usd")))
    if not usd_files:
        print(f"❌ 在 {ASSET_ROOT} 下找不到任何 .usd 文件！请检查路径。")
        return

    print("\n" + "="*50)
    print(f"🚀 开始 USD 资产逐个质检 (共 {len(usd_files)} 个模型)")
    print(f"相机坐标: {pos_0}")
    print(f"放置坐标: {target_pos}")
    print("="*50)

    for idx, usd_path in enumerate(usd_files):
        asset_name = os.path.basename(usd_path).replace(".usd", "")
        print(f"\n[{idx+1}/{len(usd_files)}] 正在检查资产: {asset_name}")
        
        # 传入带有类别名字的伪指令 (为了符合后端的解析防护)，同时传入绝对路径
        instruction = f"Navigate to the {asset_name.split('_')[0]}" 
        
        render_asset(pos_0, euler_0, instruction, target_pos, usd_path, asset_name)

    print("\n" + "="*50)
    print("✅ 全部资产遍历质检完成！")
    print(f"请打开目录: {os.path.abspath(OUTPUT_DIR)} 检查是否有模型悬空、大小离谱、或材质缺失。")

if __name__ == "__main__":
    main()
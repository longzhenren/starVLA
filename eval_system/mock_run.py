#!/usr/bin/env python3
"""
Mock Eval 验证脚本
================================================
目的：不加载任何 AI 模型，直接使用 JSON 中的 reference.trajectory 走完整个流程。
"""

import os
import json
import time
import base64
import requests
import numpy as np
from io import BytesIO
from PIL import Image

SERVER_URL = "http://127.0.0.1:8082"
TEST_JSON = "test_data.json" 
OUTPUT_DIR = "./mock_eval_output"

def check_server():
    try:
        r = requests.get(f"{SERVER_URL}/health", timeout=5)
        if r.status_code == 200:
            return True
    except:
        pass
    return False

def main():
    if not os.path.exists(TEST_JSON):
        print(f"❌ 找不到测试文件: {TEST_JSON}")
        return

    print(f"🔍 检查服务器连接 {SERVER_URL} ...")
    if not check_server():
        print("❌ 服务器未响应，请确保 unified_sim_server_fastapi.py 正在运行！")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    with open(TEST_JSON, 'r', encoding='utf-8') as f:
        task_data = json.load(f)

    instruction = task_data.get('instruction_unified', task_data.get('instruction', ''))
    use_obj = task_data.get('use_obj', 0)
    
    # 🚨 强制下压 Z 轴为 0.0，杜绝物体在天上飘
    raw_target = task_data.get('target_pos', [0.0, 0.0, 0.0])
    target_pos = [float(raw_target[0]), float(raw_target[1]), 0.0]

    ref_traj = task_data['reference']['trajectory']
    total_steps = len(ref_traj)

    print("\n" + "="*50)
    print("🚀 开始 Mock Eval 渲染测试")
    print("="*50)
    print(f"指令 : {instruction}")
    print(f"物体 : {'启用' if use_obj else '不启用'} | 目标坐标(强制Z=0): {target_pos}")
    print(f"帧数 : {total_steps} 帧")
    print("="*50)

    print("\n[1/3] 初始化槽位与放置物体...")
    reset_req = {
        "slots": [{
            "slot_id": 0,
            "position": ref_traj[0][:3],
            "euler_rad": ref_traj[0][3:6],
            "euler_order": "xyz",
            "mount_rotation": [0.0, 0.0, 180.0],
            "instruction": instruction if use_obj else "",
            "target_position": target_pos
        }]
    }
    
    r = requests.post(f"{SERVER_URL}/batch_reset", json=reset_req)
    if r.status_code != 200:
        print(f"❌ 重置失败: {r.text}")
        return
    print("✅ 场景重置成功，物体已放置。")

    print(f"\n[2/3] 开始逐帧渲染 (共 {total_steps} 帧)...")
    for step, pt in enumerate(ref_traj):
        pos = pt[:3]
        euler = pt[3:6]

        render_req = {
            "poses": [{
                "slot_id": 0,
                "position": pos,
                "euler_rad": euler,
                "euler_order": "xyz",
                "mount_rotation": [0.0, 0.0, 180.0],
            }]
        }

        r = requests.post(f"{SERVER_URL}/batch_render", json=render_req)
        
        if r.status_code != 200:
            print(f"❌ 渲染报错 at step {step}: {r.text}")
            break

        res_data = r.json()
        img_b64 = res_data[0].get('rgb', '')
        
        if img_b64:
            img_data = base64.b64decode(img_b64)
            img = Image.open(BytesIO(img_data)).convert('RGB')
            img_path = os.path.join(OUTPUT_DIR, f"step_{step:03d}.jpg")
            img.save(img_path, quality=85)
            
            print(f"  📸 保存帧 {step:03d}/{total_steps} | 坐标: [{pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}] | Yaw: {euler[2]:.2f}")

    print("\n[3/3] 渲染结束！")
    print(f"✅ 所有图像已保存至: {os.path.abspath(OUTPUT_DIR)}")

if __name__ == "__main__":
    main()
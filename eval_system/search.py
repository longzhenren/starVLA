# #!/usr/bin/env python3
# """
# 大幅度姿态分解验证脚本 (Large Rotation Sequence Test)
# ================================================
# 固定无人机位置，分别进行 $\pm30^\circ$ 的大幅度 Pitch, Yaw, Roll 运动。
# 用于彻底排除轴向混淆和旋转序列错误。
# """

# import os
# import math
# import base64
# import requests
# from io import BytesIO
# from PIL import Image

# SERVER_URL = "http://127.0.0.1:8082"
# OUTPUT_DIR = "./large_rotation_test"

# def render_frame(pos, euler, order, instruction="", target_pos=[0,0,0], is_reset=False):
#     payload = {
#         "slot_id": 0,
#         "position": pos,
#         "euler_rad": euler,
#         "euler_order": order,
#         "mount_rotation": [0.0, 0.0, 0.0] # 保持 0，测试纯净映射
#     }
    
#     if is_reset:
#         req = {"slots": [payload]}
#         payload["instruction"] = instruction
#         payload["target_position"] = target_pos
#         try:
#             r = requests.post(f"{SERVER_URL}/batch_reset", json=req)
#             return r.status_code == 200
#         except:
#             return False
#     else:
#         req = {"poses": [payload]}
#         try:
#             r = requests.post(f"{SERVER_URL}/batch_render", json=req)
#             if r.status_code == 200:
#                 b64 = r.json()[0].get('rgb', '')
#                 if b64:
#                     return Image.open(BytesIO(base64.b64decode(b64))).convert('RGB')
#         except:
#             return None
#     return None

# def main():
#     os.makedirs(OUTPUT_DIR, exist_ok=True)

#     try:
#         r = requests.get(f"{SERVER_URL}/health", timeout=5)
#         if r.status_code != 200: raise Exception
#     except:
#         print("❌ 服务器未响应，请确保 unified_sim_server_fastapi.py 正在运行！")
#         return

#     # 基准数据 (你的 JSON 首帧)
#     pos_0 = [-117.54157, -1.51672, 1.5]
#     base_yaw = 2.3583260449138472
#     target_pos = [-113.72869210178375, 2.2799377320495244, 0.0]
#     instruction = "Move to a position 2.5 meters from the dog"

#     # 构造体操轨迹
#     trajectory = []
    
#     # [阶段 1]: 纯 Pitch (俯仰) 运动 -> 预期画面：上下点头
#     for i in range(21):
#         deg = 30.0 * math.sin(i / 20.0 * 2 * math.pi)
#         trajectory.append({"name": "Pitch", "euler": [0.0, math.radians(deg), base_yaw]})

#     # [阶段 2]: 纯 Yaw (偏航) 运动 -> 预期画面：左右摇头
#     for i in range(21):
#         deg = 30.0 * math.sin(i / 20.0 * 2 * math.pi)
#         trajectory.append({"name": "Yaw", "euler": [0.0, 0.0, base_yaw + math.radians(deg)]})

#     # [阶段 3]: 纯 Roll (滚转) 运动 -> 预期画面：左右侧倾 (转动脖子)
#     for i in range(21):
#         deg = 30.0 * math.sin(i / 20.0 * 2 * math.pi)
#         trajectory.append({"name": "Roll", "euler": [math.radians(deg), 0.0, base_yaw]})

#     # 你挑选出的候选序列
#     candidate_orders = ['ZYX', 'zyx', 'YZX', 'yzx', 'XYZ', 'xyz']

#     print("\n" + "="*50)
#     print("🚀 开始执行 大幅度分解动作测试")
#     print(f"每种序列将渲染 {len(trajectory)} 帧。")
#     print("="*50)

#     for order in candidate_orders:
#         seq_dir = os.path.join(OUTPUT_DIR, f"Seq_{order}")
#         os.makedirs(seq_dir, exist_ok=True)
#         print(f"\n▶️ 正在测试序列 [{order}] ...")
        
#         # 重置场景并放狗
#         render_frame(pos_0, trajectory[0]['euler'], order, instruction, target_pos, is_reset=True)
        
#         for step, frame in enumerate(trajectory):
#             img = render_frame(pos_0, frame['euler'], order)
#             if img:
#                 # 文件名格式: 00_Pitch_30deg.jpg 方便你查看
#                 euler_deg = [math.degrees(a) for a in frame['euler']]
#                 fname = f"{step:02d}_{frame['name']}_R{int(euler_deg[0])}_P{int(euler_deg[1])}_Y{int(euler_deg[2])}.jpg"
#                 img.save(os.path.join(seq_dir, fname), quality=90)
#                 print(f"\r  -> 渲染进度: {step+1}/{len(trajectory)} | 当前动作: {frame['name']}", end="", flush=True)

#         print(f"\n  ✅ [{order}] 保存至: {seq_dir}")

#     print("\n" + "="*50)
#     print("🎉 极限动作测试完成！")
#     print(f"请去目录 {os.path.abspath(OUTPUT_DIR)} 下翻看。")
#     print("标准答案特征：")
#     print(" 1. 前 21 帧 (Pitch) 必须是上下点头 (看天/看地)。")
#     print(" 2. 中 21 帧 (Yaw) 必须是左右摇头 (看左边风景/看右边狗)。")
#     print(" 3. 后 21 帧 (Roll) 必须是画面倾斜侧翻。")
#     print("只要找到完全符合这三点的，那个字母序列就是 100% 正确的映射！")

# if __name__ == "__main__":
#     main()
#!/usr/bin/env python3
"""
端到端管线验证脚本 (Benchmark Eval Pipeline)
================================================
目的：不加载 AI 模型，直接使用指定的完整轨迹走完整个评估流程。
验证：
1. 目标物体放置逻辑是否生效。
2. ZYX 欧拉角序列在连续运动中是否正确。
3. 图片保存与轨迹记录格式是否与真实 Eval 完全一致。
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
OUTPUT_DIR = "./benchmark_output"

def check_server():
    try:
        r = requests.get(f"{SERVER_URL}/health", timeout=5)
        return r.status_code == 200
    except:
        return False

# =====================================================================
# 复用真实的 TaskSlot 逻辑 (剥离大模型预测部分)
# =====================================================================
class MockTaskSlot:
    def __init__(self, slot_id, task_file, task_data, record_root):
        self.slot_id = slot_id
        self.task_file = task_file
        self.fname = os.path.basename(task_file)
        
        # 适配字典结构
        if not isinstance(task_data, dict):
            raise ValueError(f"JSON 数据格式不合法 (应为 Dict): {self.fname}")

        self.instruction = task_data.get('instruction_unified', task_data.get('instruction', ''))
        
        # 真实轨迹数据 (已转换为 m 和 rad)
        self.ref_traj = np.array(task_data['reference']['trajectory'])
        self.T = len(self.ref_traj)
        
        self.use_obj = task_data.get('use_obj', 0)
        
        # 目标位置强制 Z=0
        raw_target = task_data.get('target_pos', [0.0, 0.0, 0.0])
        if len(raw_target) >= 2:
            self.target_pos = np.array([raw_target[0], raw_target[1], 0.0])
        else:
            self.target_pos = np.array([0.0, 0.0, 0.0])

        # 初始化为第 0 帧
        self.pos = self.ref_traj[0, :3].copy()
        self.euler = self.ref_traj[0, 3:6].copy()
        
        self.pred_trajectory = [np.concatenate([self.pos, self.euler]).copy()]
        self.step = 0

        self.record_root = record_root
        self.image_save_dir = None
        if self.record_root:
            task_name = os.path.splitext(self.fname)[0]
            self.image_save_dir = os.path.join(self.record_root, task_name)
            os.makedirs(self.image_save_dir, exist_ok=True)

    def is_complete(self):
        return self.step >= self.T - 1

    def get_reset_config(self):
        cfg = {
            'slot_id': self.slot_id,
            'position': self.pos.tolist(),
            'euler_rad': self.euler.tolist(),
            'euler_order': 'xyz',
            'mount_rotation': [0.0, 0.0, 180.0]
        }
        if self.use_obj:
            cfg['instruction'] = self.instruction
            cfg['target_position'] = self.target_pos.tolist()
        return cfg

    def get_render_pose(self):
        return {
            'slot_id': self.slot_id,
            'position': self.pos.tolist(),
            'euler_rad': self.euler.tolist(),
            'euler_order': 'xyz',
            'mount_rotation': [0.0, 0.0, 180.0]
        }
    
    def record_step_image(self, image):
        if self.image_save_dir:
            img_path = os.path.join(self.image_save_dir, f"step_{self.step:03d}.jpg")
            image.save(img_path, quality=85)

    def apply_real_action(self):
        """
        Mock 逻辑：不使用模型推断的 delta，直接将状态变更为真实的下一帧
        """
        if not self.is_complete():
            self.step += 1
            self.pos = self.ref_traj[self.step, :3].copy()
            self.euler = self.ref_traj[self.step, 3:6].copy()
            self.pred_trajectory.append(np.concatenate([self.pos, self.euler]).copy())

    def get_result(self):
        pred = np.array(self.pred_trajectory)
        res = {
            'file': self.fname,
            'instruction': self.instruction,
            'T': self.T,
            'pred_trajectory': pred.tolist(),
        }

        if self.image_save_dir:
            res['record_path'] = self.image_save_dir
            res['trajectory_details'] = [
                {'step': i, 'xyz': p[:3].tolist(), 'euler': p[3:6].tolist()} 
                for i, p in enumerate(pred)
            ]
        return res

# =====================================================================
# 主函数
# =====================================================================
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

    # 实例化任务槽
    slot = MockTaskSlot(slot_id=0, task_file=TEST_JSON, task_data=task_data, record_root=OUTPUT_DIR)

    print("\n" + "="*50)
    print("🚀 开始 Benchmark Eval 渲染测试")
    print(f"指令 : {slot.instruction}")
    print(f"物体 : {'启用' if slot.use_obj else '不启用'} | 目标坐标(强制Z=0): {slot.target_pos}")
    print(f"帧数 : {slot.T} 帧")
    print("="*50)

    # 1. 发送重置请求 (加载场景和物体)
    print("\n[1/2] 初始化槽位与放置物体...")
    reset_req = {"slots": [slot.get_reset_config()]}
    
    r = requests.post(f"{SERVER_URL}/batch_reset", json=reset_req)
    if r.status_code != 200:
        print(f"❌ 重置失败: {r.text}")
        return
    print("✅ 场景重置成功。")

    # 2. 逐帧步进
    print(f"\n[2/2] 开始按真实轨迹逐帧渲染 (ZYX 序列)...")
    
    while not slot.is_complete():
        # A. 渲染当前帧
        render_req = {"poses": [slot.get_render_pose()]}
        r = requests.post(f"{SERVER_URL}/batch_render", json=render_req)
        
        if r.status_code != 200:
            print(f"❌ 渲染报错 at step {slot.step}: {r.text}")
            break

        # B. 记录图像
        res_data = r.json()
        img_b64 = res_data[0].get('rgb', '')
        if img_b64:
            img_data = base64.b64decode(img_b64)
            img = Image.open(BytesIO(img_data)).convert('RGB')
            slot.record_step_image(img)
            
            print(f"  📸 保存帧 {slot.step:03d}/{slot.T-1} | 坐标: [{slot.pos[0]:.2f}, {slot.pos[1]:.2f}, {slot.pos[2]:.2f}] | ZYX: {slot.euler}")

        # C. 模拟行动：更新到下一真实帧
        slot.apply_real_action()

    # 处理最后一帧的渲染
    render_req = {"poses": [slot.get_render_pose()]}
    r = requests.post(f"{SERVER_URL}/batch_render", json=render_req)
    res_data = r.json()
    img_b64 = res_data[0].get('rgb', '')
    if img_b64:
        img_data = base64.b64decode(img_b64)
        img = Image.open(BytesIO(img_data)).convert('RGB')
        slot.record_step_image(img)
        print(f"  📸 保存帧 {slot.step:03d}/{slot.T-1} | 坐标: [{slot.pos[0]:.2f}, {slot.pos[1]:.2f}, {slot.pos[2]:.2f}] | ZYX: {slot.euler}")

    # 保存轨迹记录 JSON
    result_data = slot.get_result()
    result_file = os.path.join(OUTPUT_DIR, f"{os.path.splitext(slot.fname)[0]}_result.json")
    with open(result_file, 'w', encoding='utf-8') as f:
        json.dump(result_data, f, indent=2)

    print("\n" + "="*50)
    print("✅ 渲染结束！")
    print(f"👉 请检查目录: {os.path.abspath(slot.image_save_dir)}")
    print(f"👉 轨迹记录已存: {os.path.abspath(result_file)}")

if __name__ == "__main__":
    main()
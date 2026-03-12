# # # #!/usr/bin/env python3
# # # """
# # # 并行闭环评估脚本 (最终封板：ZYX 序列 + 真实 Delta 统计量 + 纯数据渲染测试模式)
# # # ========================================================================
# # # 1. 强制绑定 euler_order 为 ZYX 序列。
# # # 2. 提取 Eval JSON 字典中的 target_pos，强制 Z 轴下压为 0.0。
# # # 3. [核心修复] 适配新的 stats_delta.json，正确读取 pos_p01 和 att_p01 进行反归一化。
# # # 4. 支持 --test-trajectory 模式，无需加载模型即可渲染完整轨迹以供视觉检查。
# # # """

# # # import os, sys, json, time, glob, traceback, base64, argparse, signal
# # # import numpy as np
# # # from pathlib import Path
# # # from io import BytesIO
# # # from datetime import datetime

# # # def parse_args():
# # #     p = argparse.ArgumentParser(description='并行闭环评估')
# # #     p.add_argument('--checkpoint', type=str, required=False, help='模型路径 (在 --test-trajectory 模式下非必填)')
# # #     p.add_argument('--config', type=str, default=None)
# # #     p.add_argument('--framework-code', type=str, default='starVLA-4B')
# # #     p.add_argument('--eval-data', type=str, default='eval_json_data')
# # #     p.add_argument('--results-dir', type=str, default='results')
# # #     p.add_argument('--server-url', type=str, default='http://127.0.0.1:8082')
# # #     p.add_argument('--exp-name', type=str, default=None)
# # #     p.add_argument('--max-tasks', type=int, default=0)
# # #     p.add_argument('--num-slots', type=int, default=4, help='并行任务数')
# # #     p.add_argument('--device', type=str, default='cuda:0')
# # #     p.add_argument('--save-records', action='store_true', default=True, help='是否保存每一步的图像和详细轨迹')
# # #     # 默认指向新生成的 stats_delta 文件
# # #     p.add_argument('--stats-file', type=str, required=False, default="/home/user/vla/starVLA/eval_system/stats/stats_delta_10hz.json", help='训练时生成的 stats_delta_XXhz.json 路径')
    
# # #     # 单轨迹纯渲染测试模式
# # #     p.add_argument('--test-trajectory', type=str, default=None, help='传入一个 JSON 文件路径，直接渲染该轨迹的参考位姿（无需模型）')
    
# # #     return p.parse_args()

# # # SERVER_URL = None
# # # ARGS = None
# # # SHUTDOWN = False

# # # def handle_signal(sig, frame):
# # #     global SHUTDOWN
# # #     print("\n[信号] 收到中断信号，完成当前步后保存退出...", flush=True)
# # #     SHUTDOWN = True

# # # signal.signal(signal.SIGINT, handle_signal)
# # # signal.signal(signal.SIGTERM, handle_signal)

# # # def load_model(ckpt_dir, config_path, framework_code_dir, device):
# # #     sys.path.insert(0, framework_code_dir)
# # #     os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

# # #     import torch
# # #     from omegaconf import OmegaConf
# # #     from peft import PeftModel

# # #     if config_path:
# # #         cfg = OmegaConf.load(config_path)
# # #     else:
# # #         cfg = OmegaConf.load(os.path.join(ckpt_dir, 'config.yaml'))

# # #     framework_name = cfg.framework.name
# # #     action_dim = cfg.framework.action_model.action_dim
# # #     print(f"[模型] 框架={framework_name}, action_dim={action_dim}", flush=True)

# # #     from starVLA.model.framework import build_framework
# # #     model = build_framework(cfg)

# # #     lora_path = os.path.join(ckpt_dir, 'lora_adapter')
# # #     if os.path.exists(lora_path):
# # #         print(f"[模型] 加载 LoRA: {lora_path}", flush=True)
# # #         model.qwen_vl_interface.model = PeftModel.from_pretrained(
# # #             model.qwen_vl_interface.model, lora_path)
# # #         model.qwen_vl_interface.model = model.qwen_vl_interface.model.merge_and_unload()

# # #     weights_path = os.path.join(ckpt_dir, 'trainable_weights.pt')
# # #     if os.path.exists(weights_path):
# # #         print(f"[模型] 加载权重: {weights_path}", flush=True)
# # #         weights = torch.load(weights_path, map_location='cpu', weights_only=False)
# # #         if 'action_model' in weights:
# # #             model.action_model.load_state_dict(weights['action_model'])
# # #         else:
# # #             model.load_state_dict(weights, strict=False)

# # #     model.eval()
# # #     model.to(device)
# # #     return model, cfg, action_dim, framework_name

# # # # =====================================================================
# # # # 动作反归一化模块 (Denormalization) 适配 Delta 统计量
# # # # =====================================================================
# # # class ActionDenormalizer:
# # #     def __init__(self, stats_path):
# # #         with open(stats_path, 'r') as f:
# # #             stats = json.load(f)
            
# # #         # 🚨 提取基于 Position Delta 的统计量
# # #         self.pos_p01 = np.array(stats['pos_p01'], dtype=np.float32)
# # #         self.pos_p99 = np.array(stats['pos_p99'], dtype=np.float32)
# # #         self.pos_denom = self.pos_p99 - self.pos_p01
# # #         self.pos_denom = np.where(self.pos_denom < 1e-8, 1e-8, self.pos_denom)

# # #         # 🚨 提取基于 Attitude Delta 的统计量
# # #         self.att_p01 = np.array(stats['att_p01'], dtype=np.float32)
# # #         self.att_p99 = np.array(stats['att_p99'], dtype=np.float32)
# # #         self.att_denom = self.att_p99 - self.att_p01
# # #         self.att_denom = np.where(self.att_denom < 1e-8, 1e-8, self.att_denom)
        
# # #     def denormalize(self, action_pred):
# # #         """
# # #         action_pred: [H, 6] 或 [6] (假设包含了 xyz 和 euler 的差值)
# # #         模型输出的归一化公式是: y = 2 * (x - p01) / (p99 - p01) - 1
# # #         反推真实物理值: x = (y + 1) / 2 * (p99 - p01) + p01
# # #         """
# # #         act = action_pred[0] if action_pred.ndim == 2 else action_pred
        
# # #         # 反解 Position Delta
# # #         norm_pos = act[0:3]
# # #         real_pos_delta = (norm_pos + 1.0) / 2.0 * self.pos_denom + self.pos_p01
        
# # #         # 反解 Attitude Delta
# # #         norm_att = act[3:6]
# # #         real_euler_delta = (norm_att + 1.0) / 2.0 * self.att_denom + self.att_p01
        
# # #         return np.concatenate([real_pos_delta, real_euler_delta])

# # # import requests
# # # from PIL import Image

# # # def server_health(retries=3):
# # #     for _ in range(retries):
# # #         try:
# # #             r = requests.get(f"{SERVER_URL}/health", timeout=10)
# # #             d = r.json()
# # #             return d.get('status') == 'ok', d.get('num_slots', 1)
# # #         except:
# # #             time.sleep(2)
# # #     return False, 0

# # # def server_batch_render(poses):
# # #     r = requests.post(f"{SERVER_URL}/batch_render", json={'poses': poses}, timeout=120)
# # #     data = r.json()
# # #     if isinstance(data, dict) and 'error' in data:
# # #         raise RuntimeError(f"批量渲染错误: {data['error']}")
# # #     images = []
# # #     for item in data:
# # #         raw = base64.b64decode(item['rgb'])
# # #         img = Image.open(BytesIO(raw)).convert('RGB')
# # #         images.append(img)
# # #     return images

# # # def server_batch_reset(slot_configs):
# # #     r = requests.post(f"{SERVER_URL}/batch_reset", json={'slots': slot_configs}, timeout=120)
# # #     return r.json()

# # # def compute_ate(pred, ref):
# # #     n = min(len(pred), len(ref))
# # #     return float(np.mean(np.linalg.norm(pred[:n, :3] - ref[:n, :3], axis=1)))

# # # def compute_fde(pred, ref):
# # #     n = min(len(pred), len(ref))
# # #     return float(np.linalg.norm(pred[n-1, :3] - ref[n-1, :3]))

# # # def compute_ndtw(pred, ref):
# # #     pp, rp = pred[:, :3], ref[:, :3]
# # #     n, m = len(pp), len(rp)
# # #     cost = np.full((n+1, m+1), np.inf)
# # #     cost[0, 0] = 0.0
# # #     for i in range(1, n+1):
# # #         for j in range(1, m+1):
# # #             d = np.linalg.norm(pp[i-1] - rp[j-1])
# # #             cost[i, j] = d + min(cost[i-1, j], cost[i, j-1], cost[i-1, j-1])
# # #     dtw = cost[n, m]
# # #     rl = np.sum(np.linalg.norm(np.diff(rp, axis=0), axis=1))
# # #     if rl < 1e-6: rl = 1.0
# # #     return float(np.exp(-dtw / (rl * max(n, m))))

# # # class TaskSlot:
# # #     def __init__(self, slot_id, task_file, task_data, denormalizer=None, record_root=None):
# # #         self.slot_id = slot_id
# # #         self.task_file = task_file
# # #         self.fname = os.path.basename(task_file)
# # #         self.denormalizer = denormalizer
        
# # #         if not isinstance(task_data, dict):
# # #             raise ValueError(f"JSON 数据格式不合法 (应为 Dict): {self.fname}")

# # #         self.instruction = task_data.get('instruction_unified', task_data.get('instruction', ''))
        
# # #         self.ref_traj = np.array(task_data['reference']['trajectory'])
# # #         self.T = len(self.ref_traj)
        
# # #         self.use_obj = task_data.get('use_obj', 0)
        
# # #         raw_target = task_data.get('target_pos', [0.0, 0.0, 0.0])
# # #         if len(raw_target) >= 2:
# # #             self.target_pos = np.array([raw_target[0], raw_target[1], 0.0])
# # #         else:
# # #             self.target_pos = np.array([0.0, 0.0, 0.0])

# # #         self.pos = self.ref_traj[0, :3].copy()
# # #         self.euler = self.ref_traj[0, 3:6].copy()
        
# # #         self.pred_trajectory = [np.concatenate([self.pos, self.euler]).copy()]
# # #         self.step = 0

# # #         self.record_root = record_root
# # #         self.image_save_dir = None
# # #         if self.record_root:
# # #             task_name = os.path.splitext(self.fname)[0]
# # #             self.image_save_dir = os.path.join(self.record_root, task_name)
# # #             os.makedirs(self.image_save_dir, exist_ok=True)

# # #     def is_complete(self):
# # #         return self.step >= self.T - 1

# # #     def get_reset_config(self):
# # #         cfg = {
# # #             'slot_id': self.slot_id,
# # #             'position': self.pos.tolist(),
# # #             'euler_rad': self.euler.tolist(),
# # #             'euler_order': 'ZYX',   # 🚨 强制绑定 ZYX
# # #             'mount_rotation': [0.0, 0.0, 0.0]
# # #         }
# # #         if self.use_obj:
# # #             cfg['instruction'] = self.instruction
# # #             cfg['target_position'] = self.target_pos.tolist()
# # #         return cfg

# # #     def get_render_pose(self):
# # #         return {
# # #             'slot_id': self.slot_id,
# # #             'position': self.pos.tolist(),
# # #             'euler_rad': self.euler.tolist(),
# # #             'euler_order': 'ZYX',   # 🚨 强制绑定 ZYX
# # #             'mount_rotation': [0.0, 0.0, 0.0]
# # #         }
    
# # #     def record_step_image(self, image):
# # #         if self.image_save_dir:
# # #             img_path = os.path.join(self.image_save_dir, f"step_{self.step:03d}.jpg")
# # #             image.save(img_path, quality=85)

# # #     def apply_action(self, model_output_action):
# # #         """模型推理时调用：累加反归一化后的 Delta 量"""
# # #         real_action = self.denormalizer.denormalize(model_output_action)
        
# # #         self.pos = self.pos + real_action[0:3]
# # #         self.euler = self.euler + real_action[3:6]
        
# # #         self.euler = (self.euler + np.pi) % (2 * np.pi) - np.pi
        
# # #         self.pred_trajectory.append(np.concatenate([self.pos, self.euler]).copy())
# # #         self.step += 1

# # #     def apply_real_action(self):
# # #         """测试模式调用：直接跳转到真实的下一帧，不经过模型和反归一化"""
# # #         if not self.is_complete():
# # #             self.step += 1
# # #             self.pos = self.ref_traj[self.step, :3].copy()
# # #             self.euler = self.ref_traj[self.step, 3:6].copy()
# # #             self.pred_trajectory.append(np.concatenate([self.pos, self.euler]).copy())

# # #     def get_result(self):
# # #         pred = np.array(self.pred_trajectory)
# # #         ate = compute_ate(pred, self.ref_traj)
# # #         fde = compute_fde(pred, self.ref_traj)
# # #         ndtw = compute_ndtw(pred, self.ref_traj)
        
# # #         res = {
# # #             'file': self.fname,
# # #             'instruction': self.instruction,
# # #             'T': self.T,
# # #             'ate': ate, 'fde': fde, 'ndtw': ndtw,
# # #             'pred_trajectory': pred.tolist(),
# # #             'ref_trajectory': self.ref_traj.tolist(),
# # #         }

# # #         if self.image_save_dir:
# # #             res['record_path'] = self.image_save_dir
# # #             res['trajectory_details'] = [
# # #                 {'step': i, 'xyz': p[:3].tolist(), 'euler': p[3:6].tolist()} 
# # #                 for i, p in enumerate(pred)
# # #             ]
# # #         return res

# # # # =====================================================================
# # # # 纯渲染测试模式 (Dry-Run / Benchmark)
# # # # =====================================================================
# # # def run_test_trajectory(json_path):
# # #     print(f"\n[测试模式] 开始加载纯轨迹渲染测试: {json_path}")
    
# # #     try:
# # #         with open(json_path, 'r', encoding='utf-8') as f:
# # #             task_data = json.load(f)
# # #     except Exception as e:
# # #         print(f"❌ 无法读取文件 {json_path}: {e}")
# # #         return

# # #     output_dir = "./test_trajectory_output"
# # #     os.makedirs(output_dir, exist_ok=True)
    
# # #     # 实例化任务槽 (测试模式下不需要 denormalizer)
# # #     slot = TaskSlot(slot_id=0, task_file=json_path, task_data=task_data, denormalizer=None, record_root=output_dir)

# # #     print(f"指令: {slot.instruction}")
# # #     print(f"目标位置(Z强制为0): {slot.target_pos} | 启用物体: {slot.use_obj}")
# # #     print(f"轨迹总帧数: {slot.T}")
# # #     print("-" * 50)

# # #     print("正在初始化场景与资产...")
# # #     r = requests.post(f"{SERVER_URL}/batch_reset", json={"slots": [slot.get_reset_config()]})
# # #     if r.status_code != 200:
# # #         print(f"❌ 场景重置失败: {r.text}")
# # #         return
    
# # #     print("开始逐帧渲染真实轨迹 (Ground Truth)...")
# # #     while not slot.is_complete():
# # #         req = {"poses": [slot.get_render_pose()]}
# # #         r = requests.post(f"{SERVER_URL}/batch_render", json=req)
        
# # #         if r.status_code == 200:
# # #             b64 = r.json()[0].get('rgb', '')
# # #             if b64:
# # #                 img = Image.open(BytesIO(base64.b64decode(b64))).convert('RGB')
# # #                 slot.record_step_image(img)
# # #                 print(f"\r  📸 保存帧 {slot.step:03d}/{slot.T-1} | Pos: [{slot.pos[0]:.2f}, {slot.pos[1]:.2f}, {slot.pos[2]:.2f}]", end="", flush=True)
# # #         else:
# # #             print(f"\n❌ 渲染失败 at frame {slot.step}")
# # #             break
            
# # #         slot.apply_real_action()

# # #     # 渲染最后一帧
# # #     req = {"poses": [slot.get_render_pose()]}
# # #     r = requests.post(f"{SERVER_URL}/batch_render", json=req)
# # #     if r.status_code == 200 and r.json()[0].get('rgb', ''):
# # #         img = Image.open(BytesIO(base64.b64decode(r.json()[0]['rgb']))).convert('RGB')
# # #         slot.record_step_image(img)
# # #         print(f"\r  📸 保存帧 {slot.step:03d}/{slot.T-1} | Pos: [{slot.pos[0]:.2f}, {slot.pos[1]:.2f}, {slot.pos[2]:.2f}]", end="", flush=True)

# # #     print(f"\n✅ 测试轨迹渲染完成！请前往查看: {os.path.abspath(slot.image_save_dir)}")


# # # # =====================================================================
# # # # 并行推理主循环
# # # # =====================================================================
# # # def run_parallel_eval(model, eval_files, completed, num_slots, denormalizer, record_root):
# # #     import torch

# # #     task_queue = []
# # #     for f in eval_files:
# # #         fname = os.path.basename(f)
# # #         if fname not in completed:
# # #             task_queue.append(f)

# # #     print(f"[并行] {len(task_queue)} 个待评估任务", flush=True)
# # #     if not task_queue:
# # #         return list(completed.values()), []

# # #     results = list(completed.values())
# # #     failed = []
# # #     slots = [None] * num_slots
# # #     total_tasks = len(eval_files)
# # #     done_count = len(completed)

# # #     slots_to_reset = []
# # #     for i in range(min(num_slots, len(task_queue))):
# # #         tf = task_queue.pop(0)
# # #         with open(tf) as fh: td = json.load(fh)
# # #         slots[i] = TaskSlot(i, tf, td, denormalizer, record_root=record_root)
# # #         slots_to_reset.append(slots[i].get_reset_config())

# # #     if slots_to_reset:
# # #         server_batch_reset(slots_to_reset)

# # #     start_time = time.time()
# # #     last_save_time = time.time()
# # #     iteration = 0

# # #     while any(s is not None for s in slots):
# # #         if SHUTDOWN:
# # #             print("[并行] 收到中断，保存进度...", flush=True)
# # #             break

# # #         active = [(i, s) for i, s in enumerate(slots) if s is not None]
# # #         if not active: break

# # #         try:
# # #             poses = [s.get_render_pose() for _, s in active]
# # #             images = server_batch_render(poses)

# # #             if record_root:
# # #                 for idx, img in enumerate(images):
# # #                     _, s = active[idx]
# # #                     s.record_step_image(img)

# # #             examples = [{'image': [img], 'lang': s.instruction}
# # #                         for (_, s), img in zip(active, images)]

# # #             with torch.no_grad():
# # #                 output = model.predict_action(examples)

# # #             actions = output.get('normalized_actions', output.get('pred_actions'))
# # #             if actions is None: actions = output
# # #             if hasattr(actions, 'cpu'): actions = actions.cpu().numpy()
# # #             if isinstance(actions, np.ndarray) and actions.ndim == 2:
# # #                 actions = actions[np.newaxis]

# # #             slots_to_reset = []
# # #             for idx, (slot_id, s) in enumerate(active):
# # #                 s.apply_action(actions[idx])

# # #                 if s.is_complete():
# # #                     result = s.get_result()
# # #                     results.append(result)
# # #                     done_count += 1
# # #                     print(f"  [{done_count}/{total_tasks}] {s.fname} | ATE={result['ate']:.4f}", flush=True)

# # #                     if task_queue:
# # #                         tf = task_queue.pop(0)
# # #                         try:
# # #                             with open(tf) as fh: td = json.load(fh)
# # #                             slots[slot_id] = TaskSlot(slot_id, tf, td, denormalizer, record_root=record_root)
# # #                             slots_to_reset.append(slots[slot_id].get_reset_config())
# # #                         except Exception as e:
# # #                             print(f"  [错误] 加载 {tf}: {e}", flush=True)
# # #                             failed.append({'file': os.path.basename(tf), 'error': str(e)})
# # #                             slots[slot_id] = None
# # #                     else:
# # #                         slots[slot_id] = None

# # #             if slots_to_reset:
# # #                 server_batch_reset(slots_to_reset)

# # #         except Exception as e:
# # #             print(f"  [错误] 批次迭代异常: {e}", flush=True)
# # #             traceback.print_exc()
            
# # #             slots_to_reset = []
# # #             for slot_id, s in active:
# # #                 if s is not None:
# # #                     print(f"  [容错] 放弃任务 {s.fname}，尝试加载下一个", flush=True)
# # #                     failed.append({'file': s.fname, 'error': f"Batch Error: {str(e)}"})
                    
# # #                     if task_queue:
# # #                         tf = task_queue.pop(0)
# # #                         try:
# # #                             with open(tf) as fh: td = json.load(fh)
# # #                             slots[slot_id] = TaskSlot(slot_id, tf, td, denormalizer, record_root=record_root)
# # #                             slots_to_reset.append(slots[slot_id].get_reset_config())
# # #                         except Exception:
# # #                             slots[slot_id] = None
# # #                     else:
# # #                         slots[slot_id] = None
            
# # #             if slots_to_reset:
# # #                 try: server_batch_reset(slots_to_reset)
# # #                 except: pass
            
# # #             time.sleep(2)
# # #             continue

# # #         iteration += 1

# # #         if time.time() - last_save_time > 30:
# # #             _save_progress(results, failed, start_time)
# # #             last_save_time = time.time()
        
# # #         if iteration % 200 == 0:
# # #             ok, _ = server_health()
# # #             if not ok:
# # #                 print("[并行] 服务器连接丢失，等待 30 秒...", flush=True)
# # #                 time.sleep(30)
# # #                 ok, _ = server_health()
# # #                 if not ok:
# # #                     print("[并行] 服务器仍不可用，为了数据安全终止脚本。", flush=True)
# # #                     break

# # #     _save_progress(results, failed, start_time)
# # #     return results, failed

# # # PROGRESS_FILE = None
# # # def _save_progress(results, failed, start_time):
# # #     if PROGRESS_FILE:
# # #         with open(PROGRESS_FILE, 'w') as f:
# # #             json.dump({
# # #                 'results': results, 'failed': failed,
# # #                 'elapsed': round(time.time() - start_time, 1),
# # #                 'last_update': datetime.now().isoformat()
# # #             }, f)

# # # def main():
# # #     global SERVER_URL, ARGS, PROGRESS_FILE
# # #     ARGS = parse_args()
# # #     SERVER_URL = ARGS.server_url

# # #     print("[系统] 检查服务器...", flush=True)
# # #     ok, srv_slots = server_health()
# # #     if not ok: 
# # #         print("❌ 错误：服务器未响应，请确保 unified_sim_server_fastapi.py 正在运行！", flush=True)
# # #         sys.exit(1)

# # #     # 🚨 触发单轨迹纯渲染测试模式
# # #     if ARGS.test_trajectory:
# # #         run_test_trajectory(ARGS.test_trajectory)
# # #         return

# # #     # -------- 正常模型评估流程 --------
# # #     if not ARGS.checkpoint:
# # #         print("❌ 正常评估模式下，--checkpoint 是必填参数！")
# # #         sys.exit(1)

# # #     os.makedirs(ARGS.results_dir, exist_ok=True)
    
# # #     if not os.path.exists(ARGS.stats_file):
# # #         print(f"❌ 找不到统计量文件: {ARGS.stats_file}。无法进行反归一化！", flush=True)
# # #         sys.exit(1)
    
# # #     # 初始化最新的反归一化器
# # #     denormalizer = ActionDenormalizer(ARGS.stats_file)
# # #     print(f"✅ 成功加载反归一化参数: {ARGS.stats_file}", flush=True)
    
# # #     record_root = None
# # #     if ARGS.save_records:
# # #         exp_tag = os.path.basename(ARGS.checkpoint).replace('/', '_')
# # #         record_root = os.path.join(ARGS.results_dir, 'records', f"{ARGS.exp_name}_{exp_tag}")
# # #         os.makedirs(record_root, exist_ok=True)
# # #         print(f"✅ 图像记录已开启，保存至: {record_root}", flush=True)

# # #     exp_name = ARGS.exp_name or 'default_exp'
# # #     timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
# # #     results_file = os.path.join(ARGS.results_dir, f'eval_results_{exp_name}_{timestamp}.json')
# # #     PROGRESS_FILE = os.path.join(ARGS.results_dir, f'eval_progress_{exp_name}.json')

# # #     num_slots = min(ARGS.num_slots, srv_slots) if srv_slots > 0 else ARGS.num_slots
# # #     print(f"✅ 服务器就绪，使用 {num_slots} 个并行槽位。", flush=True)

# # #     model, cfg, _, framework_name = load_model(
# # #         ARGS.checkpoint, ARGS.config, ARGS.framework_code, ARGS.device)

# # #     all_files = sorted(glob.glob(os.path.join(ARGS.eval_data, '*.json')))
# # #     eval_files = [f for f in all_files if not f.endswith('_local.json')]
# # #     if ARGS.max_tasks > 0: eval_files = eval_files[:ARGS.max_tasks]

# # #     completed = {}
# # #     if os.path.exists(PROGRESS_FILE):
# # #         with open(PROGRESS_FILE) as f:
# # #             saved = json.load(f)
# # #         completed = {r['file']: r for r in saved.get('results', [])}
# # #         print(f"🔄 从断点恢复：{len(completed)}/{len(eval_files)} 已完成。", flush=True)

# # #     results, failed = run_parallel_eval(model, eval_files, completed, num_slots, denormalizer, record_root)

# # #     final = {
# # #         'summary': {'experiment': exp_name, 'framework': framework_name, 'completed': len(results)},
# # #         'results': results, 
# # #         'failed': failed,
# # #         'record_dir': record_root
# # #     }
# # #     with open(results_file, 'w') as f:
# # #         json.dump(final, f, indent=2)
# # #     print(f"🎉 评估完成，结果已保存至: {results_file}")

# # # if __name__ == '__main__':
# # #     main()

# # #!/usr/bin/env python3
# # """
# # 并行闭环评估脚本 (全功能最终封板 V10_Fixed - 严格坐标系与量纲对齐版)
# # ========================================================================
# # 1. 稳定的 Batch Processing 与容错状态机。
# # 2. 强制阻断框架层二次 LoRA 包裹，兼容清理后的 adapter_config.json。
# # 3. 接入 ActionDenormalizer 处理 PWVA 物理 Delta 还原，支持 6 维和 12 维。
# # 4. 强制 euler_order 为 xyz，引入新资产加载逻辑强制目标点 Z 轴贴地 (0.0)。
# # 5. 🚨 【核心修复】废弃局部的 Scipy 旋转投影，采用严格贴合 DataLoader 的全局代数差分累加。
# # 6. 引入成功率计算 (XY 距离目标点 < 0.5m)。
# # """

# # import os, sys, json, time, glob, traceback, base64, argparse, signal
# # import numpy as np
# # from pathlib import Path
# # from io import BytesIO
# # from datetime import datetime
# # from scipy.spatial.transform import Rotation as R # 核心修复依赖保留

# # # =====================================================================
# # # 命令行参数
# # # =====================================================================
# # def parse_args():
# #     p = argparse.ArgumentParser(description='并行闭环评估')
# #     p.add_argument('--checkpoint', type=str, required=False, help='模型路径 (测试模式下非必填)')
# #     p.add_argument('--config', type=str, default=None)
# #     p.add_argument('--framework-code', type=str, default='/home/amur/eval_system/starVLA-4B')
# #     p.add_argument('--eval-data', type=str, default='eval_json_data')
# #     p.add_argument('--results-dir', type=str, default='results')
# #     p.add_argument('--server-url', type=str, default='http://127.0.0.1:8082')
# #     p.add_argument('--exp-name', type=str, default=None)
# #     p.add_argument('--max-tasks', type=int, default=0)
# #     p.add_argument('--num-slots', type=int, default=4, help='并行任务数')
# #     p.add_argument('--device', type=str, default='cuda:0')
# #     p.add_argument('--save-records', action='store_true', default=True, help='保存步进图像')
# #     p.add_argument('--stats-file', type=str, required=False, 
# #                    default="/home/amur/eval_system/stats/stats_delta_10hz.json", help='反归一化统计量文件')
# #     p.add_argument('--test-trajectory', type=str, default=None, help='传入JSON文件路径，直接渲染参考轨迹')
# #     p.add_argument('--success-threshold', type=float, default=0.5, help='成功判定阈值 (XY平面距离, 单位米)')
# #     return p.parse_args()

# # # =====================================================================
# # # 全局控制
# # # =====================================================================
# # SERVER_URL = None
# # ARGS = None
# # SHUTDOWN = False

# # def handle_signal(sig, frame):
# #     global SHUTDOWN
# #     print("\n[信号] 收到中断信号，完成当前步后保存退出...", flush=True)
# #     SHUTDOWN = True

# # signal.signal(signal.SIGINT, handle_signal)
# # signal.signal(signal.SIGTERM, handle_signal)

# # # =====================================================================
# # # 模型加载 (拦截器模式 + PEFT ModuleList 绕过 + Merge)
# # # =====================================================================
# # def load_model(ckpt_dir, config_path, framework_code_dir, device):
# #     sys.path.insert(0, framework_code_dir)
# #     os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

# #     import torch
# #     from omegaconf import OmegaConf
# #     from peft import PeftModel, LoraConfig

# #     if config_path and os.path.exists(config_path):
# #         cfg = OmegaConf.load(config_path)
# #     else:
# #         cfg = OmegaConf.load(os.path.join(ckpt_dir, 'config.yaml'))

# #     framework_name = cfg.framework.name
# #     action_dim = cfg.framework.action_model.action_dim
# #     print(f"[模型] 框架={framework_name}, action_dim={action_dim}", flush=True)

# #     from starVLA.model.framework import build_framework
# #     model = build_framework(cfg)

# #     lora_path = os.path.join(ckpt_dir, 'lora_adapter')
# #     if os.path.exists(lora_path):
# #         print(f"[模型] 正在挂载 LoRA: {lora_path}", flush=True)
        
# #         l_cfg = LoraConfig.from_pretrained(lora_path)
# #         if hasattr(l_cfg, 'modules_to_save'):
# #             l_cfg.modules_to_save = None

# #         from peft import get_peft_model
# #         model.qwen_vl_interface.model = get_peft_model(model.qwen_vl_interface.model, l_cfg)

# #         lora_bin_path = os.path.join(lora_path, 'adapter_model.bin')
# #         lora_safe_path = os.path.join(lora_path, 'adapter_model.safetensors')
        
# #         state_dict = None
# #         if os.path.exists(lora_safe_path):
# #             from safetensors.torch import load_file
# #             state_dict = load_file(lora_safe_path)
# #         elif os.path.exists(lora_bin_path):
# #             import warnings
# #             with warnings.catch_warnings():
# #                 warnings.simplefilter("ignore", category=FutureWarning)
# #                 state_dict = torch.load(lora_bin_path, map_location='cpu')
            
# #         if state_dict is not None:
# #             new_state_dict = {}
# #             for k, v in state_dict.items():
# #                 new_k = k
# #                 if new_k.startswith("base_model.model.model.model."):
# #                     new_k = new_k.replace("base_model.model.model.model.", "base_model.model.model.", 1)
# #                 if new_k.endswith(".lora_A.weight"):
# #                     new_k = new_k.replace(".lora_A.weight", ".lora_A.default.weight")
# #                 if new_k.endswith(".lora_B.weight"):
# #                     new_k = new_k.replace(".lora_B.weight", ".lora_B.default.weight")
# #                 new_state_dict[new_k] = v
            
# #             load_res = model.qwen_vl_interface.model.load_state_dict(new_state_dict, strict=False)
# #             if not load_res.unexpected_keys:
# #                 print(f"[模型] ✅ 强行注入修复后的权重成功！", flush=True)
# #             else:
# #                 print(f"[模型] ⚠️ 强行注入成功，但有未匹配的键: {load_res.unexpected_keys}", flush=True)

# #         print(f"[模型] 正在合并 LoRA 权重 (merge_and_unload)...", flush=True)
# #         model.qwen_vl_interface.model = model.qwen_vl_interface.model.merge_and_unload()
# #         print(" ✅ LoRA 挂载并合并成功")

# #     weights_path = os.path.join(ckpt_dir, 'trainable_weights.pt')
# #     if os.path.exists(weights_path):
# #         print(f"[模型] 加载 Trainable Weights: {weights_path}", flush=True)
# #         weights = torch.load(weights_path, map_location='cpu', weights_only=False)
        
# #         if 'action_model' in weights:
# #             model.action_model.load_state_dict(weights['action_model'])
# #             print(" ✅ Action Model 权重加载成功")
# #             if 'projector' in weights and hasattr(model, 'projector'):
# #                 model.projector.load_state_dict(weights['projector'])
# #                 print(" ✅ Projector 权重加载成功")
# #         else:
# #             model.load_state_dict(weights, strict=False)

# #     model.eval()
# #     model.to(device)
# #     return model, cfg, action_dim, framework_name

# # # =====================================================================
# # # 反归一化模块 (支持 6维 和 12维) - 🚨 保留完美的缩放公式！
# # # =====================================================================
# # class ActionDenormalizer:
# #     """
# #     反归一化模块: 将模型输出的归一化动作还原为物理量。

# #     V2 DataLoader 的归一化策略:
# #       - dims 0-2 (Δpos):  原始物理 delta → 模型直接学习 → 无需反归一化
# #       - dims 3-5 (Δatt):  原始物理 delta → 模型直接学习 → 无需反归一化
# #       - dims 6-8 (vel):   percentile 归一化至 [-1, 1] → 需要反归一化
# #       - dims 9-11 (acc):  percentile 归一化至 [-1, 1] → 需要反归一化

# #     反归一化公式: x = (y + 1) / 2 * (p99 - p01) + p01
# #     """
# #     def __init__(self, stats_path, normalize_pos_att=False):
# #         """
# #         Args:
# #             stats_path: stats_delta_Xhz.json 路径
# #             normalize_pos_att: 是否对 pos/att 也做反归一化。
# #                 False (默认) = 当前已训练模型 (训练时 pos/att 未归一化)
# #                 True = 未来重训模型 (训练时 pos/att 也做了归一化)
# #         """
# #         with open(stats_path, 'r') as f:
# #             stats = json.load(f)

# #         self.normalize_pos_att = normalize_pos_att

# #         self.pos_p01 = np.array(stats['pos_p01'], dtype=np.float32)
# #         self.pos_p99 = np.array(stats['pos_p99'], dtype=np.float32)
# #         self.pos_denom = np.where((self.pos_p99 - self.pos_p01) < 1e-8, 1e-8, self.pos_p99 - self.pos_p01)

# #         self.att_p01 = np.array(stats['att_p01'], dtype=np.float32)
# #         self.att_p99 = np.array(stats['att_p99'], dtype=np.float32)
# #         self.att_denom = np.where((self.att_p99 - self.att_p01) < 1e-8, 1e-8, self.att_p99 - self.att_p01)

# #         # vel/acc 统计量 (兼容 linvel_p01 和 vel_p01 两种 key)
# #         self.has_vel_acc = ('linvel_p01' in stats or 'vel_p01' in stats) and \
# #                            ('linacc_p01' in stats or 'acc_p01' in stats)
# #         if self.has_vel_acc:
# #             self.vel_p01 = np.array(stats.get('linvel_p01', stats.get('vel_p01')), dtype=np.float32)
# #             self.vel_p99 = np.array(stats.get('linvel_p99', stats.get('vel_p99')), dtype=np.float32)
# #             self.vel_denom = np.where((self.vel_p99 - self.vel_p01) < 1e-8, 1e-8, self.vel_p99 - self.vel_p01)

# #             self.acc_p01 = np.array(stats.get('linacc_p01', stats.get('acc_p01')), dtype=np.float32)
# #             self.acc_p99 = np.array(stats.get('linacc_p99', stats.get('acc_p99')), dtype=np.float32)
# #             self.acc_denom = np.where((self.acc_p99 - self.acc_p01) < 1e-8, 1e-8, self.acc_p99 - self.acc_p01)
# #             print("[数据] ✅ 成功加载速度/加速度反归一化统计量")

# #         if normalize_pos_att:
# #             print("[数据] ⚠️ normalize_pos_att=True: pos/att 维度也将做反归一化 (适用于重训模型)")
# #         else:
# #             print("[数据] ℹ️ normalize_pos_att=False: pos/att 维度直接 pass-through (适用于当前模型)")

# #     def _percentile_denorm(self, normed, p01, denom):
# #         return (normed + 1.0) / 2.0 * denom + p01

# #     def denormalize(self, action_pred):
# #         act = action_pred[0] if action_pred.ndim == 2 else action_pred

# #         # dims 0-2: 位置 delta [Δx, Δy, Δz]
# #         if self.normalize_pos_att:
# #             real_pos_delta = self._percentile_denorm(act[0:3], self.pos_p01, self.pos_denom)
# #         else:
# #             real_pos_delta = act[0:3].copy()

# #         # dims 3-5: 姿态 delta [Δroll, Δpitch, Δyaw]
# #         if self.normalize_pos_att:
# #             real_euler_delta = self._percentile_denorm(act[3:6], self.att_p01, self.att_denom)
# #         else:
# #             real_euler_delta = act[3:6].copy()

# #         res = np.concatenate([real_pos_delta, real_euler_delta])

# #         # dims 6-11: vel + acc (始终需要反归一化)
# #         if len(act) >= 12 and self.has_vel_acc:
# #             real_vel = self._percentile_denorm(act[6:9], self.vel_p01, self.vel_denom)
# #             real_acc = self._percentile_denorm(act[9:12], self.acc_p01, self.acc_denom)
# #             res = np.concatenate([res, real_vel, real_acc])

# #         return res

# # # =====================================================================
# # # 服务器通信
# # # =====================================================================
# # import requests
# # from PIL import Image

# # def server_health(retries=3):
# #     for _ in range(retries):
# #         try:
# #             r = requests.get(f"{SERVER_URL}/health", timeout=10)
# #             d = r.json()
# #             return d.get('status') == 'ok', d.get('num_slots', 1)
# #         except:
# #             time.sleep(2)
# #     return False, 0

# # def server_batch_render(poses):
# #     r = requests.post(f"{SERVER_URL}/batch_render", json={'poses': poses}, timeout=20)
# #     data = r.json()
# #     if isinstance(data, dict) and 'error' in data:
# #         raise RuntimeError(f"批量渲染错误: {data['error']}")
# #     images = []
# #     for item in data:
# #         raw = base64.b64decode(item['rgb'])
# #         img = Image.open(BytesIO(raw)).convert('RGB')
# #         images.append(img)
# #     return images

# # def server_batch_reset(slot_configs):
# #     r = requests.post(f"{SERVER_URL}/batch_reset", json={'slots': slot_configs}, timeout=20)
# #     return r.json()

# # # =====================================================================
# # # 评估指标
# # # =====================================================================
# # def compute_ate(pred, ref):
# #     n = min(len(pred), len(ref))
# #     return float(np.mean(np.linalg.norm(pred[:n, :3] - ref[:n, :3], axis=1)))

# # def compute_fde(pred, ref):
# #     n = min(len(pred), len(ref))
# #     return float(np.linalg.norm(pred[n-1, :3] - ref[n-1, :3]))

# # def compute_ndtw(pred, ref):
# #     pp, rp = pred[:, :3], ref[:, :3]
# #     n, m = len(pp), len(rp)
# #     cost = np.full((n+1, m+1), np.inf)
# #     cost[0, 0] = 0.0
# #     for i in range(1, n+1):
# #         for j in range(1, m+1):
# #             d = np.linalg.norm(pp[i-1] - rp[j-1])
# #             cost[i, j] = d + min(cost[i-1, j], cost[i, j-1], cost[i-1, j-1])
# #     dtw = cost[n, m]
# #     rl = np.sum(np.linalg.norm(np.diff(rp, axis=0), axis=1))
# #     if rl < 1e-6: rl = 1.0
# #     return float(np.exp(-dtw / (rl * max(n, m))))

# # # =====================================================================
# # # 任务槽位 (Task Slot)
# # # =====================================================================
# # class TaskSlot:
# #     def __init__(self, slot_id, task_file, task_data, denormalizer=None, record_root=None, threshold=0.5):
# #         self.slot_id = slot_id
# #         self.task_file = task_file
# #         self.fname = os.path.basename(task_file)
# #         self.denormalizer = denormalizer
# #         self.threshold = threshold
        
# #         self.instruction = task_data.get('instruction_unified', task_data.get('instruction', ''))
# #         self.ref_traj = np.array(task_data['reference']['trajectory'])
        
# #         self.T_expert = len(self.ref_traj)
# #         self.max_steps = int(self.T_expert * 2.5) 
        
# #         self.use_obj = task_data.get('use_obj', 0)
# #         raw_target = task_data.get('target_pos', [0.0, 0.0, 0.0])
# #         self.target_pos = np.array([raw_target[0], raw_target[1], 0.0]) if len(raw_target) >= 2 else np.array([0.0, 0.0, 0.0])

# #         self.pos = self.ref_traj[0, :3].copy()
# #         self.euler = self.ref_traj[0, 3:6].copy()

# #         # 上一步的 pos/euler，用于计算 state 中的 delta
# #         self.prev_pos = self.pos.copy()
# #         self.prev_euler = self.euler.copy()
        
# #         self.pred_trajectory = [np.concatenate([self.pos, self.euler]).copy()]
# #         self.action_history_ensembled = [] 
# #         self.action_history_raw = []       
        
# #         self.pred_velocities = []
# #         self.pred_accelerations = []
        
# #         self.step = 0
# #         self.is_success = False
# #         self.term_reason = "Running"

# #         self.record_root = record_root
# #         self.image_save_dir = None
# #         if self.record_root:
# #             task_name = os.path.splitext(self.fname)[0]
# #             self.image_save_dir = os.path.join(self.record_root, task_name)
# #             os.makedirs(self.image_save_dir, exist_ok=True)

# #     def is_complete(self):
# #         if np.any(np.isnan(self.pos)) or np.any(np.abs(self.pos) > 20000):
# #             self.is_success = False
# #             self.term_reason = "Out_of_Bounds"
# #             return True
            
# #         if self.pos[2] < 0.05:
# #             self.is_success = False
# #             self.term_reason = "Crashed"
# #             return True
            
# #         if self.use_obj:
# #             dist = float(np.linalg.norm(self.pos[:2] - self.target_pos[:2]))
# #             if dist < self.threshold:
# #                 self.is_success = True
# #                 self.term_reason = "Success"
# #                 return True

# #         if self.step >= self.max_steps:
# #             self.is_success = False
# #             self.term_reason = "Timeout"
# #             return True

# #         return False

# #     def get_reset_config(self):
# #         cfg = {
# #             'slot_id': self.slot_id,
# #             'position': self.pos.tolist(),
# #             'euler_rad': self.euler.tolist(),
# #             'euler_order': 'xyz',
# #             'mount_rotation': [0.0, 0.0, 180.0]
# #         }
# #         if self.use_obj:
# #             cfg['instruction'] = self.instruction
# #             cfg['target_position'] = self.target_pos.tolist()
# #         return cfg

# #     def get_render_pose(self):
# #         return {
# #             'slot_id': self.slot_id,
# #             'position': self.pos.tolist(),
# #             'euler_rad': self.euler.tolist(),
# #             'euler_order': 'xyz',
# #             'mount_rotation': [0.0, 0.0, 180.0]
# #         }
    
# #     def record_step_image(self, image):
# #         if self.image_save_dir:
# #             img_path = os.path.join(self.image_save_dir, f"step_{self.step:04d}.jpg")
# #             image.save(img_path, quality=85)

# #     def build_state_vector(self, action_dim=12):
# #         """
# #         构造模型所需的 state 向量 [1, action_dim]。

# #         与 V2 Dataloader 的 _extract_component 对齐:
# #           dims 0-2: Δpos (当前 - 上一步)
# #           dims 3-5: Δeuler (当前 - 上一步)
# #           dims 6-8: vel (当前速度，eval 端无物理速度信号，填 0)
# #           dims 9-11: acc (当前加速度，eval 端无物理加速度信号，填 0)
# #         """
# #         delta_pos = self.pos - self.prev_pos
# #         delta_euler = np.array([(c - p + np.pi) % (2 * np.pi) - np.pi
# #                                 for c, p in zip(self.euler, self.prev_euler)], dtype=np.float32)
# #         state = np.zeros(action_dim, dtype=np.float32)
# #         state[0:3] = delta_pos
# #         state[3:6] = delta_euler
# #         return state.reshape(1, -1)

# #     def apply_action(self, ensembled_action, raw_action=None):
# #         """全局代数累加：模型预测的 delta 直接加到当前位姿上"""

# #         self.action_history_ensembled.append(ensembled_action.tolist())
# #         if raw_action is not None:
# #             self.action_history_raw.append(raw_action.tolist())

# #         real_action = self.denormalizer.denormalize(ensembled_action)

# #         # 保存当前位姿作为下一步的 prev
# #         self.prev_pos = self.pos.copy()
# #         self.prev_euler = self.euler.copy()

# #         global_pos_delta = real_action[0:3]
# #         global_euler_delta = real_action[3:6]
        
# #         # =============================================================
# #         # 🚨 V10 原始错误代码保留（仅注释）：
# #         # 既然 Dataloader 中 `[c - p]` 求出的是全局差值，
# #         # 我们就绝不能用 Scipy 的 current_rot 去旋转它！
# #         # current_rot = R.from_euler('xyz', self.euler)
# #         # global_pos_delta = current_rot.apply(local_pos_delta)
# #         # delta_rot = R.from_euler('xyz', local_euler_delta)
# #         # new_rot = current_rot * delta_rot
# #         # self.euler = new_rot.as_euler('xyz')
# #         # =============================================================
        
# #         # ✅ 正确做法：直接在全局坐标上进行纯粹的代数累加
# #         self.pos[0] += global_pos_delta[0]
# #         self.pos[1] += global_pos_delta[1]
# #         self.pos[2] += global_pos_delta[2]
        
# #         self.euler[0] += global_euler_delta[0]
# #         self.euler[1] += global_euler_delta[1]
# #         self.euler[2] += global_euler_delta[2]
        
# #         # 保持欧拉角在 [-pi, pi] 之间防溢出
# #         self.euler = (self.euler + np.pi) % (2 * np.pi) - np.pi
        
# #         self.pred_trajectory.append(np.concatenate([self.pos, self.euler]).copy())
        
# #         if len(real_action) >= 12:
# #             self.pred_velocities.append(real_action[6:9].tolist())
# #             self.pred_accelerations.append(real_action[9:12].tolist())
            
# #         self.step += 1

# #     def apply_real_action(self):
# #         if not self.is_complete() and self.step < self.T_expert - 1:
# #             self.step += 1
# #             self.pos = self.ref_traj[self.step, :3].copy()
# #             self.euler = self.ref_traj[self.step, 3:6].copy()
# #             self.pred_trajectory.append(np.concatenate([self.pos, self.euler]).copy())

# #     def get_result(self):
# #         pred = np.array(self.pred_trajectory)
# #         dist_to_target = float(np.linalg.norm(self.pos[:2] - self.target_pos[:2]))
        
# #         res = {
# #             'file': self.fname,
# #             'instruction': self.instruction,
# #             'T_expert': self.T_expert,
# #             'T_actual': self.step,
# #             'ate': compute_ate(pred, self.ref_traj), 
# #             'fde': compute_fde(pred, self.ref_traj), 
# #             'ndtw': compute_ndtw(pred, self.ref_traj),
# #             'dist_to_target': dist_to_target,
# #             'is_success': self.is_success,
# #             'termination_reason': self.term_reason,
# #             'pred_trajectory': pred.tolist(),
# #             'ref_trajectory': self.ref_traj.tolist(),
# #             'action_history_ensembled': self.action_history_ensembled,
# #             'action_history_raw': self.action_history_raw,
# #         }
        
# #         if self.pred_velocities:
# #             res['pred_velocities'] = self.pred_velocities
# #             res['pred_accelerations'] = self.pred_accelerations

# #         if self.image_save_dir:
# #             res['record_path'] = self.image_save_dir
# #             res['trajectory_details'] = [
# #                 {'step': i, 'xyz': p[:3].tolist(), 'euler': p[3:6].tolist()} 
# #                 for i, p in enumerate(pred)
# #             ]
# #         return res

# # # =====================================================================
# # # 纯渲染测试模式
# # # =====================================================================
# # def run_test_trajectory(json_path):
# #     print(f"\n[测试模式] 开始加载纯轨迹渲染测试: {json_path}")
# #     try:
# #         with open(json_path, 'r', encoding='utf-8') as f:
# #             task_data = json.load(f)
# #     except Exception as e:
# #         print(f"❌ 无法读取文件 {json_path}: {e}")
# #         return

# #     output_dir = "./test_trajectory_output"
# #     os.makedirs(output_dir, exist_ok=True)
# #     slot = TaskSlot(slot_id=0, task_file=json_path, task_data=task_data, denormalizer=None, record_root=output_dir)

# #     print(f"指令: {slot.instruction}")
# #     print(f"目标位置(Z强制为0): {slot.target_pos} | 启用物体: {slot.use_obj}")
# #     print(f"轨迹总帧数: {slot.T_expert}")
# #     print("-" * 50)

# #     print("正在初始化场景与资产...")
# #     r = requests.post(f"{SERVER_URL}/batch_reset", json={"slots": [slot.get_reset_config()]})
# #     if r.status_code != 200:
# #         print(f"❌ 场景重置失败: {r.text}")
# #         return
    
# #     print("开始逐帧渲染真实轨迹...")
# #     while not slot.is_complete() and slot.step < slot.T_expert - 1:
# #         req = {"poses": [slot.get_render_pose()]}
# #         r = requests.post(f"{SERVER_URL}/batch_render", json=req)
# #         if r.status_code == 200:
# #             b64 = r.json()[0].get('rgb', '')
# #             if b64:
# #                 img = Image.open(BytesIO(base64.b64decode(b64))).convert('RGB')
# #                 slot.record_step_image(img)
# #                 print(f"\r  📸 渲染帧 {slot.step:03d}/{slot.T_expert-1} | Pos: [{slot.pos[0]:.2f}, {slot.pos[1]:.2f}, {slot.pos[2]:.2f}]", end="", flush=True)
# #         else:
# #             print(f"\n❌ 渲染失败 at frame {slot.step}")
# #             break
# #         slot.apply_real_action()

# #     req = {"poses": [slot.get_render_pose()]}
# #     r = requests.post(f"{SERVER_URL}/batch_render", json=req)
# #     if r.status_code == 200 and r.json()[0].get('rgb', ''):
# #         img = Image.open(BytesIO(base64.b64decode(r.json()[0]['rgb']))).convert('RGB')
# #         slot.record_step_image(img)
# #         print(f"\r  📸 渲染帧 {slot.step:03d}/{slot.T_expert-1} | Pos: [{slot.pos[0]:.2f}, {slot.pos[1]:.2f}, {slot.pos[2]:.2f}]", end="", flush=True)
# #     print(f"\n✅ 测试轨迹渲染完成！查看: {os.path.abspath(slot.image_save_dir)}")

# # # =====================================================================
# # # 主评估循环
# # # =====================================================================
# # def run_parallel_eval(model, eval_files, completed, num_slots, denormalizer, record_root, threshold):
# #     import torch

# #     task_queue = [f for f in eval_files if os.path.basename(f) not in completed]
# #     print(f"[并行] {len(task_queue)} 个待评估任务", flush=True)
# #     if not task_queue:
# #         return list(completed.values()), []

# #     results = list(completed.values())
# #     failed = []
# #     slots = [None] * num_slots
# #     total_tasks = len(eval_files)
# #     done_count = len(completed)

# #     slots_to_reset = []
# #     for i in range(min(num_slots, len(task_queue))):
# #         tf = task_queue.pop(0)
# #         with open(tf) as fh: td = json.load(fh)
# #         slots[i] = TaskSlot(i, tf, td, denormalizer, record_root=record_root, threshold=threshold)
# #         slots_to_reset.append(slots[i].get_reset_config())

# #     if slots_to_reset:
# #         server_batch_reset(slots_to_reset)

# #     start_time = time.time()
# #     last_save_time = time.time()
# #     iteration = 0

# #     while any(s is not None for s in slots):
# #         if SHUTDOWN:
# #             print("[并行] 收到中断，保存进度...", flush=True)
# #             break

# #         active = [(i, s) for i, s in enumerate(slots) if s is not None]
# #         if not active: break

# #         try:
# #             poses = [s.get_render_pose() for _, s in active]
# #             images = server_batch_render(poses)

# #             if record_root:
# #                 for idx, img in enumerate(images):
# #                     _, s = active[idx]
# #                     s.record_step_image(img)

# #             examples = [{
# #                 'image': [img],
# #                 'lang': s.instruction,
# #                 'state': s.build_state_vector(),
# #             } for (_, s), img in zip(active, images)]

# #             with torch.no_grad():
# #                 output = model.predict_action(examples)

# #             if isinstance(output, dict):
# #                 # 优先获取框架输出的归一化值，因为 Denormalizer 是基于归一化值设计的
# #                 actions = output.get('normalized_actions', output.get('pred_actions'))
# #                 raw_actions = output.get('raw_actions', output.get('action_chunk', output.get('action_predictions', None)))
# #             else:
# #                 actions = output
# #                 raw_actions = None

# #             if actions is None: 
# #                 actions = output
            
# #             if hasattr(actions, 'cpu'): actions = actions.cpu().numpy()
# #             if raw_actions is not None and hasattr(raw_actions, 'cpu'): raw_actions = raw_actions.cpu().numpy()

# #             if isinstance(actions, np.ndarray) and actions.ndim == 2:
# #                 actions = actions[np.newaxis]
# #             if raw_actions is not None and isinstance(raw_actions, np.ndarray) and raw_actions.ndim == 2:
# #                 raw_actions = raw_actions[np.newaxis]

# #             slots_to_reset = []
# #             for idx, (slot_id, s) in enumerate(active):
# #                 raw_act = raw_actions[idx] if raw_actions is not None else None
# #                 s.apply_action(actions[idx], raw_act)

# #                 if s.is_complete():
# #                     result = s.get_result()
# #                     results.append(result)
# #                     done_count += 1
                    
# #                     status_icon = "🟢" if result['is_success'] else ("🔴" if "Timeout" in result['termination_reason'] else "💥")
# #                     print(f"  [{done_count}/{total_tasks}] {s.fname} | ATE={result['ate']:.2f} | Dist={result['dist_to_target']:.2f}m | Reason: {result['termination_reason']} {status_icon}", flush=True)

# #                     if task_queue:
# #                         tf = task_queue.pop(0)
# #                         try:
# #                             with open(tf) as fh: td = json.load(fh)
# #                             slots[slot_id] = TaskSlot(slot_id, tf, td, denormalizer, record_root=record_root, threshold=threshold)
# #                             slots_to_reset.append(slots[slot_id].get_reset_config())
# #                         except Exception as e:
# #                             print(f"  [错误] 加载 {tf}: {e}", flush=True)
# #                             failed.append({'file': os.path.basename(tf), 'error': str(e)})
# #                             slots[slot_id] = None
# #                     else:
# #                         slots[slot_id] = None

# #             if slots_to_reset:
# #                 server_batch_reset(slots_to_reset)

# #         except Exception as e:
# #             print(f"  [错误] 批次迭代异常 (触发熔断丢弃本批次): {e}", flush=True)
# #             traceback.print_exc()
            
# #             slots_to_reset = []
# #             for slot_id, s in active:
# #                 if s is not None:
# #                     failed.append({'file': s.fname, 'error': f"Batch Engine Error: {str(e)}"})
                    
# #                     if task_queue:
# #                         tf = task_queue.pop(0)
# #                         try:
# #                             with open(tf) as fh: td = json.load(fh)
# #                             slots[slot_id] = TaskSlot(slot_id, tf, td, denormalizer, record_root=record_root, threshold=threshold)
# #                             slots_to_reset.append(slots[slot_id].get_reset_config())
# #                         except Exception as load_e:
# #                             slots[slot_id] = None
# #                     else:
# #                         slots[slot_id] = None
            
# #             if slots_to_reset:
# #                 try: server_batch_reset(slots_to_reset)
# #                 except: pass 
# #             time.sleep(2)
# #             continue

# #         iteration += 1
# #         if time.time() - last_save_time > 30:
# #             _save_progress(results, failed, start_time)
# #             last_save_time = time.time()
        
# #         if iteration % 200 == 0:
# #             ok, _ = server_health()
# #             if not ok:
# #                 print("[并行] 服务器连接丢失，等待 30 秒...", flush=True)
# #                 time.sleep(30)
# #                 if not server_health()[0]:
# #                     print("[并行] 服务器仍不可用，终止脚本。", flush=True)
# #                     break

# #     _save_progress(results, failed, start_time)
# #     return results, failed

# # # =====================================================================
# # # 进度管理
# # # =====================================================================
# # PROGRESS_FILE = None
# # def _save_progress(results, failed, start_time):
# #     if PROGRESS_FILE:
# #         with open(PROGRESS_FILE, 'w') as f:
# #             json.dump({
# #                 'results': results, 'failed': failed,
# #                 'elapsed': round(time.time() - start_time, 1),
# #                 'last_update': datetime.now().isoformat()
# #             }, f)

# # # =====================================================================
# # # 主函数
# # # =====================================================================
# # def main():
# #     global SERVER_URL, ARGS, PROGRESS_FILE
# #     ARGS = parse_args()
# #     SERVER_URL = ARGS.server_url

# #     print("[系统] 检查服务器...", flush=True)
# #     ok, srv_slots = server_health()
# #     if not ok: 
# #         print("❌ 错误：服务器不可用！请确保 unified_sim_server 正在运行。", flush=True)
# #         sys.exit(1)

# #     if ARGS.test_trajectory:
# #         run_test_trajectory(ARGS.test_trajectory)
# #         return

# #     if not ARGS.checkpoint:
# #         print("❌ 正常评估模式下，--checkpoint 是必填参数！")
# #         sys.exit(1)

# #     os.makedirs(ARGS.results_dir, exist_ok=True)
    
# #     if not os.path.exists(ARGS.stats_file):
# #         print(f"❌ 找不到反归一化文件: {ARGS.stats_file}。请检查路径！", flush=True)
# #         sys.exit(1)
# #     denormalizer = ActionDenormalizer(ARGS.stats_file)
# #     print(f"✅ 反归一化参数已加载: {ARGS.stats_file}", flush=True)

# #     record_root = None
# #     if ARGS.save_records:
# #         exp_tag = os.path.basename(ARGS.checkpoint).replace('/', '_')
# #         record_root = os.path.join(ARGS.results_dir, 'records', f"{ARGS.exp_name}_{exp_tag}")
# #         os.makedirs(record_root, exist_ok=True)
# #         print(f"✅ 图像记录已开启: {record_root}", flush=True)

# #     exp_name = ARGS.exp_name or 'default_exp'
# #     timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
# #     results_file = os.path.join(ARGS.results_dir, f'eval_results_{exp_name}_{timestamp}.json')
# #     PROGRESS_FILE = os.path.join(ARGS.results_dir, f'eval_progress_{exp_name}.json')

# #     num_slots = min(ARGS.num_slots, srv_slots) if srv_slots > 0 else ARGS.num_slots
# #     print(f"✅ 服务器就绪，使用 {num_slots} 个并行槽位。", flush=True)

# #     model, cfg, _, framework_name = load_model(
# #         ARGS.checkpoint, ARGS.config, ARGS.framework_code, ARGS.device)

# #     all_files = sorted(glob.glob(os.path.join(ARGS.eval_data, '*.json')))
# #     eval_files = [f for f in all_files if not f.endswith('_local.json')]
# #     if ARGS.max_tasks > 0: eval_files = eval_files[:ARGS.max_tasks]

# #     completed = {}
# #     if os.path.exists(PROGRESS_FILE):
# #         with open(PROGRESS_FILE) as f:
# #             saved = json.load(f)
# #         completed = {r['file']: r for r in saved.get('results', [])}
# #         print(f"🔄 从断点恢复：{len(completed)}/{len(eval_files)} 已完成。", flush=True)

# #     results, failed = run_parallel_eval(model, eval_files, completed, num_slots, denormalizer, record_root, ARGS.success_threshold)
    
# #     valid_results = len(results)
# #     avg_ate = sum(r['ate'] for r in results) / valid_results if valid_results else 0.0
# #     avg_fde = sum(r['fde'] for r in results) / valid_results if valid_results else 0.0
# #     avg_ndtw = sum(r['ndtw'] for r in results) / valid_results if valid_results else 0.0
    
# #     success_count = sum(1 for r in results if r.get('is_success', False))
# #     success_rate = (success_count / valid_results * 100) if valid_results else 0.0

# #     final = {
# #         'summary': {
# #             'experiment': exp_name, 
# #             'framework': framework_name, 
# #             'completed': valid_results,
# #             'failed': len(failed),
# #             'avg_ate': avg_ate,
# #             'avg_fde': avg_fde,
# #             'avg_ndtw': avg_ndtw,
# #             'success_rate_percent': success_rate,
# #             'success_threshold_m': ARGS.success_threshold
# #         },
# #         'results': results, 
# #         'failed': failed,
# #         'record_dir': record_root
# #     }
    
# #     with open(results_file, 'w') as f:
# #         json.dump(final, f, indent=2)
        
# #     print("\n" + "=" * 50)
# #     print(f" 📊 评估完成汇总: {exp_name}")
# #     print("=" * 50)
# #     print(f" 🎯 成功率 (距离<{ARGS.success_threshold}m): {success_rate:.1f}% ({success_count}/{valid_results})")
# #     print(f" 📏 平均 ATE:  {avg_ate:.4f}")
# #     print(f" 📍 平均 FDE:  {avg_fde:.4f}")
# #     print(f" 🧬 平均 nDTW: {avg_ndtw:.4f}")
# #     print(f" ❌ 失败任务数: {len(failed)}")
# #     print(f"\n 🎉 结果已保存至: {results_file}")
# #     print("=" * 50)

# # if __name__ == '__main__':
# #     main()
# #!/usr/bin/env python3
# """
# 并行闭环评估脚本 (全功能最终封板 V10_Fixed - 严格坐标系与量纲对齐版)
# ========================================================================
# 1. 稳定的 Batch Processing 与容错状态机。
# 2. 强制阻断框架层二次 LoRA 包裹，兼容清理后的 adapter_config.json。
# 3. 接入 ActionDenormalizer 处理 PWVA 物理 Delta 还原，支持 6 维和 12 维。
# 4. 强制 euler_order 为 xyz，引入新资产加载逻辑强制目标点 Z 轴贴地 (0.0)。
# 5. 🚨 【核心修复】废弃局部的 Scipy 旋转投影，采用严格贴合 DataLoader 的全局代数差分累加。
# 6. 引入成功率计算 (XY 距离目标点 < 0.5m)。
# """

# import os, sys, json, time, glob, traceback, base64, argparse, signal
# import numpy as np
# from pathlib import Path
# from io import BytesIO
# from datetime import datetime
# from scipy.spatial.transform import Rotation as R # 核心修复依赖保留

# # =====================================================================
# # 命令行参数
# # =====================================================================
# def parse_args():
#     p = argparse.ArgumentParser(description='并行闭环评估')
#     p.add_argument('--checkpoint', type=str, required=False, help='模型路径 (测试模式下非必填)')
#     p.add_argument('--config', type=str, default=None)
#     p.add_argument('--framework-code', type=str, default='/home/amur/eval_system/starVLA-4B')
#     p.add_argument('--eval-data', type=str, default='eval_json_data')
#     p.add_argument('--results-dir', type=str, default='results')
#     p.add_argument('--server-url', type=str, default='http://127.0.0.1:8082')
#     p.add_argument('--exp-name', type=str, default=None)
#     p.add_argument('--max-tasks', type=int, default=0)
#     p.add_argument('--num-slots', type=int, default=4, help='并行任务数')
#     p.add_argument('--device', type=str, default='cuda:0')
#     p.add_argument('--save-records', action='store_true', default=True, help='保存步进图像')
#     p.add_argument('--stats-file', type=str, required=False, 
#                    default="/home/amur/eval_system/stats/stats_delta_10hz.json", help='反归一化统计量文件')
#     p.add_argument('--test-trajectory', type=str, default=None, help='传入JSON文件路径，直接渲染参考轨迹')
#     p.add_argument('--success-threshold', type=float, default=0.5, help='成功判定阈值 (XY平面距离, 单位米)')
#     return p.parse_args()

# # =====================================================================
# # 全局控制
# # =====================================================================
# SERVER_URL = None
# ARGS = None
# SHUTDOWN = False

# def handle_signal(sig, frame):
#     global SHUTDOWN
#     print("\n[信号] 收到中断信号，完成当前步后保存退出...", flush=True)
#     SHUTDOWN = True

# signal.signal(signal.SIGINT, handle_signal)
# signal.signal(signal.SIGTERM, handle_signal)

# # =====================================================================
# # 模型加载 (拦截器模式 + PEFT ModuleList 绕过 + Merge)
# # =====================================================================
# def load_model(ckpt_dir, config_path, framework_code_dir, device):
#     sys.path.insert(0, framework_code_dir)
#     os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

#     import torch
#     from omegaconf import OmegaConf
#     from peft import PeftModel, LoraConfig

#     if config_path and os.path.exists(config_path):
#         cfg = OmegaConf.load(config_path)
#     else:
#         cfg = OmegaConf.load(os.path.join(ckpt_dir, 'config.yaml'))

#     framework_name = cfg.framework.name
#     action_dim = cfg.framework.action_model.action_dim
#     print(f"[模型] 框架={framework_name}, action_dim={action_dim}", flush=True)

#     from starVLA.model.framework import build_framework
#     model = build_framework(cfg)

#     lora_path = os.path.join(ckpt_dir, 'lora_adapter')
#     if os.path.exists(lora_path):
#         print(f"[模型] 正在挂载 LoRA: {lora_path}", flush=True)
        
#         l_cfg = LoraConfig.from_pretrained(lora_path)
#         if hasattr(l_cfg, 'modules_to_save'):
#             l_cfg.modules_to_save = None

#         from peft import get_peft_model
#         model.qwen_vl_interface.model = get_peft_model(model.qwen_vl_interface.model, l_cfg)

#         lora_bin_path = os.path.join(lora_path, 'adapter_model.bin')
#         lora_safe_path = os.path.join(lora_path, 'adapter_model.safetensors')
        
#         state_dict = None
#         if os.path.exists(lora_safe_path):
#             from safetensors.torch import load_file
#             state_dict = load_file(lora_safe_path)
#         elif os.path.exists(lora_bin_path):
#             import warnings
#             with warnings.catch_warnings():
#                 warnings.simplefilter("ignore", category=FutureWarning)
#                 state_dict = torch.load(lora_bin_path, map_location='cpu')
            
#         if state_dict is not None:
#             new_state_dict = {}
#             for k, v in state_dict.items():
#                 new_k = k
#                 if new_k.startswith("base_model.model.model.model."):
#                     new_k = new_k.replace("base_model.model.model.model.", "base_model.model.model.", 1)
#                 if new_k.endswith(".lora_A.weight"):
#                     new_k = new_k.replace(".lora_A.weight", ".lora_A.default.weight")
#                 if new_k.endswith(".lora_B.weight"):
#                     new_k = new_k.replace(".lora_B.weight", ".lora_B.default.weight")
#                 new_state_dict[new_k] = v
            
#             load_res = model.qwen_vl_interface.model.load_state_dict(new_state_dict, strict=False)
#             if not load_res.unexpected_keys:
#                 print(f"[模型] ✅ 强行注入修复后的权重成功！", flush=True)
#             else:
#                 print(f"[模型] ⚠️ 强行注入成功，但有未匹配的键: {load_res.unexpected_keys}", flush=True)

#         print(f"[模型] 正在合并 LoRA 权重 (merge_and_unload)...", flush=True)
#         model.qwen_vl_interface.model = model.qwen_vl_interface.model.merge_and_unload()
#         print(" ✅ LoRA 挂载并合并成功")

#     weights_path = os.path.join(ckpt_dir, 'trainable_weights.pt')
#     if os.path.exists(weights_path):
#         print(f"[模型] 加载 Trainable Weights: {weights_path}", flush=True)
#         weights = torch.load(weights_path, map_location='cpu', weights_only=False)
        
#         if 'action_model' in weights:
#             model.action_model.load_state_dict(weights['action_model'])
#             print(" ✅ Action Model 权重加载成功")
#             if 'projector' in weights and hasattr(model, 'projector'):
#                 model.projector.load_state_dict(weights['projector'])
#                 print(" ✅ Projector 权重加载成功")
#         else:
#             model.load_state_dict(weights, strict=False)

#     model.eval()
#     model.to(device)
#     return model, cfg, action_dim, framework_name

# # =====================================================================
# # 反归一化模块 (支持 6维 和 12维) - 🚨 保留完美的缩放公式！
# # =====================================================================
# class ActionDenormalizer:
#     def __init__(self, stats_path):
#         with open(stats_path, 'r') as f:
#             stats = json.load(f)
            
#         self.pos_p01 = np.array(stats['pos_p01'], dtype=np.float32)
#         self.pos_p99 = np.array(stats['pos_p99'], dtype=np.float32)
#         self.pos_denom = np.where((self.pos_p99 - self.pos_p01) < 1e-8, 1e-8, self.pos_p99 - self.pos_p01)

#         self.att_p01 = np.array(stats['att_p01'], dtype=np.float32)
#         self.att_p99 = np.array(stats['att_p99'], dtype=np.float32)
#         self.att_denom = np.where((self.att_p99 - self.att_p01) < 1e-8, 1e-8, self.att_p99 - self.att_p01)
        
#         self.has_vel_acc = 'linvel_p01' in stats and 'linacc_p01' in stats
#         if self.has_vel_acc:
#             self.vel_p01 = np.array(stats['linvel_p01'], dtype=np.float32)
#             self.vel_p99 = np.array(stats['linvel_p99'], dtype=np.float32)
#             self.vel_denom = np.where((self.vel_p99 - self.vel_p01) < 1e-8, 1e-8, self.vel_p99 - self.vel_p01)
            
#             self.acc_p01 = np.array(stats['linacc_p01'], dtype=np.float32)
#             self.acc_p99 = np.array(stats['linacc_p99'], dtype=np.float32)
#             self.acc_denom = np.where((self.acc_p99 - self.acc_p01) < 1e-8, 1e-8, self.acc_p99 - self.acc_p01)
#             print("[数据] ✅ 成功加载速度/加速度反归一化统计量")

#     def denormalize(self, action_pred):
#         act = action_pred[0] if action_pred.ndim == 2 else action_pred
        
#         # 前 6 维：位姿 Delta
#         norm_pos = act[0:3]
#         real_pos_delta = (norm_pos + 1.0) / 2.0 * self.pos_denom + self.pos_p01
        
#         norm_att = act[3:6]
#         real_euler_delta = (norm_att + 1.0) / 2.0 * self.att_denom + self.att_p01
        
#         res = np.concatenate([real_pos_delta, real_euler_delta])
        
#         # 扩展 12 维：速度和加速度
#         if len(act) >= 12 and self.has_vel_acc:
#             norm_vel = act[6:9]
#             real_vel = (norm_vel + 1.0) / 2.0 * self.vel_denom + self.vel_p01
            
#             norm_acc = act[9:12]
#             real_acc = (norm_acc + 1.0) / 2.0 * self.acc_denom + self.acc_p01
            
#             res = np.concatenate([res, real_vel, real_acc])
            
#         return res

# # =====================================================================
# # 服务器通信
# # =====================================================================
# import requests
# from PIL import Image

# def server_health(retries=3):
#     for _ in range(retries):
#         try:
#             r = requests.get(f"{SERVER_URL}/health", timeout=10)
#             d = r.json()
#             return d.get('status') == 'ok', d.get('num_slots', 1)
#         except:
#             time.sleep(2)
#     return False, 0

# def server_batch_render(poses):
#     r = requests.post(f"{SERVER_URL}/batch_render", json={'poses': poses}, timeout=20)
#     data = r.json()
#     if isinstance(data, dict) and 'error' in data:
#         raise RuntimeError(f"批量渲染错误: {data['error']}")
#     images = []
#     for item in data:
#         raw = base64.b64decode(item['rgb'])
#         img = Image.open(BytesIO(raw)).convert('RGB')
#         images.append(img)
#     return images

# def server_batch_reset(slot_configs):
#     r = requests.post(f"{SERVER_URL}/batch_reset", json={'slots': slot_configs}, timeout=20)
#     return r.json()

# # =====================================================================
# # 评估指标
# # =====================================================================
# def compute_ate(pred, ref):
#     n = min(len(pred), len(ref))
#     return float(np.mean(np.linalg.norm(pred[:n, :3] - ref[:n, :3], axis=1)))

# def compute_fde(pred, ref):
#     n = min(len(pred), len(ref))
#     return float(np.linalg.norm(pred[n-1, :3] - ref[n-1, :3]))

# def compute_ndtw(pred, ref):
#     pp, rp = pred[:, :3], ref[:, :3]
#     n, m = len(pp), len(rp)
#     cost = np.full((n+1, m+1), np.inf)
#     cost[0, 0] = 0.0
#     for i in range(1, n+1):
#         for j in range(1, m+1):
#             d = np.linalg.norm(pp[i-1] - rp[j-1])
#             cost[i, j] = d + min(cost[i-1, j], cost[i, j-1], cost[i-1, j-1])
#     dtw = cost[n, m]
#     rl = np.sum(np.linalg.norm(np.diff(rp, axis=0), axis=1))
#     if rl < 1e-6: rl = 1.0
#     return float(np.exp(-dtw / (rl * max(n, m))))

# # =====================================================================
# # 任务槽位 (Task Slot)
# # =====================================================================
# class TaskSlot:
#     def __init__(self, slot_id, task_file, task_data, denormalizer=None, record_root=None, threshold=0.5):
#         self.slot_id = slot_id
#         self.task_file = task_file
#         self.fname = os.path.basename(task_file)
#         self.denormalizer = denormalizer
#         self.threshold = threshold
        
#         self.instruction = task_data.get('instruction_unified', task_data.get('instruction', ''))
#         self.ref_traj = np.array(task_data['reference']['trajectory'])
        
#         self.T_expert = len(self.ref_traj)
#         self.max_steps = int(self.T_expert * 2.5) 
        
#         self.use_obj = task_data.get('use_obj', 0)
#         raw_target = task_data.get('target_pos', [0.0, 0.0, 0.0])
#         self.target_pos = np.array([raw_target[0], raw_target[1], 0.0]) if len(raw_target) >= 2 else np.array([0.0, 0.0, 0.0])

#         self.pos = self.ref_traj[0, :3].copy()
#         self.euler = self.ref_traj[0, 3:6].copy()
        
#         self.pred_trajectory = [np.concatenate([self.pos, self.euler]).copy()]
#         self.action_history_ensembled = [] 
#         self.action_history_raw = []       
        
#         self.pred_velocities = []
#         self.pred_accelerations = []
        
#         self.step = 0
#         self.is_success = False
#         self.term_reason = "Running"

#         self.record_root = record_root
#         self.image_save_dir = None
#         if self.record_root:
#             task_name = os.path.splitext(self.fname)[0]
#             self.image_save_dir = os.path.join(self.record_root, task_name)
#             os.makedirs(self.image_save_dir, exist_ok=True)

#     def is_complete(self):
#         if np.any(np.isnan(self.pos)) or np.any(np.abs(self.pos) > 20000):
#             self.is_success = False
#             self.term_reason = "Out_of_Bounds"
#             return True
            
#         if self.pos[2] < 0.05:
#             self.is_success = False
#             self.term_reason = "Crashed"
#             return True
            
#         if self.use_obj:
#             dist = float(np.linalg.norm(self.pos[:2] - self.target_pos[:2]))
#             if dist < self.threshold:
#                 self.is_success = True
#                 self.term_reason = "Success"
#                 return True

#         if self.step >= self.max_steps:
#             self.is_success = False
#             self.term_reason = "Timeout"
#             return True

#         return False

#     def get_reset_config(self):
#         cfg = {
#             'slot_id': self.slot_id,
#             'position': self.pos.tolist(),
#             'euler_rad': self.euler.tolist(),
#             'euler_order': 'xyz',
#             'mount_rotation': [0.0, 0.0, 180.0]
#         }
#         if self.use_obj:
#             cfg['instruction'] = self.instruction
#             cfg['target_position'] = self.target_pos.tolist()
#         return cfg

#     def get_render_pose(self):
#         return {
#             'slot_id': self.slot_id,
#             'position': self.pos.tolist(),
#             'euler_rad': self.euler.tolist(),
#             'euler_order': 'xyz',
#             'mount_rotation': [0.0, 0.0, 180.0]
#         }
    
#     def record_step_image(self, image):
#         if self.image_save_dir:
#             img_path = os.path.join(self.image_save_dir, f"step_{self.step:04d}.jpg")
#             image.save(img_path, quality=85)

#     def apply_action(self, ensembled_action, raw_action=None):
#         """🚨 V10_Fixed: 废弃 Scipy 旋转，恢复纯净的全局代数累加"""
        
#         self.action_history_ensembled.append(ensembled_action.tolist())
#         if raw_action is not None:
#             self.action_history_raw.append(raw_action.tolist())

#         # 模型输出的是 [-1, 1] 归一化值，必须用这套数学正确的公式还原物理量
#         real_action = self.denormalizer.denormalize(ensembled_action)
        
#         # 提取全局物理 Delta
#         global_pos_delta = real_action[0:3]
#         global_euler_delta = real_action[3:6]
        
#         # =============================================================
#         # 🚨 V10 原始错误代码保留（仅注释）：
#         # 既然 Dataloader 中 `[c - p]` 求出的是全局差值，
#         # 我们就绝不能用 Scipy 的 current_rot 去旋转它！
#         # current_rot = R.from_euler('xyz', self.euler)
#         # global_pos_delta = current_rot.apply(local_pos_delta)
#         # delta_rot = R.from_euler('xyz', local_euler_delta)
#         # new_rot = current_rot * delta_rot
#         # self.euler = new_rot.as_euler('xyz')
#         # =============================================================
        
#         # ✅ 正确做法：直接在全局坐标上进行纯粹的代数累加
#         self.pos[0] += global_pos_delta[0]
#         self.pos[1] += global_pos_delta[1]
#         self.pos[2] += global_pos_delta[2]
        
#         self.euler[0] += global_euler_delta[0]
#         self.euler[1] += global_euler_delta[1]
#         self.euler[2] += global_euler_delta[2]
        
#         # 保持欧拉角在 [-pi, pi] 之间防溢出
#         self.euler = (self.euler + np.pi) % (2 * np.pi) - np.pi
        
#         self.pred_trajectory.append(np.concatenate([self.pos, self.euler]).copy())
        
#         if len(real_action) >= 12:
#             self.pred_velocities.append(real_action[6:9].tolist())
#             self.pred_accelerations.append(real_action[9:12].tolist())
            
#         self.step += 1

#     def apply_real_action(self):
#         if not self.is_complete() and self.step < self.T_expert - 1:
#             self.step += 1
#             self.pos = self.ref_traj[self.step, :3].copy()
#             self.euler = self.ref_traj[self.step, 3:6].copy()
#             self.pred_trajectory.append(np.concatenate([self.pos, self.euler]).copy())

#     def get_result(self):
#         pred = np.array(self.pred_trajectory)
#         dist_to_target = float(np.linalg.norm(self.pos[:2] - self.target_pos[:2]))
        
#         res = {
#             'file': self.fname,
#             'instruction': self.instruction,
#             'T_expert': self.T_expert,
#             'T_actual': self.step,
#             'ate': compute_ate(pred, self.ref_traj), 
#             'fde': compute_fde(pred, self.ref_traj), 
#             'ndtw': compute_ndtw(pred, self.ref_traj),
#             'dist_to_target': dist_to_target,
#             'is_success': self.is_success,
#             'termination_reason': self.term_reason,
#             'pred_trajectory': pred.tolist(),
#             'ref_trajectory': self.ref_traj.tolist(),
#             'action_history_ensembled': self.action_history_ensembled,
#             'action_history_raw': self.action_history_raw,
#         }
        
#         if self.pred_velocities:
#             res['pred_velocities'] = self.pred_velocities
#             res['pred_accelerations'] = self.pred_accelerations

#         if self.image_save_dir:
#             res['record_path'] = self.image_save_dir
#             res['trajectory_details'] = [
#                 {'step': i, 'xyz': p[:3].tolist(), 'euler': p[3:6].tolist()} 
#                 for i, p in enumerate(pred)
#             ]
#         return res

# # =====================================================================
# # 纯渲染测试模式
# # =====================================================================
# def run_test_trajectory(json_path):
#     print(f"\n[测试模式] 开始加载纯轨迹渲染测试: {json_path}")
#     try:
#         with open(json_path, 'r', encoding='utf-8') as f:
#             task_data = json.load(f)
#     except Exception as e:
#         print(f"❌ 无法读取文件 {json_path}: {e}")
#         return

#     output_dir = "./test_trajectory_output"
#     os.makedirs(output_dir, exist_ok=True)
#     slot = TaskSlot(slot_id=0, task_file=json_path, task_data=task_data, denormalizer=None, record_root=output_dir)

#     print(f"指令: {slot.instruction}")
#     print(f"目标位置(Z强制为0): {slot.target_pos} | 启用物体: {slot.use_obj}")
#     print(f"轨迹总帧数: {slot.T_expert}")
#     print("-" * 50)

#     print("正在初始化场景与资产...")
#     r = requests.post(f"{SERVER_URL}/batch_reset", json={"slots": [slot.get_reset_config()]})
#     if r.status_code != 200:
#         print(f"❌ 场景重置失败: {r.text}")
#         return
    
#     print("开始逐帧渲染真实轨迹...")
#     while not slot.is_complete() and slot.step < slot.T_expert - 1:
#         req = {"poses": [slot.get_render_pose()]}
#         r = requests.post(f"{SERVER_URL}/batch_render", json=req)
#         if r.status_code == 200:
#             b64 = r.json()[0].get('rgb', '')
#             if b64:
#                 img = Image.open(BytesIO(base64.b64decode(b64))).convert('RGB')
#                 slot.record_step_image(img)
#                 print(f"\r  📸 渲染帧 {slot.step:03d}/{slot.T_expert-1} | Pos: [{slot.pos[0]:.2f}, {slot.pos[1]:.2f}, {slot.pos[2]:.2f}]", end="", flush=True)
#         else:
#             print(f"\n❌ 渲染失败 at frame {slot.step}")
#             break
#         slot.apply_real_action()

#     req = {"poses": [slot.get_render_pose()]}
#     r = requests.post(f"{SERVER_URL}/batch_render", json=req)
#     if r.status_code == 200 and r.json()[0].get('rgb', ''):
#         img = Image.open(BytesIO(base64.b64decode(r.json()[0]['rgb']))).convert('RGB')
#         slot.record_step_image(img)
#         print(f"\r  📸 渲染帧 {slot.step:03d}/{slot.T_expert-1} | Pos: [{slot.pos[0]:.2f}, {slot.pos[1]:.2f}, {slot.pos[2]:.2f}]", end="", flush=True)
#     print(f"\n✅ 测试轨迹渲染完成！查看: {os.path.abspath(slot.image_save_dir)}")

# # =====================================================================
# # 主评估循环
# # =====================================================================
# def run_parallel_eval(model, eval_files, completed, num_slots, denormalizer, record_root, threshold):
#     import torch

#     task_queue = [f for f in eval_files if os.path.basename(f) not in completed]
#     print(f"[并行] {len(task_queue)} 个待评估任务", flush=True)
#     if not task_queue:
#         return list(completed.values()), []

#     results = list(completed.values())
#     failed = []
#     slots = [None] * num_slots
#     total_tasks = len(eval_files)
#     done_count = len(completed)

#     slots_to_reset = []
#     for i in range(min(num_slots, len(task_queue))):
#         tf = task_queue.pop(0)
#         with open(tf) as fh: td = json.load(fh)
#         slots[i] = TaskSlot(i, tf, td, denormalizer, record_root=record_root, threshold=threshold)
#         slots_to_reset.append(slots[i].get_reset_config())

#     if slots_to_reset:
#         server_batch_reset(slots_to_reset)

#     start_time = time.time()
#     last_save_time = time.time()
#     iteration = 0

#     while any(s is not None for s in slots):
#         if SHUTDOWN:
#             print("[并行] 收到中断，保存进度...", flush=True)
#             break

#         active = [(i, s) for i, s in enumerate(slots) if s is not None]
#         if not active: break

#         try:
#             poses = [s.get_render_pose() for _, s in active]
#             images = server_batch_render(poses)

#             if record_root:
#                 for idx, img in enumerate(images):
#                     _, s = active[idx]
#                     s.record_step_image(img)

#             examples = [{'image': [img], 'lang': s.instruction} for (_, s), img in zip(active, images)]

#             with torch.no_grad():
#                 output = model.predict_action(examples)

#             if isinstance(output, dict):
#                 # 优先获取框架输出的归一化值，因为 Denormalizer 是基于归一化值设计的
#                 actions = output.get('normalized_actions', output.get('pred_actions'))
#                 raw_actions = output.get('raw_actions', output.get('action_chunk', output.get('action_predictions', None)))
#             else:
#                 actions = output
#                 raw_actions = None

#             if actions is None: 
#                 actions = output
            
#             if hasattr(actions, 'cpu'): actions = actions.cpu().numpy()
#             if raw_actions is not None and hasattr(raw_actions, 'cpu'): raw_actions = raw_actions.cpu().numpy()

#             if isinstance(actions, np.ndarray) and actions.ndim == 2:
#                 actions = actions[np.newaxis]
#             if raw_actions is not None and isinstance(raw_actions, np.ndarray) and raw_actions.ndim == 2:
#                 raw_actions = raw_actions[np.newaxis]

#             slots_to_reset = []
#             for idx, (slot_id, s) in enumerate(active):
#                 raw_act = raw_actions[idx] if raw_actions is not None else None
#                 s.apply_action(actions[idx], raw_act)

#                 if s.is_complete():
#                     result = s.get_result()
#                     results.append(result)
#                     done_count += 1
                    
#                     status_icon = "🟢" if result['is_success'] else ("🔴" if "Timeout" in result['termination_reason'] else "💥")
#                     print(f"  [{done_count}/{total_tasks}] {s.fname} | ATE={result['ate']:.2f} | Dist={result['dist_to_target']:.2f}m | Reason: {result['termination_reason']} {status_icon}", flush=True)

#                     if task_queue:
#                         tf = task_queue.pop(0)
#                         try:
#                             with open(tf) as fh: td = json.load(fh)
#                             slots[slot_id] = TaskSlot(slot_id, tf, td, denormalizer, record_root=record_root, threshold=threshold)
#                             slots_to_reset.append(slots[slot_id].get_reset_config())
#                         except Exception as e:
#                             print(f"  [错误] 加载 {tf}: {e}", flush=True)
#                             failed.append({'file': os.path.basename(tf), 'error': str(e)})
#                             slots[slot_id] = None
#                     else:
#                         slots[slot_id] = None

#             if slots_to_reset:
#                 server_batch_reset(slots_to_reset)

#         except Exception as e:
#             print(f"  [错误] 批次迭代异常 (触发熔断丢弃本批次): {e}", flush=True)
#             traceback.print_exc()
            
#             slots_to_reset = []
#             for slot_id, s in active:
#                 if s is not None:
#                     failed.append({'file': s.fname, 'error': f"Batch Engine Error: {str(e)}"})
                    
#                     if task_queue:
#                         tf = task_queue.pop(0)
#                         try:
#                             with open(tf) as fh: td = json.load(fh)
#                             slots[slot_id] = TaskSlot(slot_id, tf, td, denormalizer, record_root=record_root, threshold=threshold)
#                             slots_to_reset.append(slots[slot_id].get_reset_config())
#                         except Exception as load_e:
#                             slots[slot_id] = None
#                     else:
#                         slots[slot_id] = None
            
#             if slots_to_reset:
#                 try: server_batch_reset(slots_to_reset)
#                 except: pass 
#             time.sleep(2)
#             continue

#         iteration += 1
#         if time.time() - last_save_time > 30:
#             _save_progress(results, failed, start_time)
#             last_save_time = time.time()
        
#         if iteration % 200 == 0:
#             ok, _ = server_health()
#             if not ok:
#                 print("[并行] 服务器连接丢失，等待 30 秒...", flush=True)
#                 time.sleep(30)
#                 if not server_health()[0]:
#                     print("[并行] 服务器仍不可用，终止脚本。", flush=True)
#                     break

#     _save_progress(results, failed, start_time)
#     return results, failed

# # =====================================================================
# # 进度管理
# # =====================================================================
# PROGRESS_FILE = None
# def _save_progress(results, failed, start_time):
#     if PROGRESS_FILE:
#         with open(PROGRESS_FILE, 'w') as f:
#             json.dump({
#                 'results': results, 'failed': failed,
#                 'elapsed': round(time.time() - start_time, 1),
#                 'last_update': datetime.now().isoformat()
#             }, f)

# # =====================================================================
# # 主函数
# # =====================================================================
# def main():
#     global SERVER_URL, ARGS, PROGRESS_FILE
#     ARGS = parse_args()
#     SERVER_URL = ARGS.server_url

#     print("[系统] 检查服务器...", flush=True)
#     ok, srv_slots = server_health()
#     if not ok: 
#         print("❌ 错误：服务器不可用！请确保 unified_sim_server 正在运行。", flush=True)
#         sys.exit(1)

#     if ARGS.test_trajectory:
#         run_test_trajectory(ARGS.test_trajectory)
#         return

#     if not ARGS.checkpoint:
#         print("❌ 正常评估模式下，--checkpoint 是必填参数！")
#         sys.exit(1)

#     os.makedirs(ARGS.results_dir, exist_ok=True)
    
#     if not os.path.exists(ARGS.stats_file):
#         print(f"❌ 找不到反归一化文件: {ARGS.stats_file}。请检查路径！", flush=True)
#         sys.exit(1)
#     denormalizer = ActionDenormalizer(ARGS.stats_file)
#     print(f"✅ 反归一化参数已加载: {ARGS.stats_file}", flush=True)

#     record_root = None
#     if ARGS.save_records:
#         exp_tag = os.path.basename(ARGS.checkpoint).replace('/', '_')
#         record_root = os.path.join(ARGS.results_dir, 'records', f"{ARGS.exp_name}_{exp_tag}")
#         os.makedirs(record_root, exist_ok=True)
#         print(f"✅ 图像记录已开启: {record_root}", flush=True)

#     exp_name = ARGS.exp_name or 'default_exp'
#     timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
#     results_file = os.path.join(ARGS.results_dir, f'eval_results_{exp_name}_{timestamp}.json')
#     PROGRESS_FILE = os.path.join(ARGS.results_dir, f'eval_progress_{exp_name}.json')

#     num_slots = min(ARGS.num_slots, srv_slots) if srv_slots > 0 else ARGS.num_slots
#     print(f"✅ 服务器就绪，使用 {num_slots} 个并行槽位。", flush=True)

#     model, cfg, _, framework_name = load_model(
#         ARGS.checkpoint, ARGS.config, ARGS.framework_code, ARGS.device)

#     all_files = sorted(glob.glob(os.path.join(ARGS.eval_data, '*.json')))
#     eval_files = [f for f in all_files if not f.endswith('_local.json')]
#     if ARGS.max_tasks > 0: eval_files = eval_files[:ARGS.max_tasks]

#     completed = {}
#     if os.path.exists(PROGRESS_FILE):
#         with open(PROGRESS_FILE) as f:
#             saved = json.load(f)
#         completed = {r['file']: r for r in saved.get('results', [])}
#         print(f"🔄 从断点恢复：{len(completed)}/{len(eval_files)} 已完成。", flush=True)

#     results, failed = run_parallel_eval(model, eval_files, completed, num_slots, denormalizer, record_root, ARGS.success_threshold)
    
#     valid_results = len(results)
#     avg_ate = sum(r['ate'] for r in results) / valid_results if valid_results else 0.0
#     avg_fde = sum(r['fde'] for r in results) / valid_results if valid_results else 0.0
#     avg_ndtw = sum(r['ndtw'] for r in results) / valid_results if valid_results else 0.0
    
#     success_count = sum(1 for r in results if r.get('is_success', False))
#     success_rate = (success_count / valid_results * 100) if valid_results else 0.0

#     final = {
#         'summary': {
#             'experiment': exp_name, 
#             'framework': framework_name, 
#             'completed': valid_results,
#             'failed': len(failed),
#             'avg_ate': avg_ate,
#             'avg_fde': avg_fde,
#             'avg_ndtw': avg_ndtw,
#             'success_rate_percent': success_rate,
#             'success_threshold_m': ARGS.success_threshold
#         },
#         'results': results, 
#         'failed': failed,
#         'record_dir': record_root
#     }
    
#     with open(results_file, 'w') as f:
#         json.dump(final, f, indent=2)
        
#     print("\n" + "=" * 50)
#     print(f" 📊 评估完成汇总: {exp_name}")
#     print("=" * 50)
#     print(f" 🎯 成功率 (距离<{ARGS.success_threshold}m): {success_rate:.1f}% ({success_count}/{valid_results})")
#     print(f" 📏 平均 ATE:  {avg_ate:.4f}")
#     print(f" 📍 平均 FDE:  {avg_fde:.4f}")
#     print(f" 🧬 平均 nDTW: {avg_ndtw:.4f}")
#     print(f" ❌ 失败任务数: {len(failed)}")
#     print(f"\n 🎉 结果已保存至: {results_file}")
#     print("=" * 50)

# if __name__ == '__main__':
#     main()
#!/usr/bin/env python3
"""
并行闭环评估脚本 (全功能最终封板 V16 - 原生坐标系透传版)
========================================================================
1. 【真相大白】放弃所有交换操作，严格读取模型原生 0-2 (平移) 和 3-5 (欧拉角)。
2. 【服务器穿透】强制给服务器下发 preset="original"，禁止服务器盲目翻转。
3. 保留时序平滑与 PercentileNormalizer，确保量纲安全。
"""

import os, sys, json, time, glob, traceback, base64, argparse, signal
import numpy as np
from collections import deque
from pathlib import Path
from io import BytesIO
from datetime import datetime

# 仅导入获取 state 向量必要的工具，避免黑盒干预位姿累加
from coord_utils import (
    PercentileNormalizer, build_state_vector,
    load_reference_trajectory, init_euler_from_ref, ACTION_DIM,
)
from action_ensembler import ActionChunkEnsembler

# =====================================================================
# 命令行参数
# =====================================================================
def parse_args():
    p = argparse.ArgumentParser(description='并行闭环评估')
    p.add_argument('--checkpoint', type=str, required=False, help='模型路径 (测试模式下非必填)')
    p.add_argument('--config', type=str, default=None)
    p.add_argument('--framework-code', type=str, default='/home/amur/eval_system/starVLA-4B')
    p.add_argument('--eval-data', type=str, default='eval_json_data')
    p.add_argument('--results-dir', type=str, default='results')
    p.add_argument('--server-url', type=str, default='http://127.0.0.1:8082')
    p.add_argument('--exp-name', type=str, default=None)
    p.add_argument('--max-tasks', type=int, default=0)
    p.add_argument('--num-slots', type=int, default=4, help='并行任务数')
    p.add_argument('--device', type=str, default='cuda:0')
    p.add_argument('--save-records', action='store_true', default=True, help='保存步进图像')
    p.add_argument('--stats-file', type=str, required=False, 
                   default="/home/amur/eval_system/stats/stats_delta_10hz.json", help='反归一化统计量文件')
    p.add_argument('--test-trajectory', type=str, default=None, help='传入JSON文件路径，直接渲染参考轨迹')
    p.add_argument('--success-threshold', type=float, default=0.5, help='成功判定阈值 (XY平面距离, 单位米)')
    p.add_argument('--history-window', type=int, default=4, help='历史动作窗口大小 K')
    p.add_argument('--ensemble-mode', type=str, default='linear_decay',
                   choices=['first', 'uniform', 'linear_decay', 'exponential_decay'],
                   help='Action chunk 集成权重模式')
    return p.parse_args()

# =====================================================================
# 全局控制
# =====================================================================
SERVER_URL = None
ARGS = None
SHUTDOWN = False

def handle_signal(sig, frame):
    global SHUTDOWN
    print("\n[信号] 收到中断信号，完成当前步后保存退出...", flush=True)
    SHUTDOWN = True

signal.signal(signal.SIGINT, handle_signal)
signal.signal(signal.SIGTERM, handle_signal)

# =====================================================================
# 模型加载
# =====================================================================
def load_model(ckpt_dir, config_path, framework_code_dir, device):
    sys.path.insert(0, framework_code_dir)
    os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

    import torch
    from omegaconf import OmegaConf
    from peft import PeftModel, LoraConfig

    config_file = config_path if (config_path and os.path.exists(config_path)) else os.path.join(ckpt_dir, 'config.yaml')
    try:
        from starVLA.config.config_loader import load_config
        cfg = load_config(config_file)
    except ImportError:
        cfg = OmegaConf.load(config_file)

    framework_name = cfg.framework.name
    action_dim = cfg.framework.action_model.action_dim
    print(f"[模型] 框架={framework_name}, action_dim={action_dim}", flush=True)

    from starVLA.model.framework import build_framework
    model = build_framework(cfg)

    lora_path = os.path.join(ckpt_dir, 'lora_adapter')
    if os.path.exists(lora_path):
        print(f"[模型] 正在挂载 LoRA: {lora_path}", flush=True)
        
        l_cfg = LoraConfig.from_pretrained(lora_path)
        if hasattr(l_cfg, 'modules_to_save'):
            l_cfg.modules_to_save = None

        from peft import get_peft_model
        model.qwen_vl_interface.model = get_peft_model(model.qwen_vl_interface.model, l_cfg)

        lora_bin_path = os.path.join(lora_path, 'adapter_model.bin')
        lora_safe_path = os.path.join(lora_path, 'adapter_model.safetensors')
        
        state_dict = None
        if os.path.exists(lora_safe_path):
            from safetensors.torch import load_file
            state_dict = load_file(lora_safe_path)
        elif os.path.exists(lora_bin_path):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=FutureWarning)
                state_dict = torch.load(lora_bin_path, map_location='cpu')
            
        if state_dict is not None:
            new_state_dict = {}
            for k, v in state_dict.items():
                new_k = k.replace("base_model.model.model.model.", "base_model.model.model.", 1)
                new_k = new_k.replace(".lora_A.weight", ".lora_A.default.weight").replace(".lora_B.weight", ".lora_B.default.weight")
                new_state_dict[new_k] = v
            model.qwen_vl_interface.model.load_state_dict(new_state_dict, strict=False)

        print(f"[模型] 正在合并 LoRA 权重...", flush=True)
        model.qwen_vl_interface.model = model.qwen_vl_interface.model.merge_and_unload()

    weights_path = os.path.join(ckpt_dir, 'trainable_weights.pt')
    if os.path.exists(weights_path):
        print(f"[模型] 加载 Trainable Weights: {weights_path}", flush=True)
        weights = torch.load(weights_path, map_location='cpu', weights_only=False)
        
        if 'action_model' in weights:
            model.action_model.load_state_dict(weights['action_model'])
            if 'projector' in weights and hasattr(model, 'projector'):
                model.projector.load_state_dict(weights['projector'])
        else:
            model.load_state_dict(weights, strict=False)

    model.eval()
    model.to(device)
    return model, cfg, action_dim, framework_name

# =====================================================================
# 服务器通信
# =====================================================================
import requests
from PIL import Image

def server_health(retries=3):
    for _ in range(retries):
        try:
            r = requests.get(f"{SERVER_URL}/health", timeout=10)
            return r.json().get('status') == 'ok', r.json().get('num_slots', 1)
        except: time.sleep(2)
    return False, 0

def server_batch_render(poses):
    r = requests.post(f"{SERVER_URL}/batch_render", json={'poses': poses}, timeout=20)
    data = r.json()
    if isinstance(data, dict) and 'error' in data:
        raise RuntimeError(f"批量渲染错误: {data['error']}")
    return [Image.open(BytesIO(base64.b64decode(item['rgb']))).convert('RGB') for item in data]

def server_batch_reset(slot_configs):
    r = requests.post(f"{SERVER_URL}/batch_reset", json={'slots': slot_configs}, timeout=20)
    return r.json()

# =====================================================================
# 评估指标
# =====================================================================
def compute_ate(pred, ref):
    n = min(len(pred), len(ref))
    return float(np.mean(np.linalg.norm(pred[:n, :3] - ref[:n, :3], axis=1)))

def compute_fde(pred, ref):
    n = min(len(pred), len(ref))
    return float(np.linalg.norm(pred[n-1, :3] - ref[n-1, :3]))

def compute_ndtw(pred, ref):
    from scipy.spatial.distance import euclidean
    try: from fastdtw import fastdtw
    except: return 0.0
    pp, rp = pred[:, :3], ref[:, :3]
    n, m = len(pp), len(rp)
    if n == 0 or m == 0: return 0.0
    dist, _ = fastdtw(pp, rp, dist=euclidean)
    rl = np.sum(np.linalg.norm(np.diff(rp, axis=0), axis=1))
    if rl < 1e-6: rl = 1.0
    return float(np.exp(-dist / (rl * max(n, m))))

# =====================================================================
# 任务槽位 (Task Slot) 🚨 核心逻辑回归区
# =====================================================================
class TaskSlot:
    def __init__(self, slot_id, task_file, task_data, normalizer=None,
                 record_root=None, threshold=0.5, history_window=4,
                 action_dim=12, ensemble_mode='linear_decay', action_horizon=16):
        self.slot_id = slot_id
        self.task_file = task_file
        self.fname = os.path.basename(task_file)
        self.normalizer = normalizer
        self.threshold = threshold
        self.action_dim = action_dim

        self.instruction = task_data.get('instruction_unified', task_data.get('instruction', ''))
        self.ref_traj = load_reference_trajectory(task_data)

        self.T_expert = len(self.ref_traj)
        self.max_steps = int(self.T_expert * 2.5)

        self.use_obj = task_data.get('use_obj', 0)
        raw_target = task_data.get('target_pos', [0.0, 0.0, 0.0])
        self.target_pos = np.array([raw_target[0], raw_target[1], 0.0]) if len(raw_target) >= 2 else np.zeros(3)

        self.pos = self.ref_traj[0, :3].copy()
        self.euler = init_euler_from_ref(self.ref_traj)
        self.prev_pos = self.pos.copy()
        self.prev_euler = self.euler.copy()
        self.vel = np.zeros(3, dtype=np.float32)
        self.acc = np.zeros(3, dtype=np.float32)

        self.pred_trajectory = [np.concatenate([self.pos, self.euler]).copy()]
        self.action_history_ensembled = []
        self.action_history_raw = []

        self.history_window = history_window
        self.history_buffer = deque([np.zeros(action_dim, dtype=np.float32)] * history_window, maxlen=history_window)

        self.ensembler = ActionChunkEnsembler(horizon=action_horizon, action_dim=action_dim, weight_mode=ensemble_mode)

        self.step = 0
        self.is_success = False
        self.term_reason = "Running"

        self.record_root = record_root
        self.image_save_dir = None
        if self.record_root:
            task_name = os.path.splitext(self.fname)[0]
            self.image_save_dir = os.path.join(self.record_root, task_name)
            os.makedirs(self.image_save_dir, exist_ok=True)

    def is_complete(self):
        if np.any(np.isnan(self.pos)) or np.any(np.abs(self.pos) > 20000):
            self.is_success = False; self.term_reason = "Out_of_Bounds"; return True
        if self.pos[2] < 0.05:
            self.is_success = False; self.term_reason = "Crashed"; return True
        if self.use_obj:
            dist = float(np.linalg.norm(self.pos[:2] - self.target_pos[:2]))
            if dist < self.threshold:
                self.is_success = True; self.term_reason = "Success"; return True
        if self.step >= self.max_steps:
            self.is_success = False; self.term_reason = "Timeout"; return True
        return False

    def get_reset_config(self):
        cfg = {
            'slot_id': self.slot_id,
            'position': self.pos.tolist(),
            'euler_rad': self.euler.tolist(),
            'euler_order': 'xyz',
            'mount_rotation': [0.0, 0.0, 180.0],
            'preset': 'original'  # 🚨 核心指令：强制服务器使用原始坐标系！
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
            'mount_rotation': [0.0, 0.0, 180.0],
            'preset': 'original'  # 🚨 核心指令：强制服务器使用原始坐标系！
        }

    def record_step_image(self, image):
        if self.image_save_dir:
            image.save(os.path.join(self.image_save_dir, f"step_{self.step:04d}.jpg"), quality=85)

    def get_state_vector(self):
        return build_state_vector(self.pos, self.prev_pos, self.euler, self.prev_euler, self.vel, self.acc, self.normalizer)

    def get_history_actions(self):
        return np.array(list(self.history_buffer), dtype=np.float32)

    def step_action(self, model_output, raw_output=None):
        """
        🚨 剔除外部黑盒干扰，回归绝对纯粹的物理代数加法！
        """
        chunk = model_output if model_output.ndim == 2 else model_output[np.newaxis]
        self.ensembler.add_chunk(chunk)
        norm_action = self.ensembler.get_action()

        self.action_history_ensembled.append(norm_action.tolist())
        if raw_output is not None:
            self.action_history_raw.append((raw_output[0] if raw_output.ndim == 2 else raw_output).tolist())

        self.history_buffer.append(norm_action.copy())

        self.prev_pos = self.pos.copy()
        self.prev_euler = self.euler.copy()

        # 反归一化获取物理值 (正常情况下前 6 维是生肉，后 6 维被放缩了)
        denorm = self.normalizer.denormalize_12d(norm_action)

        # ----------------------------------------------------
        # 🔥 绝对真理：不交换任何轴，直接累加全局世界坐标差值
        # ----------------------------------------------------
        d_pos = denorm[0:3]
        d_euler = denorm[3:6]
        
        self.pos += d_pos
        self.euler += d_euler
        
        # 限制范围
        self.euler = (self.euler + np.pi) % (2 * np.pi) - np.pi

        if len(denorm) >= 12:
            self.vel = denorm[6:9]
            self.acc = denorm[9:12]

        self.pred_trajectory.append(np.concatenate([self.pos, self.euler]).copy())
        self.ensembler.step()
        self.step += 1

    def apply_real_action(self):
        if not self.is_complete() and self.step < self.T_expert - 1:
            self.step += 1
            self.pos = self.ref_traj[self.step, :3].copy()
            self.euler = self.ref_traj[self.step, 3:6].copy()
            self.pred_trajectory.append(np.concatenate([self.pos, self.euler]).copy())

    def get_result(self):
        pred = np.array(self.pred_trajectory)
        dist_to_target = float(np.linalg.norm(self.pos[:2] - self.target_pos[:2]))
        res = {
            'file': self.fname,
            'instruction': self.instruction,
            'T_expert': self.T_expert,
            'T_actual': self.step,
            'ate': compute_ate(pred, self.ref_traj),
            'fde': compute_fde(pred, self.ref_traj),
            'ndtw': compute_ndtw(pred, self.ref_traj),
            'dist_to_target': dist_to_target,
            'is_success': self.is_success,
            'termination_reason': self.term_reason,
            'pred_trajectory': pred.tolist(),
            'ref_trajectory': self.ref_traj.tolist(),
            'action_history_ensembled': self.action_history_ensembled,
            'action_history_raw': self.action_history_raw,
        }
        if self.pred_velocities:
            res['pred_velocities'] = self.pred_velocities
            res['pred_accelerations'] = self.pred_accelerations
        if self.image_save_dir:
            res['record_path'] = self.image_save_dir
            res['trajectory_details'] = [{'step': i, 'xyz': p[:3].tolist(), 'euler': p[3:6].tolist()} for i, p in enumerate(pred)]
        return res

# =====================================================================
# 主评估循环与纯渲染模式
# =====================================================================
def run_test_trajectory(json_path):
    print(f"\n[测试模式] 开始加载纯轨迹渲染测试: {json_path}")
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            task_data = json.load(f)
    except Exception as e:
        print(f"  [错误] 无法读取文件 {json_path}: {e}")
        return

    output_dir = "./test_trajectory_output"
    os.makedirs(output_dir, exist_ok=True)
    slot = TaskSlot(slot_id=0, task_file=json_path, task_data=task_data,
                    normalizer=None, record_root=output_dir,
                    history_window=ARGS.history_window, action_dim=ACTION_DIM)

    r = requests.post(f"{SERVER_URL}/batch_reset", json={"slots": [slot.get_reset_config()]})
    if r.status_code != 200:
        print(f"❌ 场景重置失败: {r.text}"); return
    
    while not slot.is_complete() and slot.step < slot.T_expert - 1:
        req = {"poses": [slot.get_render_pose()]}
        r = requests.post(f"{SERVER_URL}/batch_render", json=req)
        if r.status_code == 200 and r.json()[0].get('rgb'):
            img = Image.open(BytesIO(base64.b64decode(r.json()[0]['rgb']))).convert('RGB')
            slot.record_step_image(img)
            print(f"\r  📸 渲染帧 {slot.step:03d}/{slot.T_expert-1} | Pos: [{slot.pos[0]:.2f}, {slot.pos[1]:.2f}, {slot.pos[2]:.2f}]", end="", flush=True)
        slot.apply_real_action()
    print(f"\n✅ 测试轨迹渲染完成！查看: {os.path.abspath(slot.image_save_dir)}")

def _make_slot(slot_id, task_file, normalizer, record_root, threshold, action_dim, action_horizon):
    with open(task_file) as fh: td = json.load(fh)
    return TaskSlot(slot_id, task_file, td, normalizer=normalizer, record_root=record_root, threshold=threshold,
                    history_window=ARGS.history_window, action_dim=action_dim,
                    ensemble_mode=ARGS.ensemble_mode, action_horizon=action_horizon)

def run_parallel_eval(model, eval_files, completed, num_slots, normalizer, record_root, threshold, action_dim, action_horizon):
    import torch
    task_queue = [f for f in eval_files if os.path.basename(f) not in completed]
    print(f"[并行] {len(task_queue)} 个待评估任务", flush=True)
    if not task_queue: return list(completed.values()), []

    results, failed, slots = list(completed.values()), [], [None] * num_slots
    total_tasks, done_count = len(eval_files), len(completed)

    slots_to_reset = []
    for i in range(min(num_slots, len(task_queue))):
        slots[i] = _make_slot(i, task_queue.pop(0), normalizer, record_root, threshold, action_dim, action_horizon)
        slots_to_reset.append(slots[i].get_reset_config())
    if slots_to_reset: server_batch_reset(slots_to_reset)

    start_time, last_save_time, iteration = time.time(), time.time(), 0

    while any(s is not None for s in slots):
        if SHUTDOWN: break
        active = [(i, s) for i, s in enumerate(slots) if s is not None]
        if not active: break

        try:
            poses = [s.get_render_pose() for _, s in active]
            images = server_batch_render(poses)
            if record_root:
                for idx, img in enumerate(images): active[idx][1].record_step_image(img)

            examples = [{'image': [img], 'lang': s.instruction, 'state': s.get_state_vector(), 'history_actions': s.get_history_actions()} for (_, s), img in zip(active, images)]

            with torch.no_grad():
                output = model.predict_action(examples)

            if isinstance(output, dict):
                actions = output.get('pred_actions', output.get('normalized_actions'))
                raw_actions = output.get('action_chunk', output.get('raw_actions'))
            else:
                actions, raw_actions = output, None

            if hasattr(actions, 'cpu'): actions = actions.cpu().numpy()
            if raw_actions is not None and hasattr(raw_actions, 'cpu'): raw_actions = raw_actions.cpu().numpy()

            if isinstance(actions, np.ndarray) and actions.ndim == 2: actions = actions[np.newaxis]
            if raw_actions is not None and isinstance(raw_actions, np.ndarray) and raw_actions.ndim == 2: raw_actions = raw_actions[np.newaxis]

            slots_to_reset = []
            for idx, (slot_id, s) in enumerate(active):
                s.step_action(actions[idx], raw_actions[idx] if raw_actions is not None else None)

                if s.is_complete():
                    res = s.get_result()
                    results.append(res)
                    done_count += 1
                    status = "OK" if res['is_success'] else res['termination_reason']
                    print(f"  [{done_count}/{total_tasks}] {s.fname} | ATE={res['ate']:.2f} | Dist={res['dist_to_target']:.2f}m | {status}", flush=True)

                    if task_queue:
                        try:
                            slots[slot_id] = _make_slot(slot_id, task_queue.pop(0), normalizer, record_root, threshold, action_dim, action_horizon)
                            slots_to_reset.append(slots[slot_id].get_reset_config())
                        except Exception as e:
                            failed.append({'file': os.path.basename(tf), 'error': str(e)})
                            slots[slot_id] = None
                    else: slots[slot_id] = None

            if slots_to_reset: server_batch_reset(slots_to_reset)

        except Exception as e:
            print(f"  [错误] 批次迭代异常: {e}", flush=True)
            slots_to_reset = []
            for slot_id, s in active:
                if s is not None:
                    failed.append({'file': s.fname, 'error': str(e)})
                    if task_queue:
                        try:
                            slots[slot_id] = _make_slot(slot_id, task_queue.pop(0), normalizer, record_root, threshold, action_dim, action_horizon)
                            slots_to_reset.append(slots[slot_id].get_reset_config())
                        except: slots[slot_id] = None
                    else: slots[slot_id] = None
            if slots_to_reset:
                try: server_batch_reset(slots_to_reset)
                except: pass
            time.sleep(2)
            continue

        iteration += 1
        if time.time() - last_save_time > 30:
            _save_progress(results, failed, start_time)
            last_save_time = time.time()
        if iteration % 200 == 0:
            ok, _ = server_health()
            if not ok:
                time.sleep(30)
                if not server_health()[0]: break

    _save_progress(results, failed, start_time)
    return results, failed

PROGRESS_FILE = None
def _save_progress(results, failed, start_time):
    if PROGRESS_FILE:
        with open(PROGRESS_FILE, 'w') as f:
            json.dump({'results': results, 'failed': failed, 'elapsed': round(time.time() - start_time, 1), 'last_update': datetime.now().isoformat()}, f)

def main():
    global SERVER_URL, ARGS, PROGRESS_FILE
    ARGS = parse_args()
    SERVER_URL = ARGS.server_url

    print("[系统] 检查服务器...", flush=True)
    ok, srv_slots = server_health()
    if not ok: sys.exit("❌ 服务器不可用！")

    if ARGS.test_trajectory: return run_test_trajectory(ARGS.test_trajectory)
    if not ARGS.checkpoint: sys.exit("❌ 正常评估模式下，--checkpoint 是必填参数！")

    os.makedirs(ARGS.results_dir, exist_ok=True)
    if not os.path.exists(ARGS.stats_file): sys.exit(f"  [错误] 找不到统计量文件: {ARGS.stats_file}")
    
    normalizer = PercentileNormalizer(ARGS.stats_file)
    record_root = os.path.join(ARGS.results_dir, 'records', f"{ARGS.exp_name}_{os.path.basename(ARGS.checkpoint)}") if ARGS.save_records else None
    if record_root: os.makedirs(record_root, exist_ok=True)

    exp_name = ARGS.exp_name or 'default_exp'
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_file = os.path.join(ARGS.results_dir, f'eval_results_{exp_name}_{timestamp}.json')
    PROGRESS_FILE = os.path.join(ARGS.results_dir, f'eval_progress_{exp_name}.json')

    num_slots = min(ARGS.num_slots, srv_slots) if srv_slots > 0 else ARGS.num_slots
    model, cfg, action_dim, framework_name = load_model(ARGS.checkpoint, ARGS.config, ARGS.framework_code, ARGS.device)
    action_horizon = cfg.framework.action_model.get('action_horizon', cfg.framework.action_model.get('chunk_len', 16))

    all_files = sorted(glob.glob(os.path.join(ARGS.eval_data, '*.json')))
    eval_files = [f for f in all_files if not f.endswith('_local.json')][:ARGS.max_tasks if ARGS.max_tasks > 0 else None]

    completed = {}
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE) as f: completed = {r['file']: r for r in json.load(f).get('results', [])}

    results, failed = run_parallel_eval(model, eval_files, completed, num_slots, normalizer, record_root, ARGS.success_threshold, action_dim, action_horizon)
    
    valid_results = len(results)
    avg_ate = sum(r['ate'] for r in results) / valid_results if valid_results else 0.0
    success_count = sum(1 for r in results if r.get('is_success', False))
    success_rate = (success_count / valid_results * 100) if valid_results else 0.0

    final = {'summary': {'experiment': exp_name, 'completed': valid_results, 'success_rate_percent': success_rate}, 'results': results, 'failed': failed}
    with open(results_file, 'w') as f: json.dump(final, f, indent=2)
        
    print(f"\n🎯 成功率: {success_rate:.1f}% | 📏 ATE: {avg_ate:.4f}")

if __name__ == '__main__': main()
#!/usr/bin/env python3
"""
并行闭环评估脚本
================
同时维护 N 个任务槽位，利用批量渲染 + 批量推理加速评估。

与 run_batch_eval.py 的区别：
  - 使用 /batch_render 一次渲染 N 帧（而非逐帧渲染）
  - 模型 predict_action 以 batch=N 调用
  - 不同长度的任务动态调度：短任务完成后立即补入新任务

用法：
    python run_parallel_eval.py \
        --checkpoint ~/best_checkpoints/exp013_step_62556 \
        --framework-code ~/vla/starVLA-4B \
        --exp-name exp013 \
        --num-slots 4
"""

import os, sys, json, time, glob, traceback, base64, argparse, signal
import numpy as np
from collections import deque
from pathlib import Path
from io import BytesIO
from datetime import datetime

from coord_utils import (
    PercentileNormalizer, build_state_vector, apply_action,
    make_server_pose, load_reference_trajectory, init_euler_from_ref,
    detect_delta_semantics_from_meta, detect_delta_frame_from_meta,
    extract_normalized_actions, sanitize_lora_adapter_config,
)
from action_ensembler import ActionChunkEnsembler

# =====================================================================
# 命令行参数
# =====================================================================
def parse_args():
    p = argparse.ArgumentParser(description='并行闭环评估')
    p.add_argument('--checkpoint', type=str, required=True)
    p.add_argument('--config', type=str, default=None)
    p.add_argument('--framework-code', type=str, default='/home/user/vla/starVLA-4B')
    p.add_argument('--eval-data', type=str,
                   default='/home/user/vla/starVLA/eval_system/eval_json_data')
    p.add_argument('--results-dir', type=str,
                   default='/home/user/vla/starVLA/eval_system/results')
    p.add_argument('--server-url', type=str, default='http://127.0.0.1:8082')
    p.add_argument('--exp-name', type=str, default=None)
    p.add_argument('--max-tasks', type=int, default=0)
    p.add_argument('--num-slots', type=int, default=4, help='并行任务数')
    p.add_argument('--device', type=str, default='cuda:0')
    p.add_argument('--stats-path', type=str,
                   default=None,
                   help='反归一化统计量文件；不填则自动使用训练数据目录下的 stats_{hz}hz.json')
    p.add_argument('--history-window', type=int, default=4, help='历史动作窗口大小 K')
    p.add_argument('--ensemble-mode', type=str, default='linear_decay',
                   choices=['first', 'uniform', 'linear_decay', 'exponential_decay'],
                   help='动作块集成模式')
    p.add_argument('--success-threshold', type=float, default=0.5,
                   help='成功判定阈值（XY 平面到目标距离，单位米）')
    p.add_argument('--image-size', type=int, default=0,
                   help='可选输入图像边长(像素)。>0 时先缩放为正方形再送入模型，用于降低显存占用。')
    p.add_argument('--delta-frame', type=str, default='auto',
                   choices=['auto', 'global', 'trajectory_local', 'body_local'],
                   help='位置增量语义；auto 时从训练数据 meta_{hz}hz 自动读取 delta_config.position_frame')
    p.add_argument('--body-local-position-reference', type=str, default='auto',
                   choices=['auto', 'prev_frame_yaw', 'current_frame_yaw'],
                   help='body_local 位置增量参考系；auto 从 meta 读取（默认回退 prev_frame_yaw）')
    p.add_argument('--motion-reference', type=str, default='auto',
                   choices=['auto', 'prev_frame_yaw', 'current_frame_yaw'],
                   help='body_local 运动量(vel/acc)参考系；auto 从 meta 读取')
    return p.parse_args()

# =====================================================================
# 全局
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


def resolve_stats_path(args, cfg) -> str:
    if args.stats_path:
        return args.stats_path

    vla_data = cfg.get("datasets", {}).get("vla_data", {})
    data_cfg = cfg.get("data", {})
    data_dir = vla_data.get("data_dir") or data_cfg.get("data_dir")
    freq = int(data_cfg.get("frequency", vla_data.get("frequency", 10)))

    if not data_dir:
        raise ValueError("Cannot auto-resolve stats path: data_dir missing in config; please pass --stats-path.")

    path = os.path.join(data_dir, f"stats_{freq}hz.json")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Cannot find required unified stats file: {path}. "
            "Please regenerate stats with rebuild_training_meta_from_csv.py or pass --stats-path."
        )
    return path


def resolve_data_dir_and_freq(cfg):
    vla_data = cfg.get("datasets", {}).get("vla_data", {})
    data_cfg = cfg.get("data", {})
    data_dir = vla_data.get("data_dir") or data_cfg.get("data_dir")
    freq = int(data_cfg.get("frequency", vla_data.get("frequency", 10)))
    if not data_dir:
        raise ValueError("Cannot resolve data_dir from config.")
    return str(data_dir), int(freq)


def resolve_delta_semantics(args, cfg) -> tuple[str, str, str]:
    data_dir, freq = resolve_data_dir_and_freq(cfg)
    detected = detect_delta_semantics_from_meta(data_dir=data_dir, frequency=freq)

    delta_frame = str(args.delta_frame)
    if delta_frame == "auto":
        delta_frame = str(detected["position_frame"])

    body_local_position_reference = str(args.body_local_position_reference)
    if body_local_position_reference == "auto":
        body_local_position_reference = str(detected.get("body_local_position_reference", "prev_frame_yaw"))

    motion_reference = str(args.motion_reference)
    if motion_reference == "auto":
        motion_reference = str(detected.get("motion_reference", "prev_frame_yaw"))

    if delta_frame != "body_local":
        body_local_position_reference = "global"
        motion_reference = "global"

    return str(delta_frame), str(body_local_position_reference), str(motion_reference)

# =====================================================================
# 模型加载（与 run_batch_eval.py 相同）
# =====================================================================
def load_model(ckpt_dir, config_path, framework_code_dir, device):
    sys.path.insert(0, framework_code_dir)
    os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

    import torch
    from omegaconf import OmegaConf
    from peft import PeftModel

    config_file = config_path or os.path.join(ckpt_dir, 'config.yaml')
    try:
        from starVLA.config.config_loader import load_config
        cfg = load_config(config_file)
    except ImportError:
        cfg = OmegaConf.load(config_file)

    framework_name = cfg.framework.name
    action_dim = cfg.framework.action_model.action_dim
    use_depth = cfg.framework.qwenvl.get('use_depth', False)
    print(f"[模型] 框架={framework_name}, action_dim={action_dim}, use_depth={use_depth}", flush=True)

    from starVLA.model.framework import build_framework
    model = build_framework(cfg)

    lora_path = os.path.join(ckpt_dir, 'lora_adapter')
    if os.path.exists(lora_path):
        print(f"[模型] 加载 LoRA: {lora_path}", flush=True)
        sanitize_lora_adapter_config(lora_path)
        model.qwen_vl_interface.model = PeftModel.from_pretrained(
            model.qwen_vl_interface.model, lora_path)
        model.qwen_vl_interface.model = model.qwen_vl_interface.model.merge_and_unload()

    weights_path = os.path.join(ckpt_dir, 'trainable_weights.pt')
    if os.path.exists(weights_path):
        print(f"[模型] 加载权重: {weights_path}", flush=True)
        weights = torch.load(weights_path, map_location='cpu', weights_only=False)
        if 'action_model' in weights:
            model.action_model.load_state_dict(weights['action_model'])
        else:
            model.load_state_dict(weights, strict=False)

    model.eval()
    model.to(device)
    print(f"[模型] 加载完成，已移至 {device}", flush=True)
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
            d = r.json()
            return d.get('status') == 'ok', d.get('num_slots', 1)
        except:
            time.sleep(2)
    return False, 0

def server_batch_render(poses):
    """批量渲染，返回 PIL Image 列表"""
    r = requests.post(f"{SERVER_URL}/batch_render",
                      json={'poses': poses}, timeout=120)
    data = r.json()
    if isinstance(data, dict) and 'error' in data:
        raise RuntimeError(f"批量渲染错误: {data['error']}")
    images = []
    for item in data:
        raw = base64.b64decode(item['rgb'])
        img = Image.open(BytesIO(raw)).convert('RGB')
        images.append(img)
    return images

def server_batch_reset(slot_configs):
    r = requests.post(f"{SERVER_URL}/batch_reset",
                      json={'slots': slot_configs}, timeout=120)
    return r.json()


def _coerce_action_chunks(actions: np.ndarray, batch_size: int, action_dim: int) -> np.ndarray:
    """规范化模型输出为 [B, H, D]。"""
    arr = np.asarray(actions, dtype=np.float32)
    if arr.ndim == 1:
        if batch_size != 1:
            raise ValueError(f"Ambiguous 1D actions for batch_size={batch_size}: shape={arr.shape}")
        arr = arr.reshape(1, 1, -1)
    elif arr.ndim == 2:
        if batch_size == 1:
            arr = arr[np.newaxis, ...]  # [H, D] -> [1, H, D]
        elif arr.shape[0] == batch_size and arr.shape[1] == action_dim:
            arr = arr[:, np.newaxis, :]  # [B, D] -> [B, 1, D]
        else:
            raise ValueError(
                f"Cannot infer [B,H,D] from 2D actions with batch_size={batch_size}: shape={arr.shape}"
            )
    elif arr.ndim != 3:
        raise ValueError(f"Unsupported action ndim={arr.ndim}, shape={arr.shape}")

    if arr.shape[0] != batch_size:
        raise ValueError(f"Batch mismatch: expected B={batch_size}, got {arr.shape[0]}")
    if arr.shape[-1] != action_dim:
        raise ValueError(f"Action dim mismatch: expected D={action_dim}, got {arr.shape[-1]}")
    return arr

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
    pp, rp = pred[:, :3], ref[:, :3]
    n, m = len(pp), len(rp)
    cost = np.full((n+1, m+1), np.inf)
    cost[0, 0] = 0.0
    for i in range(1, n+1):
        for j in range(1, m+1):
            d = np.linalg.norm(pp[i-1] - rp[j-1])
            cost[i, j] = d + min(cost[i-1, j], cost[i, j-1], cost[i-1, j-1])
    dtw = cost[n, m]
    rl = np.sum(np.linalg.norm(np.diff(rp, axis=0), axis=1))
    if rl < 1e-6:
        rl = 1.0
    return float(np.exp(-dtw / (rl * max(n, m))))




# =====================================================================
# 任务槽位
# =====================================================================
class TaskSlot:
    """并行任务槽位

    内部 euler 全部使用 model 顺序 [roll, yaw, pitch]。
    仅在 get_reset_config / get_render_pose 发送给 server 时转换为
    标准 RPY [roll, pitch, yaw]。
    """

    def __init__(self, slot_id, task_file, task_data, normalizer=None,
                 history_window=4, action_dim=12, ensemble_mode='linear_decay',
                 action_horizon=16, threshold=0.5, delta_frame='global',
                 body_local_position_reference='prev_frame_yaw',
                 motion_reference='prev_frame_yaw'):
        self.slot_id = slot_id
        self.task_file = task_file
        self.fname = os.path.basename(task_file)
        self.normalizer = normalizer
        self.action_dim = action_dim
        self.threshold = float(threshold)
        self.delta_frame = str(delta_frame)
        self.body_local_position_reference = str(body_local_position_reference)
        self.motion_reference = str(motion_reference)
        self.instruction = task_data['instruction']

        self.ref_traj = load_reference_trajectory(task_data)
        self.T = len(self.ref_traj)
        self.use_obj = task_data.get('use_obj', 0)
        self.has_target = bool(self.use_obj)
        self.target_pos = np.array(task_data.get('target_pos', [0, 0, 0]))

        self.pos = self.ref_traj[0, :3].copy()
        self.euler = init_euler_from_ref(self.ref_traj)
        self.yaw_anchor = float(self.euler[1])  # model order [roll, yaw, pitch]
        self.prev_pos = self.pos.copy()
        self.prev_euler = self.euler.copy()
        self.vel = np.zeros(3, dtype=np.float32)
        self.acc = np.zeros(3, dtype=np.float32)
        self.pred_trajectory = [np.concatenate([self.pos, self.euler]).copy()]
        self.step = 0

        self.history_window = history_window
        self.history_buffer = deque(
            [np.zeros(action_dim, dtype=np.float32) for _ in range(history_window)],
            maxlen=history_window,
        )

        self.ensembler = ActionChunkEnsembler(
            horizon=action_horizon, action_dim=action_dim, weight_mode=ensemble_mode)
        self.is_success = False
        self.term_reason = "Running"

    def is_complete(self):
        if self.has_target:
            dist_to_target = float(np.linalg.norm(self.pos[:2] - self.target_pos[:2]))
            if dist_to_target < self.threshold:
                self.is_success = True
                self.term_reason = "Success"
                return True

        if self.step >= self.T - 1:
            if self.term_reason == "Running":
                self.term_reason = "TrajectoryEnd"
            return True

        return False

    def get_reset_config(self):
        pose = make_server_pose(self.pos, self.euler)
        cfg = {'slot_id': self.slot_id, **pose}
        if self.use_obj:
            cfg['instruction'] = self.instruction
            cfg['target_position'] = self.target_pos.tolist()
        return cfg

    def get_render_pose(self):
        pose = make_server_pose(self.pos, self.euler)
        return {'slot_id': self.slot_id, **pose}

    def get_state_vector(self):
        """构造归一化 state 向量 (6D/PW 或 12D/PWVA，与 V2 dataloader 一致)。"""
        return build_state_vector(
            self.pos, self.prev_pos, self.euler, self.prev_euler,
            self.vel, self.acc, self.normalizer,
            action_dim=self.action_dim,
            delta_frame=self.delta_frame,
            yaw_anchor=self.yaw_anchor,
            body_local_position_reference=self.body_local_position_reference,
            motion_reference=self.motion_reference,
        )

    def get_history_actions(self):
        """返回 [K, action_dim] 归一化历史动作"""
        return np.array(list(self.history_buffer), dtype=np.float32)

    def step_action(self, model_output):
        """model_output: [H, D] 归一化 numpy 数组

        1. 送入 ensembler 做时序加权
        2. 选出本步动作 (归一化)
        3. 存 history buffer
        4. 反归一化 → apply_action (内部 model euler 顺序，无 swap)
        """
        chunk = model_output if model_output.ndim == 2 else model_output[np.newaxis]
        self.ensembler.add_chunk(chunk)
        norm_action = self.ensembler.get_action()

        self.history_buffer.append(norm_action.copy())

        self.prev_pos = self.pos.copy()
        self.prev_euler = self.euler.copy()

        denorm = self.normalizer.denormalize_action(norm_action, action_dim=self.action_dim)
        self.pos, self.euler, self.vel, self.acc = apply_action(
            self.pos, self.euler, denorm,
            delta_frame=self.delta_frame,
            yaw_anchor=self.yaw_anchor,
            body_local_position_reference=self.body_local_position_reference,
            motion_reference=self.motion_reference,
        )

        self.pred_trajectory.append(np.concatenate([self.pos, self.euler]).copy())
        self.ensembler.step()
        self.step += 1

    def get_result(self):
        pred = np.array(self.pred_trajectory)
        ate = compute_ate(pred, self.ref_traj)
        fde = compute_fde(pred, self.ref_traj)
        ndtw = compute_ndtw(pred, self.ref_traj)
        dist_to_target = float(np.linalg.norm(self.pos[:2] - self.target_pos[:2])) if self.has_target else None
        return {
            'file': self.fname,
            'instruction': self.instruction,
            'T': self.T,
            'T_actual': self.step,
            'has_target': self.has_target,
            'dist_to_target': dist_to_target,
            'is_success': self.is_success,
            'termination_reason': self.term_reason,
            'success_threshold': self.threshold,
            'delta_frame': self.delta_frame,
            'body_local_position_reference': self.body_local_position_reference,
            'motion_reference': self.motion_reference,
            'ate': ate, 'fde': fde, 'ndtw': ndtw,
            'pred_trajectory': pred.tolist(),
            'ref_trajectory': self.ref_traj.tolist(),
        }

# =====================================================================
# 主评估循环
# =====================================================================
def _make_slot(
    slot_id,
    task_file,
    normalizer,
    action_dim,
    action_horizon,
    success_threshold,
    delta_frame,
    body_local_position_reference,
    motion_reference,
):
    with open(task_file) as fh:
        td = json.load(fh)
    return TaskSlot(slot_id, task_file, td, normalizer=normalizer,
                    history_window=ARGS.history_window, action_dim=action_dim,
                    ensemble_mode=ARGS.ensemble_mode, action_horizon=action_horizon,
                    threshold=success_threshold, delta_frame=delta_frame,
                    body_local_position_reference=body_local_position_reference,
                    motion_reference=motion_reference)


def run_parallel_eval(model, eval_files, completed, num_slots,
                      normalizer=None, action_dim=12, action_horizon=16, success_threshold=0.5,
                      delta_frame='global',
                      body_local_position_reference='prev_frame_yaw',
                      motion_reference='prev_frame_yaw'):
    import torch

    task_queue = []
    for f in eval_files:
        fname = os.path.basename(f)
        if fname not in completed:
            task_queue.append(f)

    print(f"[并行] {len(task_queue)} 个待评估任务，{num_slots} 个并行槽位", flush=True)
    if not task_queue:
        return list(completed.values()), []

    results = list(completed.values())
    failed = []
    slots = [None] * num_slots
    total_tasks = len(eval_files)
    done_count = len(completed)

    slots_to_reset = []
    for i in range(min(num_slots, len(task_queue))):
        tf = task_queue.pop(0)
        slots[i] = _make_slot(
            i, tf, normalizer, action_dim, action_horizon, success_threshold, delta_frame,
            body_local_position_reference, motion_reference,
        )
        slots_to_reset.append(slots[i].get_reset_config())

    if slots_to_reset:
        server_batch_reset(slots_to_reset)

    start_time = time.time()
    iteration = 0
    last_save_time = time.time()

    while any(s is not None for s in slots):
        if SHUTDOWN:
            print("[并行] 收到中断，保存进度...", flush=True)
            break

        # 收集活跃槽位
        active = [(i, s) for i, s in enumerate(slots) if s is not None]
        if not active:
            break

        try:
            # 1) 批量渲染
            poses = [s.get_render_pose() for _, s in active]
            images = server_batch_render(poses)

            # 2) 批量推理（含 state + history 条件）
            proc_images = images
            if ARGS.image_size and ARGS.image_size > 0:
                proc_images = [
                    img.resize((ARGS.image_size, ARGS.image_size), Image.BICUBIC)
                    for img in images
                ]

            examples = [{
                'image': [img],
                'lang': s.instruction,
                'state': s.get_state_vector(),
                'history_actions': s.get_history_actions(),
            } for (_, s), img in zip(active, proc_images)]

            with torch.no_grad():
                output = model.predict_action(examples)

            actions = extract_normalized_actions(output)
            actions = _coerce_action_chunks(
                actions=actions,
                batch_size=len(active),
                action_dim=action_dim,
            )

            # 3) 更新各槽位
            slots_to_reset = []
            for idx, (slot_id, s) in enumerate(active):
                s.step_action(actions[idx])

                if s.is_complete():
                    result = s.get_result()
                    results.append(result)
                    done_count += 1
                    status = f"Success(dist={result['dist_to_target']:.3f}m)" if result['is_success'] else result['termination_reason']
                    print(f"  [{done_count}/{total_tasks}] {s.fname} | "
                          f"ATE={result['ate']:.4f} FDE={result['fde']:.4f} "
                          f"NDTW={result['ndtw']:.4f} (T={s.T}, exec={result['T_actual']}) "
                          f"{status}", flush=True)

                    # 补入下一个任务
                    if task_queue:
                        tf = task_queue.pop(0)
                        try:
                            slots[slot_id] = _make_slot(
                                slot_id, tf, normalizer, action_dim, action_horizon, success_threshold, delta_frame,
                                body_local_position_reference, motion_reference,
                            )
                            slots_to_reset.append(slots[slot_id].get_reset_config())
                        except Exception as e:
                            print(f"  [错误] 加载 {tf}: {e}", flush=True)
                            failed.append({'file': os.path.basename(tf), 'error': str(e)})
                            slots[slot_id] = None
                    else:
                        slots[slot_id] = None

            # 4) 重置新任务的槽位
            if slots_to_reset:
                server_batch_reset(slots_to_reset)

        except Exception as e:
            print(f"  [错误] 批次迭代: {e}", flush=True)
            traceback.print_exc()
            # 对所有活跃槽位做容错
            for slot_id, s in active:
                if s is not None:
                    failed.append({'file': s.fname, 'error': str(e)})
                    if task_queue:
                        tf = task_queue.pop(0)
                        try:
                            slots[slot_id] = _make_slot(
                                slot_id, tf, normalizer, action_dim, action_horizon, success_threshold, delta_frame,
                                body_local_position_reference, motion_reference,
                            )
                        except:
                            slots[slot_id] = None
                    else:
                        slots[slot_id] = None
            time.sleep(2)
            continue

        iteration += 1

        # 定期保存进度（每 30 秒）
        if time.time() - last_save_time > 30:
            _save_progress(results, failed, start_time)
            last_save_time = time.time()

        # 定期健康检查
        if iteration % 200 == 0:
            ok, _ = server_health()
            if not ok:
                print("[并行] 服务器连接丢失，等待 30 秒...", flush=True)
                time.sleep(30)
                ok, _ = server_health()
                if not ok:
                    print("[并行] 服务器仍不可用，终止。", flush=True)
                    break

    _save_progress(results, failed, start_time)
    return results, failed

# =====================================================================
# 进度管理
# =====================================================================
PROGRESS_FILE = None

def _save_progress(results, failed, start_time):
    if PROGRESS_FILE:
        with open(PROGRESS_FILE, 'w') as f:
            json.dump({
                'results': results, 'failed': failed,
                'elapsed': round(time.time() - start_time, 1),
                'last_update': datetime.now().isoformat()
            }, f)

# =====================================================================
# 主函数
# =====================================================================
def main():
    global SERVER_URL, ARGS, PROGRESS_FILE
    ARGS = parse_args()
    SERVER_URL = ARGS.server_url

    os.makedirs(ARGS.results_dir, exist_ok=True)

    exp_name = ARGS.exp_name
    if not exp_name:
        bn = os.path.basename(ARGS.checkpoint.rstrip('/'))
        exp_name = bn.split('_step_')[0] if '_step_' in bn else bn

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_file = os.path.join(ARGS.results_dir, f'eval_results_{exp_name}_{timestamp}.json')
    PROGRESS_FILE = os.path.join(ARGS.results_dir, f'eval_progress_{exp_name}.json')

    # 检查服务器
    print("[评估] 检查服务器...", flush=True)
    ok, srv_slots = server_health()
    if not ok:
        print("[评估] 错误：服务器不可用！", flush=True)
        sys.exit(1)
    num_slots = min(ARGS.num_slots, srv_slots) if srv_slots > 0 else ARGS.num_slots
    print(f"[评估] 服务器就绪，使用 {num_slots} 个并行槽位。", flush=True)

    # 加载模型
    model, cfg, action_dim, framework_name = load_model(
        ARGS.checkpoint, ARGS.config, ARGS.framework_code, ARGS.device)

    # 收集评估文件
    all_files = sorted(glob.glob(os.path.join(ARGS.eval_data, '*.json')))
    eval_files = [f for f in all_files if not f.endswith('_local.json')]
    if ARGS.max_tasks > 0:
        eval_files = eval_files[:ARGS.max_tasks]

    # 断点续评
    completed = {}
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE) as f:
            saved = json.load(f)
        completed = {r['file']: r for r in saved.get('results', [])}
        print(f"[评估] 从断点恢复：{len(completed)}/{len(eval_files)} 已完成。", flush=True)

    print(f"[评估] {exp_name}: {len(eval_files)} 总任务, "
          f"{len(eval_files)-len(completed)} 待评估, "
          f"框架={framework_name}, action_dim={action_dim}", flush=True)

    # 加载百分位归一化器
    data_dir, freq = resolve_data_dir_and_freq(cfg)
    stats_path = resolve_stats_path(ARGS, cfg)
    normalizer = PercentileNormalizer(stats_path)
    normalizer.align_with_meta(data_dir=data_dir, frequency=freq)
    print(
        f"[评估] 百分位统计量: {stats_path} (可用: {normalizer.available}, meta_aligned=True, hz={freq})",
        flush=True,
    )
    delta_frame, body_local_position_reference, motion_reference = resolve_delta_semantics(ARGS, cfg)
    print(
        f"[评估] delta_frame={delta_frame}, "
        f"body_local_position_reference={body_local_position_reference}, "
        f"motion_reference={motion_reference}",
        flush=True,
    )

    action_horizon = cfg.framework.action_model.get('action_horizon',
                     cfg.framework.action_model.get('chunk_len', 16))

    # 并行评估
    t0 = time.time()
    results, failed = run_parallel_eval(model, eval_files, completed, num_slots, normalizer,
                                         action_dim=action_dim, action_horizon=action_horizon,
                                         success_threshold=ARGS.success_threshold,
                                         delta_frame=delta_frame,
                                         body_local_position_reference=body_local_position_reference,
                                         motion_reference=motion_reference)
    elapsed = time.time() - t0

    # 汇总
    if results:
        ates = [r['ate'] for r in results]
        fdes = [r['fde'] for r in results]
        ndtws = [r['ndtw'] for r in results]
        target_results = [r for r in results if r.get('has_target', False)]
        success_count = sum(1 for r in target_results if r.get('is_success', False))
        target_tasks = len(target_results)
        success_rate = round((success_count / target_tasks) * 100.0, 2) if target_tasks else None
        summary = {
            'experiment': exp_name, 'framework': framework_name,
            'action_dim': action_dim,
            'total_tasks': len(eval_files), 'completed': len(results),
            'failed': len(failed), 'elapsed_seconds': round(elapsed, 1),
            'num_parallel_slots': num_slots,
            'target_tasks': target_tasks,
            'success_count': success_count,
            'success_rate_percent': success_rate,
            'success_threshold_m': ARGS.success_threshold,
            'delta_frame': delta_frame,
            'body_local_position_reference': body_local_position_reference,
            'motion_reference': motion_reference,
            'avg_ate': round(np.mean(ates), 4),
            'avg_fde': round(np.mean(fdes), 4),
            'avg_ndtw': round(np.mean(ndtws), 4),
            'median_ate': round(np.median(ates), 4),
            'median_fde': round(np.median(fdes), 4),
            'median_ndtw': round(np.median(ndtws), 4),
        }
    else:
        summary = {
            'experiment': exp_name,
            'completed': 0,
            'failed': len(failed),
            'target_tasks': 0,
            'success_count': 0,
            'success_rate_percent': None,
            'success_threshold_m': ARGS.success_threshold,
            'delta_frame': delta_frame,
            'body_local_position_reference': body_local_position_reference,
            'motion_reference': motion_reference,
        }

    final = {
        'summary': summary, 'results': results, 'failed': failed,
        'config': {
            'checkpoint': ARGS.checkpoint, 'framework': framework_name,
            'stats_path': stats_path,
            'delta_frame': delta_frame,
            'body_local_position_reference': body_local_position_reference,
            'motion_reference': motion_reference,
            'action_dim': action_dim, 'num_parallel_slots': num_slots,
            'success_threshold_m': ARGS.success_threshold,
        }
    }
    with open(results_file, 'w') as f:
        json.dump(final, f, indent=2)

    print(f"\n{'='*60}", flush=True)
    print(f"评估完成: {exp_name}", flush=True)
    print(f"{'='*60}", flush=True)
    for k, v in summary.items():
        print(f"  {k}: {v}", flush=True)
    print(f"结果: {results_file}", flush=True)

if __name__ == '__main__':
    main()

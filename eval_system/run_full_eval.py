#!/usr/bin/env python3
"""
全量批次评估脚本 v3
====================
闭环评估流程：渲染图像 → 模型推理 → 应用动作 → 重复，直到轨迹结束。

架构说明：
  本脚本作为评估客户端，通过 HTTP 与 Isaac Sim 渲染服务器通信。
  服务器负责渲染，本脚本负责模型推理和轨迹累积。

动作格式：
  PW(6D):   [Δx, Δy, Δz, Δroll, Δyaw, Δpitch]
  PWVA(12D):[Δx, Δy, Δz, Δroll, Δyaw, Δpitch, vx, vy, vz, ax, ay, az]

内部欧拉角顺序统一为模型顺序 [roll, yaw, pitch]，
通过 coord_utils.apply_action() 完成累积与角度 wrap。

使用方式：
  在 uav-vla conda 环境下运行（需先启动 Isaac Sim 服务器）：
    python run_full_eval.py
"""

import os, sys, json, time, glob, traceback, signal, base64
from collections import deque
import numpy as np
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
# 全局路径配置
# =====================================================================
# 模型检查点目录（包含 config.yaml、lora_adapter/、trainable_weights.pt）
CKPT_DIR = "/home/user/vla/exp007_qwen3-2b_nodepth_oft_pwva_20260221_022746-step58000"
# 评估数据目录（统一使用 eval_system 下的数据）
EVAL_DATA_DIR = "/home/user/vla/starVLA/eval_system/eval_json_data"
# 评估结果输出目录
RESULTS_DIR = "/home/user/vla/starVLA/eval_system/results"
# Isaac Sim 渲染服务器地址
SERVER_URL = "http://127.0.0.1:8082"

# =====================================================================
# 环境设置
# =====================================================================
# 使用 HuggingFace 镜像站加速模型下载（国内网络环境）
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
# 将 starVLA 框架加入 Python 路径，以便导入模型定义
sys.path.insert(0, '/home/user/vla/starVLA-FullExp')

import argparse
import torch
import requests
from PIL import Image
from omegaconf import OmegaConf
from peft import PeftModel  # LoRA 适配器加载
from scipy.spatial.distance import directed_hausdorff

ARGS = None  # Set by main() after parse_args(); used by evaluate_task for history_window

# =====================================================================
# 模型加载
# =====================================================================
def load_model():
    """
    加载评估模型（Qwen3-VL-2B + OFT + PWVA）。

    加载流程：
      1. 从 config.yaml 构建框架（包含 qwen_vl_interface + action_model）
      2. 加载 LoRA 适配器并合并到基础模型中
      3. 加载 action_model 的可训练权重
      4. 设置为评估模式并移至 GPU

    Returns:
        加载完成的模型对象
    """
    print("[模型] 正在加载...", flush=True)
    from starVLA.model.framework import build_framework

    # 从检查点目录加载训练配置
    config_file = os.path.join(CKPT_DIR, 'config.yaml')
    try:
        from starVLA.config.config_loader import load_config
        cfg = load_config(config_file)
    except ImportError:
        from omegaconf import OmegaConf
        cfg = OmegaConf.load(config_file)
    model = build_framework(cfg)
    framework_name = cfg.framework.name
    action_dim = int(cfg.framework.action_model.action_dim)
    print(f"[模型] 框架={framework_name}, action_dim={action_dim}", flush=True)

    # 加载 LoRA 适配器（用于微调视觉语言模型）
    lora_path = os.path.join(CKPT_DIR, 'lora_adapter')
    sanitize_lora_adapter_config(lora_path)
    model.qwen_vl_interface.model = PeftModel.from_pretrained(
        model.qwen_vl_interface.model, lora_path
    )
    # 合并 LoRA 权重到基础模型（推理时更高效）
    model.qwen_vl_interface.model = model.qwen_vl_interface.model.merge_and_unload()

    # 加载动作模型的可训练权重
    # 注意：trainable_weights.pt 的结构是 {'action_model': {state_dict}}
    # 必须用 model.action_model.load_state_dict() 加载，而非 model.load_state_dict()
    # 后者使用 strict=False 会静默跳过所有键（因为前缀不匹配）
    weights_path = os.path.join(CKPT_DIR, 'trainable_weights.pt')
    weights = torch.load(weights_path, map_location='cpu', weights_only=False)
    if 'action_model' in weights:
        model.action_model.load_state_dict(weights['action_model'])
        print("[模型] action_model 权重已正确加载。", flush=True)
    else:
        # 兜底：如果权重格式不同，尝试直接加载（可能不完整）
        model.load_state_dict(weights, strict=False)

    model.eval()       # 设置为评估模式（关闭 dropout 等）
    model.to('cuda:0') # 移至 GPU
    print("[模型] 加载完成。", flush=True)
    return model, cfg, action_dim, framework_name


def resolve_stats_path(args, cfg) -> str:
    if getattr(args, "stats_path", None):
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

    delta_frame = str(getattr(args, "delta_frame", "auto"))
    if delta_frame == "auto":
        delta_frame = str(detected["position_frame"])

    body_local_position_reference = str(getattr(args, "body_local_position_reference", "auto"))
    if body_local_position_reference == "auto":
        body_local_position_reference = str(detected.get("body_local_position_reference", "prev_frame_yaw"))

    motion_reference = str(getattr(args, "motion_reference", "auto"))
    if motion_reference == "auto":
        motion_reference = str(detected.get("motion_reference", "prev_frame_yaw"))

    if delta_frame != "body_local":
        body_local_position_reference = "global"
        motion_reference = "global"

    return str(delta_frame), str(body_local_position_reference), str(motion_reference)


# =====================================================================
# 服务器通信
# =====================================================================
def server_health(retries=3):
    """
    检查 Isaac Sim 渲染服务器是否就绪。

    Args:
        retries: 最大重试次数

    Returns:
        服务器是否可用
    """
    for _ in range(retries):
        try:
            r = requests.get(f"{SERVER_URL}/health", timeout=10)
            return r.json().get('status') == 'ok'
        except:
            time.sleep(2)  # 连接失败时等待后重试
    return False


def server_reset(pos, euler_model, instruction=None, target_pos=None):
    """pos, euler_model: model euler 顺序 [roll, yaw, pitch]"""
    payload = make_server_pose(pos, euler_model)
    if instruction:
        payload['instruction'] = instruction
    if target_pos is not None:
        payload['target_position'] = target_pos.tolist() if hasattr(target_pos, 'tolist') else target_pos
    r = requests.post(f"{SERVER_URL}/reset", json=payload, timeout=60)
    return r.json()


def server_render(pos, euler_model):
    """pos, euler_model: model euler 顺序 [roll, yaw, pitch]"""
    payload = make_server_pose(pos, euler_model)
    r = requests.post(f"{SERVER_URL}/render", json=payload, timeout=60)
    data = r.json()
    if 'error' in data:
        raise RuntimeError(f"渲染错误: {data['error']}")
    raw = base64.b64decode(data['rgb'])
    img = Image.open(BytesIO(raw)).convert('RGB')
    return img, data.get('stats', {})


NORMALIZER = None
ARGS = None
DELTA_FRAME = "global"
BODY_LOCAL_POSITION_REFERENCE = "global"
MOTION_REFERENCE = "global"


def _coerce_single_task_actions(actions: np.ndarray, action_dim: int) -> np.ndarray:
    """规范化单任务输出为 [H, D]。"""
    arr = np.asarray(actions, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    elif arr.ndim == 2:
        pass
    elif arr.ndim == 3:
        if arr.shape[0] != 1:
            raise ValueError(f"Single-task eval expects B=1 when ndim=3, got shape={arr.shape}")
        arr = arr[0]
    else:
        raise ValueError(f"Unsupported action ndim={arr.ndim}, shape={arr.shape}")

    if arr.shape[-1] != action_dim:
        raise ValueError(f"Action dim mismatch: expected D={action_dim}, got {arr.shape[-1]}")
    return arr

# =====================================================================
# 评估指标计算
# =====================================================================
def compute_ate(pred_traj, ref_traj):
    """
    计算平均轨迹误差（Average Trajectory Error）。

    对齐两条轨迹的长度后，计算每个时间步的欧几里得位置误差，取平均。

    Args:
        pred_traj: 预测轨迹 [T, 6]（x,y,z,roll,pitch,yaw）
        ref_traj: 参考轨迹 [T, 6]

    Returns:
        ATE 值（米）
    """
    n = min(len(pred_traj), len(ref_traj))
    errors = np.linalg.norm(pred_traj[:n, :3] - ref_traj[:n, :3], axis=1)
    return float(np.mean(errors))


def compute_fde(pred_traj, ref_traj):
    """
    计算终点位移误差（Final Displacement Error）。

    仅比较轨迹最后一个时间步的位置差异。

    Args:
        pred_traj: 预测轨迹 [T, 6]
        ref_traj: 参考轨迹 [T, 6]

    Returns:
        FDE 值（米）
    """
    n = min(len(pred_traj), len(ref_traj))
    return float(np.linalg.norm(pred_traj[n-1, :3] - ref_traj[n-1, :3]))


def compute_ndtw(pred_traj, ref_traj):
    """
    计算归一化动态时间规整（Normalized Dynamic Time Warping）。

    步骤：
      1. 构建 DTW 代价矩阵（欧几里得距离）
      2. 使用动态规划求最优对齐路径的累积代价
      3. 用参考轨迹长度和步数归一化
      4. 通过指数函数映射到 [0, 1]，越高越好

    Args:
        pred_traj: 预测轨迹 [T, 6]
        ref_traj: 参考轨迹 [T, 6]

    Returns:
        NDTW 值（0~1，越高越好）
    """
    pred_pos = pred_traj[:, :3]  # 只使用位置分量
    ref_pos = ref_traj[:, :3]
    n, m = len(pred_pos), len(ref_pos)

    # 构建 DTW 代价矩阵（动态规划）
    cost = np.full((n + 1, m + 1), np.inf)
    cost[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d = np.linalg.norm(pred_pos[i-1] - ref_pos[j-1])
            cost[i, j] = d + min(cost[i-1, j], cost[i, j-1], cost[i-1, j-1])

    dtw_dist = cost[n, m]

    # 计算参考轨迹的路径长度（相邻点距离之和）用于归一化
    ref_lengths = np.sum(np.linalg.norm(np.diff(ref_pos, axis=0), axis=1))
    if ref_lengths < 1e-6:
        ref_lengths = 1.0  # 避免除以零（静止轨迹）

    # 指数归一化：NDTW = exp(-DTW / (路径长度 × 步数))
    ndtw = np.exp(-dtw_dist / (ref_lengths * max(n, m)))
    return float(ndtw)


# =====================================================================
# 单任务闭环评估
# =====================================================================
def evaluate_task(model, task_file, task_idx, total, action_dim: int, action_horizon: int = 16):
    """对单个任务执行闭环评估。内部 euler 全部使用 model 顺序 [roll, yaw, pitch]。"""
    with open(task_file) as f:
        task = json.load(f)

    instruction = task['instruction']
    ref_traj = load_reference_trajectory(task)
    T = len(ref_traj)
    use_obj = task.get('use_obj', 0)
    target_pos = np.array(task.get('target_pos', [0, 0, 0]))
    has_target = bool(use_obj)
    fname = os.path.basename(task_file)

    print(f"\n[{task_idx+1}/{total}] {fname} | {instruction} | T={T}", flush=True)

    pos = ref_traj[0, :3].copy()
    euler = init_euler_from_ref(ref_traj)
    yaw_anchor = float(euler[1])  # model order [roll, yaw, pitch]
    prev_pos = pos.copy()
    prev_euler = euler.copy()
    vel = np.zeros(3, dtype=np.float32)
    acc = np.zeros(3, dtype=np.float32)

    history_window = ARGS.history_window
    history_buffer = deque(
        [np.zeros(action_dim, dtype=np.float32) for _ in range(history_window)],
        maxlen=history_window)

    ensembler = ActionChunkEnsembler(
        horizon=action_horizon, action_dim=action_dim,
        weight_mode=ARGS.ensemble_mode)

    server_reset(
        pos, euler,
        instruction=instruction if use_obj else None,
        target_pos=target_pos if use_obj else None)

    pred_trajectory = [np.concatenate([pos, euler]).copy()]
    is_success = False
    termination_reason = "TrajectoryEnd"
    if has_target:
        init_dist = float(np.linalg.norm(pos[:2] - target_pos[:2]))
        if init_dist < ARGS.success_threshold:
            is_success = True
            termination_reason = "Success"

    for step in range(T - 1):
        if is_success:
            break

        img, stats = server_render(pos, euler)
        if stats.get('max', 0) == 0:
            print(f"  [警告] 第 {step} 步渲染全黑，正在重试...", flush=True)
            time.sleep(0.5)
            img, stats = server_render(pos, euler)

        state_vec = build_state_vector(
            pos, prev_pos, euler, prev_euler, vel, acc, NORMALIZER,
            action_dim=action_dim,
            delta_frame=DELTA_FRAME,
            yaw_anchor=yaw_anchor,
            body_local_position_reference=BODY_LOCAL_POSITION_REFERENCE,
            motion_reference=MOTION_REFERENCE,
        )

        example = {
            'image': [img], 'lang': instruction,
            'state': state_vec,
            'history_actions': np.array(list(history_buffer), dtype=np.float32),
        }

        with torch.no_grad():
            output = model.predict_action([example])

        actions = extract_normalized_actions(output)
        actions = _coerce_single_task_actions(actions, action_dim=action_dim)

        chunk = actions if actions.ndim == 2 else actions[np.newaxis]
        ensembler.add_chunk(chunk)
        norm_action = ensembler.get_action()

        history_buffer.append(norm_action.copy())

        prev_pos = pos.copy()
        prev_euler = euler.copy()

        denorm = NORMALIZER.denormalize_action(norm_action, action_dim=action_dim)
        pos, euler, vel, acc = apply_action(
            pos, euler, denorm,
            delta_frame=DELTA_FRAME,
            yaw_anchor=yaw_anchor,
            body_local_position_reference=BODY_LOCAL_POSITION_REFERENCE,
            motion_reference=MOTION_REFERENCE,
        )

        pred_trajectory.append(np.concatenate([pos, euler]).copy())
        ensembler.step()
        if has_target:
            dist_to_target = float(np.linalg.norm(pos[:2] - target_pos[:2]))
            if dist_to_target < ARGS.success_threshold:
                is_success = True
                termination_reason = "Success"
                break

    pred_traj = np.array(pred_trajectory)
    dist_to_target = float(np.linalg.norm(pos[:2] - target_pos[:2])) if has_target else None

    ate = compute_ate(pred_traj, ref_traj)
    fde = compute_fde(pred_traj, ref_traj)
    ndtw = compute_ndtw(pred_traj, ref_traj)

    status = f"Success(dist={dist_to_target:.3f}m)" if is_success else termination_reason
    print(f"  ATE={ate:.4f}  FDE={fde:.4f}  NDTW={ndtw:.4f}  {status}", flush=True)

    return {
        'file': fname,
        'instruction': instruction,
        'T': T,  # expert trajectory length
        'T_actual': len(pred_traj) - 1,  # executed steps
        'has_target': has_target,
        'dist_to_target': dist_to_target,
        'is_success': is_success,
        'termination_reason': termination_reason,
        'success_threshold': ARGS.success_threshold,
        'delta_frame': DELTA_FRAME,
        'body_local_position_reference': BODY_LOCAL_POSITION_REFERENCE,
        'motion_reference': MOTION_REFERENCE,
        'ate': ate, 'fde': fde, 'ndtw': ndtw,
        'pred_trajectory': pred_traj.tolist(),
        'ref_trajectory': ref_traj.tolist(),
    }


# =====================================================================
# 参数解析
# =====================================================================
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--history-window', type=int, default=4, help='历史动作窗口大小 K')
    parser.add_argument('--ensemble-mode', type=str, default='linear_decay',
                        choices=['first', 'uniform', 'linear_decay', 'exponential_decay'],
                        help='动作块集成模式')
    parser.add_argument('--stats-path', type=str, default=None,
                        help='反归一化统计量文件；不填则优先自动使用训练数据目录下的 stats_{hz}hz.json')
    parser.add_argument('--success-threshold', type=float, default=0.5,
                        help='成功判定阈值（XY 平面到目标距离，单位米）')
    parser.add_argument('--delta-frame', type=str, default='auto',
                        choices=['auto', 'global', 'trajectory_local', 'body_local'],
                        help='位置增量语义；auto 时从训练数据 meta_{hz}hz 自动读取 delta_config.position_frame')
    parser.add_argument('--body-local-position-reference', type=str, default='auto',
                        choices=['auto', 'prev_frame_yaw', 'current_frame_yaw'],
                        help='body_local 位置增量参考系；auto 从 meta 读取（默认回退 prev_frame_yaw）')
    parser.add_argument('--motion-reference', type=str, default='auto',
                        choices=['auto', 'prev_frame_yaw', 'current_frame_yaw'],
                        help='body_local 运动量(vel/acc)参考系；auto 从 meta 读取')
    return parser.parse_args()


# =====================================================================
# 主函数
# =====================================================================
def main():
    """
    批量评估主入口。

    流程：
      1. 初始化反归一化器
      2. 检查渲染服务器可用性
      3. 加载 VLA 模型
      4. 收集所有非 local 评估文件
      5. 如有进度文件则恢复断点
      6. 逐个任务闭环评估
      7. 每 10 个任务保存进度（支持断点续评）
      7. 每 20 个任务检查服务器健康
      8. 全部完成后保存最终结果和汇总统计
    """
    global NORMALIZER, ARGS, DELTA_FRAME, BODY_LOCAL_POSITION_REFERENCE, MOTION_REFERENCE
    ARGS = parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_file = os.path.join(RESULTS_DIR, f'eval_results_{timestamp}.json')
    progress_file = os.path.join(RESULTS_DIR, 'eval_progress.json')

    # 检查渲染服务器是否就绪
    print("[评估] 正在检查服务器...", flush=True)
    if not server_health():
        print("[评估] 错误：服务器不可用！", flush=True)
        sys.exit(1)
    print("[评估] 服务器就绪。", flush=True)

    # 加载 VLA 模型到 GPU
    model, cfg, action_dim, framework_name = load_model()
    data_dir, freq = resolve_data_dir_and_freq(cfg)
    stats_path = resolve_stats_path(ARGS, cfg)
    NORMALIZER = PercentileNormalizer(stats_path)
    NORMALIZER.align_with_meta(data_dir=data_dir, frequency=freq)
    print(
        f"[评估] 百分位统计量: {stats_path} (可用: {NORMALIZER.available}, meta_aligned=True, hz={freq})",
        flush=True,
    )
    DELTA_FRAME, BODY_LOCAL_POSITION_REFERENCE, MOTION_REFERENCE = resolve_delta_semantics(ARGS, cfg)
    print(
        f"[评估] delta_frame={DELTA_FRAME}, "
        f"body_local_position_reference={BODY_LOCAL_POSITION_REFERENCE}, "
        f"motion_reference={MOTION_REFERENCE}",
        flush=True,
    )
    action_horizon = cfg.framework.action_model.get(
        'action_horizon', cfg.framework.action_model.get('chunk_len', 16)
    )

    # 收集评估文件：只取非 _local.json 的文件（273 个非本地任务）
    all_files = sorted(glob.glob(os.path.join(EVAL_DATA_DIR, '*.json')))
    eval_files = [f for f in all_files if not f.endswith('_local.json')]
    print(f"[评估] 共 {len(eval_files)} 个待评估任务。", flush=True)

    # 断点续评：如果存在进度文件，跳过已完成的任务
    completed = {}
    if os.path.exists(progress_file):
        with open(progress_file) as f:
            saved = json.load(f)
        completed = {r['file']: r for r in saved.get('results', [])}
        print(f"[评估] 从断点恢复：{len(completed)} 个任务已完成。", flush=True)

    results = list(completed.values())  # 已有结果
    failed = []                         # 失败记录
    start_time = time.time()

    for i, fpath in enumerate(eval_files):
        fname = os.path.basename(fpath)
        if fname in completed:
            continue  # 跳过已完成的任务

        try:
            # 每 20 个任务检查一次服务器健康状态
            if i > 0 and i % 20 == 0:
                if not server_health():
                    print("[评估] 服务器连接丢失，等待 30 秒...", flush=True)
                    time.sleep(30)
                    if not server_health():
                        print("[评估] 服务器仍不可用，终止评估。", flush=True)
                        break

            # 执行单个任务的闭环评估
            result = evaluate_task(
                model, fpath, i, len(eval_files),
                action_dim=action_dim, action_horizon=action_horizon,
            )
            if result:
                results.append(result)
                completed[fname] = result

        except Exception as e:
            print(f"  [错误] {fname}: {e}", flush=True)
            traceback.print_exc()
            failed.append({'file': fname, 'error': str(e)})
            time.sleep(2)  # 出错后短暂等待，避免连续错误

        # 每 10 个任务保存一次进度（支持断点续评）
        if len(results) % 10 == 0 and results:
            _save_progress(progress_file, results, failed, start_time)

    # 保存最终进度
    elapsed = time.time() - start_time
    _save_progress(progress_file, results, failed, start_time)

    # 计算汇总统计
    if results:
        ates = [r['ate'] for r in results]
        fdes = [r['fde'] for r in results]
        ndtws = [r['ndtw'] for r in results]
        target_results = [r for r in results if r.get('has_target', False)]
        success_count = sum(1 for r in target_results if r.get('is_success', False))
        target_tasks = len(target_results)
        success_rate = round((success_count / target_tasks) * 100.0, 2) if target_tasks else None
        summary = {
            'total_tasks': len(eval_files),           # 总任务数
            'completed': len(results),                 # 已完成数
            'failed': len(failed),                     # 失败数
            'target_tasks': target_tasks,              # 含目标任务数
            'success_count': success_count,            # 成功数
            'success_rate_percent': success_rate,      # 成功率
            'success_threshold_m': ARGS.success_threshold,
            'delta_frame': DELTA_FRAME,
            'body_local_position_reference': BODY_LOCAL_POSITION_REFERENCE,
            'motion_reference': MOTION_REFERENCE,
            'elapsed_seconds': round(elapsed, 1),      # 总耗时（秒）
            'avg_ate': round(np.mean(ates), 4),        # 平均 ATE
            'avg_fde': round(np.mean(fdes), 4),        # 平均 FDE
            'avg_ndtw': round(np.mean(ndtws), 4),      # 平均 NDTW
            'median_ate': round(np.median(ates), 4),   # 中位数 ATE
            'median_fde': round(np.median(fdes), 4),   # 中位数 FDE
            'median_ndtw': round(np.median(ndtws), 4), # 中位数 NDTW
        }
    else:
        summary = {
            'total_tasks': len(eval_files),
            'completed': 0,
            'failed': len(failed),
            'target_tasks': 0,
            'success_count': 0,
            'success_rate_percent': None,
            'success_threshold_m': ARGS.success_threshold,
            'delta_frame': DELTA_FRAME,
            'body_local_position_reference': BODY_LOCAL_POSITION_REFERENCE,
            'motion_reference': MOTION_REFERENCE,
        }

    # 组装最终结果 JSON
    final = {
        'summary': summary,
        'results': results,
        'failed': failed,
        'config': {
            'checkpoint': CKPT_DIR,
            'eval_data': EVAL_DATA_DIR,
            'framework': framework_name,
            'action_dim': action_dim,
            'action_horizon': action_horizon,
            'delta_frame': DELTA_FRAME,
            'body_local_position_reference': BODY_LOCAL_POSITION_REFERENCE,
            'motion_reference': MOTION_REFERENCE,
            'action_format': (
                "PW: [delta_pos(3), delta_att(roll,yaw,pitch)(3)]"
                if action_dim == 6 else
                "PWVA: [delta_pos(3), delta_att(roll,yaw,pitch)(3), vel(3), acc(3)]"
            ),
        }
    }

    # 保存到带时间戳的结果文件
    with open(results_file, 'w') as f:
        json.dump(final, f, indent=2)

    # 打印汇总报告
    print(f"\n{'='*60}", flush=True)
    print(f"评估完成", flush=True)
    print(f"{'='*60}", flush=True)
    for k, v in summary.items():
        print(f"  {k}: {v}", flush=True)
    print(f"结果已保存至: {results_file}", flush=True)


def _save_progress(path, results, failed, start_time):
    """
    保存评估进度到文件（用于断点续评）。

    Args:
        path: 进度文件路径
        results: 当前已完成的结果列表
        failed: 失败记录列表
        start_time: 评估开始时间戳
    """
    with open(path, 'w') as f:
        json.dump({
            'results': results,
            'failed': failed,
            'elapsed': round(time.time() - start_time, 1),
            'last_update': datetime.now().isoformat()
        }, f)


if __name__ == '__main__':
    main()

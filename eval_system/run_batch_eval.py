#!/usr/bin/env python3
"""
通用批次闭环评估脚本
====================
支持 exp007-016 全部实验的闭环评估。

与 run_full_eval.py 的区别：
  - 通过 --checkpoint / --config 指定任意实验
  - 自动识别框架（QwenGR00T / QwenOFT）和动作模式（PW / PWVA）
  - 支持 starVLA-4B 框架代码（4B 模型）
  - 支持 depth 模式（如果 Isaac Sim 服务器提供深度图）

用法：
    python run_batch_eval.py \
        --checkpoint ~/best_checkpoints/exp013_step_62556 \
        --framework-code ~/vla/starVLA-4B \
        --exp-name exp013
"""

import os, sys, json, time, glob, traceback, base64, argparse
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
# 命令行参数
# =====================================================================
def parse_args():
    parser = argparse.ArgumentParser(description='通用闭环评估脚本')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Checkpoint 目录路径（包含 config.yaml, lora_adapter/, trainable_weights.pt）')
    parser.add_argument('--config', type=str, default=None,
                        help='Config YAML 路径（默认从 checkpoint 目录读取）')
    parser.add_argument('--framework-code', type=str, default='/home/user/vla/starVLA-4B',
                        help='框架代码目录（默认 starVLA-4B）')
    parser.add_argument('--eval-data', type=str,
                        default='/home/user/vla/starVLA/eval_system/eval_json_data',
                        help='评估数据目录')
    parser.add_argument('--results-dir', type=str,
                        default='/home/user/vla/starVLA/eval_system/results',
                        help='结果保存目录')
    parser.add_argument('--server-url', type=str, default='http://127.0.0.1:8082',
                        help='Isaac Sim 服务器地址')
    parser.add_argument('--exp-name', type=str, default=None,
                        help='实验名称（用于结果文件名，默认从 config 推断）')
    parser.add_argument('--max-tasks', type=int, default=0,
                        help='最大评估任务数（0=全部，用于快速测试）')
    parser.add_argument('--device', type=str, default='cuda:0', help='GPU 设备')
    parser.add_argument('--stats-path', type=str,
                        default=None,
                        help='反归一化统计量文件；不填则自动使用训练数据目录下的 stats_{hz}hz.json')
    parser.add_argument('--history-window', type=int, default=4,
                        help='History actions window size (default: 4)')
    parser.add_argument('--ensemble-mode', type=str, default='linear_decay',
                        choices=['first', 'uniform', 'linear_decay', 'exponential_decay'],
                        help='动作块集成模式')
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
# 全局变量（由 main() 设置）
# =====================================================================
SERVER_URL = None
ARGS = None

# =====================================================================
# 模型加载（通用版）
# =====================================================================
def load_model(ckpt_dir, config_path, framework_code_dir, device):
    """
    通用模型加载。

    支持 QwenGR00T（FlowMatching）和 QwenOFT（MLP），
    以及 PW（6D）和 PWVA（12D）两种动作模式。

    返回:
        model: 加载完毕的模型
        cfg: 配置对象
        action_dim: 动作维度（6 或 12）
        framework_name: 框架名称
    """
    # 将框架代码加入路径
    sys.path.insert(0, framework_code_dir)
    os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

    import torch
    from omegaconf import OmegaConf
    from peft import PeftModel

    # 加载配置（支持统一配置和已解析的 checkpoint config）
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

    # 构建模型
    from starVLA.model.framework import build_framework
    model = build_framework(cfg)

    # 加载 LoRA 适配器
    lora_path = os.path.join(ckpt_dir, 'lora_adapter')
    if os.path.exists(lora_path):
        print(f"[模型] 加载 LoRA: {lora_path}", flush=True)
        sanitize_lora_adapter_config(lora_path)
        model.qwen_vl_interface.model = PeftModel.from_pretrained(
            model.qwen_vl_interface.model, lora_path
        )
        model.qwen_vl_interface.model = model.qwen_vl_interface.model.merge_and_unload()

    # 加载 action_model 权重
    weights_path = os.path.join(ckpt_dir, 'trainable_weights.pt')
    if os.path.exists(weights_path):
        print(f"[模型] 加载权重: {weights_path}", flush=True)
        weights = torch.load(weights_path, map_location='cpu', weights_only=False)
        if 'action_model' in weights:
            model.action_model.load_state_dict(weights['action_model'])
            print(f"[模型] action_model 权重已加载（{len(weights['action_model'])} 个参数）", flush=True)
        else:
            model.load_state_dict(weights, strict=False)

    model.eval()
    model.to(device)
    print(f"[模型] 加载完成，已移至 {device}", flush=True)

    return model, cfg, action_dim, framework_name

# =====================================================================
# 服务器通信
# =====================================================================
def server_health(retries=3):
    import requests
    for _ in range(retries):
        try:
            r = requests.get(f"{SERVER_URL}/health", timeout=10)
            return r.json().get('status') == 'ok'
        except:
            time.sleep(2)
    return False

NORMALIZER = None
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


def resolve_stats_path(args, cfg) -> str:
    """Resolve a single shared stats file used by both train normalization and eval denormalization."""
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

def server_reset(pos, euler_model, instruction=None, target_pos=None):
    """pos, euler_model: model euler 顺序 [roll, yaw, pitch]"""
    import requests
    payload = make_server_pose(pos, euler_model)
    if instruction:
        payload['instruction'] = instruction
    if target_pos is not None:
        payload['target_position'] = target_pos.tolist() if hasattr(target_pos, 'tolist') else target_pos
    r = requests.post(f"{SERVER_URL}/reset", json=payload, timeout=60)
    return r.json()

def server_render(pos, euler_model):
    """pos, euler_model: model euler 顺序 [roll, yaw, pitch]"""
    import requests
    from PIL import Image
    payload = make_server_pose(pos, euler_model)
    r = requests.post(f"{SERVER_URL}/render", json=payload, timeout=60)
    data = r.json()
    if 'error' in data:
        raise RuntimeError(f"渲染错误: {data['error']}")
    raw = base64.b64decode(data['rgb'])
    img = Image.open(BytesIO(raw)).convert('RGB')
    return img, data.get('stats', {})

# =====================================================================
# 评估指标
# =====================================================================
def compute_ate(pred_traj, ref_traj):
    n = min(len(pred_traj), len(ref_traj))
    errors = np.linalg.norm(pred_traj[:n, :3] - ref_traj[:n, :3], axis=1)
    return float(np.mean(errors))

def compute_fde(pred_traj, ref_traj):
    n = min(len(pred_traj), len(ref_traj))
    return float(np.linalg.norm(pred_traj[n-1, :3] - ref_traj[n-1, :3]))

def compute_ndtw(pred_traj, ref_traj):
    pred_pos = pred_traj[:, :3]
    ref_pos = ref_traj[:, :3]
    n, m = len(pred_pos), len(ref_pos)
    cost = np.full((n + 1, m + 1), np.inf)
    cost[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d = np.linalg.norm(pred_pos[i-1] - ref_pos[j-1])
            cost[i, j] = d + min(cost[i-1, j], cost[i, j-1], cost[i-1, j-1])
    dtw_dist = cost[n, m]
    ref_lengths = np.sum(np.linalg.norm(np.diff(ref_pos, axis=0), axis=1))
    if ref_lengths < 1e-6:
        ref_lengths = 1.0
    ndtw = np.exp(-dtw_dist / (ref_lengths * max(n, m)))
    return float(ndtw)

# =====================================================================
# 单任务闭环评估
# =====================================================================
def evaluate_task(model, task_file, task_idx, total, action_dim, action_horizon):
    """对单个任务执行闭环评估。

    内部 euler 全部使用 model 顺序 [roll, yaw, pitch]。
    """
    import torch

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
# 主函数
# =====================================================================
def main():
    global SERVER_URL, ARGS, NORMALIZER, DELTA_FRAME, BODY_LOCAL_POSITION_REFERENCE, MOTION_REFERENCE
    ARGS = parse_args()
    SERVER_URL = ARGS.server_url

    os.makedirs(ARGS.results_dir, exist_ok=True)

    # 推断实验名称
    exp_name = ARGS.exp_name
    if not exp_name:
        ckpt_basename = os.path.basename(ARGS.checkpoint.rstrip('/'))
        exp_name = ckpt_basename.split('_step_')[0] if '_step_' in ckpt_basename else ckpt_basename

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_file = os.path.join(ARGS.results_dir, f'eval_results_{exp_name}_{timestamp}.json')
    progress_file = os.path.join(ARGS.results_dir, f'eval_progress_{exp_name}.json')

    # 检查服务器
    print("[评估] 检查 Isaac Sim 服务器...", flush=True)
    if not server_health():
        print("[评估] 错误：服务器不可用！", flush=True)
        sys.exit(1)
    print("[评估] 服务器就绪。", flush=True)

    # 加载模型
    model, cfg, action_dim, framework_name = load_model(
        ARGS.checkpoint, ARGS.config, ARGS.framework_code, ARGS.device
    )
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

    # 收集评估文件
    all_files = sorted(glob.glob(os.path.join(ARGS.eval_data, '*.json')))
    eval_files = [f for f in all_files if not f.endswith('_local.json')]
    if ARGS.max_tasks > 0:
        eval_files = eval_files[:ARGS.max_tasks]
    print(f"[评估] {exp_name}: {len(eval_files)} 个任务, {framework_name}, action_dim={action_dim}", flush=True)

    # 断点续评
    completed = {}
    if os.path.exists(progress_file):
        with open(progress_file) as f:
            saved = json.load(f)
        completed = {r['file']: r for r in saved.get('results', [])}
        print(f"[评估] 从断点恢复：{len(completed)} 个任务已完成。", flush=True)

    results = list(completed.values())
    failed = []
    start_time = time.time()

    for i, fpath in enumerate(eval_files):
        fname = os.path.basename(fpath)
        if fname in completed:
            continue

        try:
            if i > 0 and i % 20 == 0:
                if not server_health():
                    print("[评估] 服务器连接丢失，等待 30 秒...", flush=True)
                    time.sleep(30)
                    if not server_health():
                        print("[评估] 服务器仍不可用，终止评估。", flush=True)
                        break

            action_horizon = cfg.framework.action_model.get('action_horizon',
                             cfg.framework.action_model.get('chunk_len', 16))
            result = evaluate_task(model, fpath, i, len(eval_files), action_dim, action_horizon)
            if result:
                results.append(result)
                completed[fname] = result

        except Exception as e:
            print(f"  [错误] {fname}: {e}", flush=True)
            traceback.print_exc()
            failed.append({'file': fname, 'error': str(e)})
            time.sleep(2)

        if len(results) % 10 == 0 and results:
            _save_progress(progress_file, results, failed, start_time)

    elapsed = time.time() - start_time
    _save_progress(progress_file, results, failed, start_time)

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
            'experiment': exp_name,
            'framework': framework_name,
            'action_dim': action_dim,
            'total_tasks': len(eval_files),
            'completed': len(results),
            'failed': len(failed),
            'target_tasks': target_tasks,
            'success_count': success_count,
            'success_rate_percent': success_rate,
            'success_threshold_m': ARGS.success_threshold,
            'delta_frame': DELTA_FRAME,
            'body_local_position_reference': BODY_LOCAL_POSITION_REFERENCE,
            'motion_reference': MOTION_REFERENCE,
            'elapsed_seconds': round(elapsed, 1),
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
            'delta_frame': DELTA_FRAME,
            'body_local_position_reference': BODY_LOCAL_POSITION_REFERENCE,
            'motion_reference': MOTION_REFERENCE,
        }

    final = {
        'summary': summary,
        'results': results,
        'failed': failed,
        'config': {
            'checkpoint': ARGS.checkpoint,
            'stats_path': stats_path,
            'delta_frame': DELTA_FRAME,
            'body_local_position_reference': BODY_LOCAL_POSITION_REFERENCE,
            'motion_reference': MOTION_REFERENCE,
            'framework': framework_name,
            'action_dim': action_dim,
            'action_format': f"{'PWVA' if action_dim == 12 else 'PW'}: [delta_pos(3), delta_att(3){', vel(3), acc(3)' if action_dim == 12 else ''}]",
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

def _save_progress(path, results, failed, start_time):
    with open(path, 'w') as f:
        json.dump({
            'results': results,
            'failed': failed,
            'elapsed': round(time.time() - start_time, 1),
            'last_update': datetime.now().isoformat()
        }, f)

if __name__ == '__main__':
    main()

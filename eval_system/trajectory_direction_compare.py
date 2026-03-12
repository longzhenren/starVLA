#!/usr/bin/env python3
"""
Offline trajectory direction comparison on training trajectories.

Given a trained checkpoint and one trajectory id from meta_10hz,
this script runs per-frame inference (teacher-forced state/history from GT),
compares predicted first-step delta against GT next-step delta, and exports:
  - xy_path_compare.png
  - direction_yaw_compare.png
  - direction_cosine.png
  - trajectory_direction_overlay_grid.png
  - summary.json
"""

import argparse
import json
import importlib.util
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from coord_utils import PercentileNormalizer, sanitize_lora_adapter_config  # noqa: E402
from starVLA.model.framework import build_framework  # noqa: E402


def wrap_angle(x: np.ndarray) -> np.ndarray:
    return (x + np.pi) % (2 * np.pi) - np.pi


def _to_np(x):
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def load_cfg(config_path: str):
    try:
        from starVLA.config.config_loader import load_config
        return load_config(config_path)
    except Exception:
        from omegaconf import OmegaConf
        return OmegaConf.load(config_path)


def load_model(checkpoint_dir: str, config_path: str, device: str):
    from peft import PeftModel

    cfg = load_cfg(config_path)
    # In some environments flash-attn is unavailable; fall back to SDPA for inference.
    try:
        attn_impl = str(cfg.framework.qwenvl.get("attn_implementation", ""))
    except Exception:
        attn_impl = ""
    if attn_impl == "flash_attention_2" and importlib.util.find_spec("flash_attn") is None:
        cfg.framework.qwenvl.attn_implementation = "sdpa"
        print("[warn] flash_attn not installed, override attn_implementation: flash_attention_2 -> sdpa", flush=True)

    model = build_framework(cfg)

    lora_path = os.path.join(checkpoint_dir, "lora_adapter")
    if os.path.exists(lora_path):
        sanitize_lora_adapter_config(lora_path)
        model.qwen_vl_interface.model = PeftModel.from_pretrained(
            model.qwen_vl_interface.model,
            lora_path,
        )
        model.qwen_vl_interface.model = model.qwen_vl_interface.model.merge_and_unload()

    weights_path = os.path.join(checkpoint_dir, "trainable_weights.pt")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Missing trainable weights: {weights_path}")

    weights = torch.load(weights_path, map_location="cpu", weights_only=False)
    if "action_model" in weights:
        model.action_model.load_state_dict(weights["action_model"])
    else:
        model.load_state_dict(weights, strict=False)

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    model.to(dev)
    model.eval()
    return model, cfg, dev


def frame_to_phys_12d(frame: Dict) -> np.ndarray:
    d = frame["delta"]
    t = frame["trajectory"]
    return np.concatenate(
        [
            np.array(d["pos"][:3], dtype=np.float32),
            np.array(d["euler"][:3], dtype=np.float32),  # [d_roll, d_yaw, d_pitch]
            np.array(t["linvel"][:3], dtype=np.float32),
            np.array(t["linacc"][:3], dtype=np.float32),
        ],
        axis=0,
    )


def infer_first_action(
    model,
    device: torch.device,
    image: Image.Image,
    instruction: str,
    state: np.ndarray,
    history_actions: np.ndarray,
) -> np.ndarray:
    sample = {
        "image": [image],
        "lang": instruction,
        "state": torch.from_numpy(state).float().to(device),
        "history_actions": history_actions.astype(np.float32),
    }
    with torch.no_grad():
        if hasattr(model, "predict_action"):
            out = model.predict_action([sample])
            actions = out.get("normalized_actions", out.get("pred_actions", out)) if isinstance(out, dict) else out
        else:
            out = model([sample])
            actions = out.get("normalized_actions", out.get("pred_actions", out)) if isinstance(out, dict) else out
    actions = _to_np(actions).astype(np.float32)
    if actions.ndim == 3:
        actions = actions[0]
    if actions.ndim != 2:
        raise RuntimeError(f"Unexpected action shape: {actions.shape}")
    return actions[0]  # first step in chunk


def heading_deg(v_xy: np.ndarray) -> float:
    return float(np.degrees(np.arctan2(v_xy[1], v_xy[0])))


def cosine_xy(a_xy: np.ndarray, b_xy: np.ndarray, eps: float = 1e-8) -> float:
    na = float(np.linalg.norm(a_xy))
    nb = float(np.linalg.norm(b_xy))
    if na < eps or nb < eps:
        return 0.0
    return float(np.clip(np.dot(a_xy, b_xy) / (na * nb), -1.0, 1.0))


def plot_xy_path(gt_xy: np.ndarray, pred_xy: np.ndarray, out_path: Path):
    plt.figure(figsize=(8, 8), dpi=180)
    plt.plot(gt_xy[:, 0], gt_xy[:, 1], "-o", markersize=1.5, linewidth=1.0, label="GT path")
    plt.plot(pred_xy[:, 0], pred_xy[:, 1], "-o", markersize=1.5, linewidth=1.0, label="Pred path")
    plt.title("XY Path: GT vs Pred")
    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")
    plt.grid(True, alpha=0.35)
    plt.axis("equal")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_heading(
    gt_head_deg: np.ndarray,
    pred_head_deg: np.ndarray,
    gt_dyaw_deg: np.ndarray,
    pred_dyaw_deg: np.ndarray,
    out_path: Path,
):
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), dpi=160, sharex=True)
    x = np.arange(len(gt_head_deg))

    axes[0].plot(x, gt_head_deg, label="GT heading")
    axes[0].plot(x, pred_head_deg, label="Pred heading")
    axes[0].set_title("Heading Comparison")
    axes[0].set_ylabel("deg")
    axes[0].grid(True, alpha=0.35)
    axes[0].legend()

    axes[1].plot(x, gt_dyaw_deg, label="GT delta yaw")
    axes[1].plot(x, pred_dyaw_deg, label="Pred delta yaw")
    axes[1].set_title("Delta Yaw Comparison")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("deg")
    axes[1].grid(True, alpha=0.35)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)


def plot_cosine(cos_vals: np.ndarray, out_path: Path):
    x = np.arange(len(cos_vals))
    plt.figure(figsize=(12, 4), dpi=170)
    plt.plot(x, cos_vals, linewidth=1.4, label="cosine similarity")
    plt.axhline(1.0, linestyle="--", color="green", alpha=0.8)
    plt.axhline(0.0, linestyle="--", color="black", alpha=0.8)
    plt.ylim(-1.05, 1.05)
    plt.title("Direction Cosine per Step")
    plt.xlabel("Step")
    plt.ylabel("Cosine")
    plt.grid(True, alpha=0.35)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def draw_overlay_grid(
    frames: List[Dict],
    image_dir: Path,
    gt_vec_xy: np.ndarray,
    pred_vec_xy: np.ndarray,
    out_path: Path,
    n_panels: int = 36,
):
    n_steps = len(gt_vec_xy)
    n_panels = min(n_panels, n_steps)
    idx = np.linspace(0, n_steps - 1, n_panels, dtype=int)
    grid = int(math.ceil(math.sqrt(n_panels)))

    fig, axes = plt.subplots(grid, grid, figsize=(grid * 2.1, grid * 2.1), dpi=160)
    axes = np.array(axes).reshape(-1)

    def unit(v):
        n = np.linalg.norm(v)
        if n < 1e-8:
            return np.zeros(2, dtype=np.float32)
        return (v / n).astype(np.float32)

    for panel_i, ax in enumerate(axes):
        if panel_i >= n_panels:
            ax.axis("off")
            continue
        s = int(idx[panel_i])
        frame_idx = int(frames[s]["frame_idx"])
        img_path = image_dir / f"{frame_idx:06d}.jpg"
        if not img_path.exists():
            ax.axis("off")
            continue

        img = Image.open(img_path).convert("RGB")
        ax.imshow(img)
        ax.set_axis_off()

        w, h = img.size
        cx, cy = 0.5 * w, 0.62 * h
        scale = 0.22 * min(w, h)

        ug = unit(gt_vec_xy[s])
        up = unit(pred_vec_xy[s])
        gdx, gdy = float(ug[0] * scale), float(-ug[1] * scale)
        pdx, pdy = float(up[0] * scale), float(-up[1] * scale)

        ax.arrow(cx, cy, gdx, gdy, width=1.2, head_width=8, head_length=9, color="lime", length_includes_head=True)
        ax.arrow(cx, cy, pdx, pdy, width=1.2, head_width=8, head_length=9, color="red", length_includes_head=True)

        c = cosine_xy(gt_vec_xy[s], pred_vec_xy[s])
        ang = math.degrees(math.acos(np.clip(c, -1.0, 1.0)))
        ax.text(4, 12, f"i={s} a={ang:.1f}", color="white", fontsize=6)

    plt.subplots_adjust(wspace=0.01, hspace=0.01)
    plt.savefig(out_path, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--data-root", type=str, default="/media/user/APP/uav-flow3-3/uav-flow3-3")
    ap.add_argument("--traj-id", type=str, required=True)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--history-window", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=0, help="0 means full trajectory")
    ap.add_argument("--overlay-panels", type=int, default=36)
    ap.add_argument("--out-dir", type=str, default="")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    meta_path = data_root / "meta_10hz" / f"{args.traj_id}.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing meta: {meta_path}")
    image_dir = data_root / "images" / args.traj_id
    if not image_dir.exists():
        raise FileNotFoundError(f"Missing image dir: {image_dir}")

    stats_path = data_root / "stats_10hz.json"
    if not stats_path.exists():
        raise FileNotFoundError(f"Missing stats: {stats_path}")
    normalizer = PercentileNormalizer(str(stats_path))

    model, cfg, device = load_model(args.checkpoint, args.config, args.device)
    action_h = int(cfg.framework.action_model.get("action_horizon", 16))
    action_d = int(cfg.framework.action_model.get("action_dim", 12))
    if action_d != 12:
        raise ValueError(f"Expected action_dim=12, got {action_d}")

    with open(meta_path, "r") as f:
        frames = json.load(f)
    if len(frames) < 2:
        raise ValueError("Trajectory too short")

    full_steps = len(frames) - 1
    steps = full_steps if args.max_steps <= 0 else min(full_steps, args.max_steps)

    gt_phys_12d = [frame_to_phys_12d(fr) for fr in frames]
    gt_norm_12d = [normalizer.normalize_12d(x[0:3], x[3:6], x[6:9], x[9:12]) for x in gt_phys_12d]

    gt_vec_xy = []
    pred_vec_xy = []
    gt_dyaw = []
    pred_dyaw = []
    gt_heading = []
    pred_heading = []
    cos_list = []

    init_xy = np.array(frames[0]["trajectory"]["pos"][:2], dtype=np.float32)
    gt_path_xy = [init_xy.copy()]
    pred_path_xy = [init_xy.copy()]

    for t in range(steps):
        curr = frames[t]
        frame_idx = int(curr["frame_idx"])
        img_path = image_dir / f"{frame_idx:06d}.jpg"
        if not img_path.exists():
            raise FileNotFoundError(f"Missing frame image: {img_path}")
        image = Image.open(img_path).convert("RGB")

        state = gt_norm_12d[t].astype(np.float32).reshape(1, -1)
        hist = np.zeros((args.history_window, action_d), dtype=np.float32)
        for k in range(args.history_window):
            src = t - args.history_window + k
            if src >= 0:
                hist[k] = gt_norm_12d[src]

        pred_norm = infer_first_action(
            model=model,
            device=device,
            image=image,
            instruction=str(curr.get("instruction", "")),
            state=state,
            history_actions=hist,
        )
        pred_phys = normalizer.denormalize_12d(pred_norm)
        gt_phys = gt_phys_12d[t + 1]

        gv = gt_phys[0:2].astype(np.float64)
        pv = pred_phys[0:2].astype(np.float64)
        gt_vec_xy.append(gv)
        pred_vec_xy.append(pv)

        gt_dyaw.append(float(gt_phys[4]))   # [d_roll, d_yaw, d_pitch]
        pred_dyaw.append(float(pred_phys[4]))
        gt_heading.append(heading_deg(gv))
        pred_heading.append(heading_deg(pv))
        cos_list.append(cosine_xy(gv, pv))

        gt_path_xy.append(gt_path_xy[-1] + gt_phys[0:2])
        pred_path_xy.append(pred_path_xy[-1] + pred_phys[0:2])

        if (t + 1) % 50 == 0 or (t + 1) == steps:
            print(f"[progress] {t + 1}/{steps}", flush=True)

    gt_vec_xy = np.asarray(gt_vec_xy, dtype=np.float64)
    pred_vec_xy = np.asarray(pred_vec_xy, dtype=np.float64)
    gt_dyaw = np.asarray(gt_dyaw, dtype=np.float64)
    pred_dyaw = np.asarray(pred_dyaw, dtype=np.float64)
    gt_heading = np.asarray(gt_heading, dtype=np.float64)
    pred_heading = np.asarray(pred_heading, dtype=np.float64)
    cos_arr = np.asarray(cos_list, dtype=np.float64)
    gt_path_xy = np.asarray(gt_path_xy, dtype=np.float64)
    pred_path_xy = np.asarray(pred_path_xy, dtype=np.float64)

    angle_err_deg = np.degrees(np.arccos(np.clip(cos_arr, -1.0, 1.0)))
    dyaw_err_deg = np.degrees(np.abs(wrap_angle(pred_dyaw - gt_dyaw)))
    dyaw_deg = np.degrees(gt_dyaw)
    pred_dyaw_deg = np.degrees(pred_dyaw)

    out_dir = Path(args.out_dir) if args.out_dir else Path(__file__).resolve().parent / "results" / f"trajectory_compare_{args.traj_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    xy_path = out_dir / "xy_path_compare.png"
    yaw_path = out_dir / "direction_yaw_compare.png"
    cos_path = out_dir / "direction_cosine.png"
    grid_path = out_dir / "trajectory_direction_overlay_grid.png"

    plot_xy_path(gt_path_xy, pred_path_xy, xy_path)
    plot_heading(gt_heading, pred_heading, dyaw_deg, pred_dyaw_deg, yaw_path)
    plot_cosine(cos_arr, cos_path)
    draw_overlay_grid(frames, image_dir, gt_vec_xy, pred_vec_xy, grid_path, n_panels=args.overlay_panels)

    summary = {
        "trajectory": args.traj_id,
        "T": len(frames),
        "steps_compared": int(steps),
        "action_horizon": action_h,
        "history_window": int(args.history_window),
        "stats_path": str(stats_path.resolve()),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "config": str(Path(args.config).resolve()),
        "mean_cosine_xy": float(np.mean(cos_arr)),
        "median_cosine_xy": float(np.median(cos_arr)),
        "mean_angle_error_deg_xy": float(np.mean(angle_err_deg)),
        "median_angle_error_deg_xy": float(np.median(angle_err_deg)),
        "mean_abs_delta_yaw_error_deg": float(np.mean(dyaw_err_deg)),
        "median_abs_delta_yaw_error_deg": float(np.median(dyaw_err_deg)),
        "mean_gt_step_xy_norm_m": float(np.mean(np.linalg.norm(gt_vec_xy, axis=1))),
        "mean_pred_step_xy_norm_m": float(np.mean(np.linalg.norm(pred_vec_xy, axis=1))),
        "outputs": {
            "xy_path_compare": str(xy_path.resolve()),
            "direction_yaw_compare": str(yaw_path.resolve()),
            "direction_cosine": str(cos_path.resolve()),
            "trajectory_direction_overlay_grid": str(grid_path.resolve()),
        },
    }

    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

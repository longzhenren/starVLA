"""
统一配置加载器
==============

将 24 个实验的 4 个维度压缩到单一配置文件:
  experiment:
    vlm:         qwen3-2b | qwen3-4b | qwen25-3b
    action_head: groot | oft
    use_depth:   true | false
    action_mode: pw | pwva

用法:
    from starVLA.config.config_loader import load_config
    cfg = load_config("path/to/unified.yaml", overrides=["experiment.vlm=qwen3-4b"])
"""

import os
import copy
from typing import List, Optional
from omegaconf import OmegaConf, DictConfig

# ─── 实验维度 → 配置映射 ──────────────────────────────────────

VLM_PRESETS = {
    "qwen3-2b": {
        "framework.qwenvl.base_vlm": "Qwen/Qwen3-VL-2B-Instruct",
        "framework.qwenvl.vl_hidden_dim": 1536,
        "datasets.vla_data.per_device_batch_size": 28,
    },
    "qwen3-4b": {
        "framework.qwenvl.base_vlm": "Qwen/Qwen3-VL-4B-Instruct",
        "framework.qwenvl.vl_hidden_dim": 2048,
        "datasets.vla_data.per_device_batch_size": 24,
    },
    "qwen25-3b": {
        "framework.qwenvl.base_vlm": "Qwen/Qwen2.5-VL-3B-Instruct",
        "framework.qwenvl.vl_hidden_dim": 2048,
        "datasets.vla_data.per_device_batch_size": 24,
    },
}

GROOT_ACTION_MODEL = {
    "framework.name": "QwenGR00T",
    "framework.action_model.action_model_type": "FlowMatching",
    "framework.action_model.hidden_dim": 1024,
    "framework.action_model.add_pos_embed": True,
    "framework.action_model.max_seq_len": 512,
    "framework.action_model.action_query_num": 32,
    "framework.action_model.use_pro_version": True,
    "framework.action_model.use_proprio": True,
    "framework.action_model.phase": "Training",
    "framework.action_model.num_actions_chunk": 16,
    "framework.action_model.action_horizon": 16,
    "framework.action_model.future_action_window_size": 16,
    "framework.action_model.past_action_window_size": 0,
    "framework.action_model.repeated_diffusion_steps": 8,
    "framework.action_model.noise_beta_alpha": 1.5,
    "framework.action_model.noise_beta_beta": 1.0,
    "framework.action_model.noise_s": 0.999,
    "framework.action_model.num_timestep_buckets": 1000,
    "framework.action_model.num_inference_timesteps": 8,
    "framework.action_model.num_target_vision_tokens": 16,
    "framework.action_model.diffusion_model_cfg.input_embedding_dim": 768,
    "framework.action_model.diffusion_model_cfg.attention_head_dim": 64,
    "framework.action_model.diffusion_model_cfg.num_attention_heads": 12,
}

OFT_ACTION_MODEL = {
    "framework.name": "QwenOFT",
    "framework.action_model.action_model_type": "MLP",
    "framework.action_model.hidden_dim": 512,
    "framework.action_model.use_proprio": True,
    "framework.action_model.num_actions_chunk": 16,
    "framework.action_model.action_horizon": 16,
    "framework.action_model.past_action_window_size": 0,
    "framework.action_model.future_action_window_size": 15,
    "framework.action_model.action_hidden_dim": 2048,
}

ACTION_HEAD_PRESETS = {
    "groot": GROOT_ACTION_MODEL,
    "oft": OFT_ACTION_MODEL,
}

ACTION_MODE_PRESETS = {
    "pw": {
        "framework.action_model.action_dim": 6,
        "framework.action_model.state_dim": 6,
        "loss.output_mode": "PW",
        "datasets.vla_data.output_mode": "PW",
        "datasets.vla_data.input_mode": "PW",
        "state_manager.input_mode": "PW",
    },
    "pwva": {
        "framework.action_model.action_dim": 12,
        "framework.action_model.state_dim": 12,
        "loss.output_mode": "PWVA",
        "datasets.vla_data.output_mode": "PWVA",
        "datasets.vla_data.input_mode": "PWVA",
        "state_manager.input_mode": "PWVA",
    },
}


def _apply_flat_overrides(cfg: DictConfig, overrides: dict):
    """将 {'a.b.c': val} 风格的扁平字典设置到 OmegaConf 对象上。"""
    for dotkey, value in overrides.items():
        OmegaConf.update(cfg, dotkey, value, merge=True)


def _auto_run_id(cfg: DictConfig) -> str:
    """根据 experiment 维度自动生成 run_id。"""
    exp = cfg.experiment
    vlm_tag = exp.vlm.replace("-", "").replace(".", "")
    depth_tag = "depth" if exp.use_depth else "nodepth"
    return f"{vlm_tag}_{depth_tag}_{exp.action_head}_{exp.action_mode}"


def _set_cross_attention_dim(cfg: DictConfig):
    """为 GR00T 的 DiT 设置 cross_attention_dim = vl_hidden_dim。"""
    if cfg.framework.name == "QwenGR00T":
        vl_dim = cfg.framework.qwenvl.vl_hidden_dim
        OmegaConf.update(
            cfg, "framework.action_model.diffusion_model_cfg.cross_attention_dim",
            vl_dim, merge=True)


def resolve_experiment(cfg: DictConfig) -> DictConfig:
    """根据 experiment 字段解析维度，将具体参数填入配置。

    experiment:
      vlm:         qwen3-2b | qwen3-4b | qwen25-3b
      action_head: groot | oft
      use_depth:   true | false
      action_mode: pw | pwva

    解析后 experiment 字段保留（用于记录），具体参数写入对应 section。
    """
    exp = cfg.get("experiment", None)
    if exp is None:
        return cfg

    vlm = exp.get("vlm", None)
    action_head = exp.get("action_head", None)
    action_mode = exp.get("action_mode", None)
    use_depth = exp.get("use_depth", False)

    if vlm and vlm in VLM_PRESETS:
        _apply_flat_overrides(cfg, VLM_PRESETS[vlm])

    if action_head and action_head in ACTION_HEAD_PRESETS:
        _apply_flat_overrides(cfg, ACTION_HEAD_PRESETS[action_head])

    if action_mode and action_mode in ACTION_MODE_PRESETS:
        _apply_flat_overrides(cfg, ACTION_MODE_PRESETS[action_mode])

    # Depth
    OmegaConf.update(cfg, "framework.qwenvl.use_depth", use_depth, merge=True)
    OmegaConf.update(cfg, "datasets.vla_data.use_depth", use_depth, merge=True)
    OmegaConf.update(cfg, "depth_expert.enabled", use_depth, merge=True)

    _set_cross_attention_dim(cfg)

    # Auto run_id
    if cfg.get("run_id", None) is None or cfg.run_id == "auto":
        cfg.run_id = _auto_run_id(cfg)

    return cfg


def load_config(
    config_path: str,
    overrides: Optional[List[str]] = None,
) -> DictConfig:
    """加载统一配置文件并解析实验维度。

    Args:
        config_path: YAML 文件路径
        overrides: CLI 覆盖列表，如 ["experiment.vlm=qwen3-4b", "trainer.max_train_steps=5000"]

    Returns:
        解析完毕的 OmegaConf DictConfig
    """
    cfg = OmegaConf.load(config_path)

    if overrides:
        cli_conf = OmegaConf.from_dotlist(overrides)
        cfg = OmegaConf.merge(cfg, cli_conf)

    cfg = resolve_experiment(cfg)

    # 同步冗余字段: data ← datasets.vla_data (V2 dataloader 读 cfg.data)
    vla = cfg.get("datasets", {}).get("vla_data", {})
    if vla:
        data_sync = {
            "data.horizon": vla.get("horizon", 16),
            "data.history_window": vla.get("history_window", 4),
            "data.stride": vla.get("stride", 1),
            "data.use_delta_pos": vla.get("use_delta_pos", True),
            "data.use_delta_att": vla.get("use_delta_att", True),
            "data.enable_tail_padding": vla.get("enable_tail_padding", True),
            "data.normalize_actions": vla.get("normalize_actions", True),
            "data.norm_method": vla.get("norm_method", "percentile"),
            "data.frequency": vla.get("frequency", 10),
            "data.compute_global_stats": vla.get("compute_global_stats", True),
            "data.dataset_type": "hf_uav_v2",
        }
        _apply_flat_overrides(cfg, data_sync)

    # 同步 model.history_window
    hw = vla.get("history_window", 4) if vla else 4
    OmegaConf.update(cfg, "model.history_window", hw, merge=True)

    return cfg


def save_config(cfg: DictConfig, save_dir: str, filename: str = "config.yaml"):
    """将解析后的配置保存到目录（供 eval 脚本读取）。"""
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, filename)
    OmegaConf.save(cfg, path)
    return path


def generate_experiment_id(vlm: str, action_head: str, use_depth: bool, action_mode: str) -> str:
    """生成标准化的实验 ID。

    映射:
      (qwen3-2b, groot, depth, pwva)   → exp001
      (qwen3-2b, groot, depth, pw)     → exp002
      ...
      (qwen25-3b, oft, nodepth, pw)    → exp024
    """
    vlm_order = ["qwen3-2b", "qwen3-4b", "qwen25-3b"]
    depth_order = [True, False]
    head_order = ["groot", "oft"]
    mode_order = ["pwva", "pw"]

    try:
        vlm_idx = vlm_order.index(vlm)
        depth_idx = depth_order.index(use_depth)
        head_idx = head_order.index(action_head)
        mode_idx = mode_order.index(action_mode)
    except ValueError:
        return f"custom_{vlm}_{action_head}_{action_mode}"

    exp_num = vlm_idx * 8 + depth_idx * 4 + head_idx * 2 + mode_idx + 1
    return f"exp{exp_num:03d}"

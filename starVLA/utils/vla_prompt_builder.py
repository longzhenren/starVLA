# Copyright 2026 UAV-VLA

"""Utilities for building VLA prompts (system + user) for Qwen backbones."""

from __future__ import annotations

from collections.abc import Sequence as ABCSequence
from typing import Any, Dict, List, Optional, Sequence


def _cfg_get(config: Any, path: Sequence[str], default: Any = None) -> Any:
    """Safe nested getter that supports dict / OmegaConf-like objects."""
    cur = config
    for key in path:
        if cur is None:
            return default
        if isinstance(cur, dict):
            cur = cur.get(key, None)
        else:
            try:
                cur = cur[key]  # OmegaConf supports key indexing
            except Exception:
                cur = getattr(cur, key, None)
        if cur is None:
            return default
    return cur


def _format_vec(vec: Optional[List[float]], precision: int) -> str:
    if vec is None or len(vec) < 3:
        return "(n/a)"
    fmt = f"{{:.{precision}f}}"
    return f"({fmt.format(float(vec[0]))}, {fmt.format(float(vec[1]))}, {fmt.format(float(vec[2]))})"


def _format_vec_or_empty(vec: Optional[List[float]], precision: int, enabled: bool) -> str:
    if not enabled:
        return ""
    if vec is None or len(vec) < 3:
        return "(n/a)"
    fmt = f"{{:.{precision}f}}"
    return f"({fmt.format(float(vec[0]))}, {fmt.format(float(vec[1]))}, {fmt.format(float(vec[2]))})"


class UAVPromptBuilder:
    """
    Build Qwen-style system/user prompts for UAV VLA.

    Notes:
    - Injected context is auxiliary text conditioning only.
    - Euler convention is fixed to JSON/meta order: [roll, yaw, pitch].
    """

    def __init__(self, config: Any):
        self.config = config
        prompt_cfg = _cfg_get(config, ("framework", "qwenvl", "prompt_injection"), {}) or {}

        # Global prompt policy for all experiments:
        # always provide compact system prompt + Current State context.
        self.enable_system_prompt = True
        # Prompt policy: only inject Current State.
        self.inject_first_frame_info = False
        self.inject_history_global_info = False
        self.inject_time_info = False
        self.inject_goal_status = False
        self.inject_current_frame_info = True
        self.history_global_steps = int(prompt_cfg.get("history_global_steps", 4))
        self.float_precision = int(prompt_cfg.get("float_precision", 3))
        self.compact_format = bool(prompt_cfg.get("compact_format", True))
        self.takeoff_start_time_sec = prompt_cfg.get("takeoff_start_time_sec", None)
        self.use_first_frame_as_takeoff_start = bool(prompt_cfg.get("use_first_frame_as_takeoff_start", True))
        raw_principles = prompt_cfg.get("system_principles", [])
        if isinstance(raw_principles, ABCSequence) and not isinstance(raw_principles, (str, bytes)):
            self.system_principles = [str(x).strip() for x in list(raw_principles) if str(x).strip()]
        elif isinstance(raw_principles, str) and raw_principles.strip():
            self.system_principles = [raw_principles.strip()]
        else:
            self.system_principles = []
        self.template = str(prompt_cfg.get("template", "qwen3_vla_system_v1"))

        output_mode = _cfg_get(config, ("datasets", "vla_data", "output_mode"), None)
        if output_mode is None:
            output_mode = _cfg_get(config, ("loss", "output_mode"), "PWVA")
        self.output_mode = str(output_mode).upper()

        horizon = _cfg_get(config, ("framework", "action_model", "action_horizon"), None)
        if horizon is None:
            horizon = _cfg_get(config, ("datasets", "vla_data", "horizon"), 16)
        self.horizon = int(horizon)
        freq = _cfg_get(config, ("datasets", "vla_data", "frequency"), None)
        if freq is None:
            freq = _cfg_get(config, ("data", "frequency"), 10)
        self.frequency_hz = int(freq)

    def _action_format_text(self) -> str:
        if self.output_mode == "PW":
            return "[Δx, Δy, Δz, Δroll, Δyaw, Δpitch]"
        return "[Δx, Δy, Δz, Δroll, Δyaw, Δpitch, vx, vy, vz, ax, ay, az]"

    def build_system_prompt(self) -> Optional[str]:
        if not self.enable_system_prompt:
            return None

        if self.template == "qwen3_vla_system_v1":
            return (
                "UAV control assistant. "
                f"Control frequency: {self.frequency_hz}Hz. "
                "Use visual context and Current State. "
                "Keep motion smooth, safe, and physically consistent."
            )

        # Fallback to the default template behavior.
        return f"You are a UAV VLA assistant. Control frequency: {self.frequency_hz}Hz."

    def _build_context_block(self, prompt_context: Dict[str, Any]) -> str:
        current = (prompt_context.get("current_frame") or {}).get("trajectory") or {}
        current_enabled = self.inject_current_frame_info and bool(current)
        if self.compact_format:
            return (
                "Current State{frame=world,euler=[roll,yaw,pitch],unit=[m,rad,m/s,m/s^2]} "
                f"p={_format_vec_or_empty(current.get('pos'), self.float_precision, current_enabled)}, "
                f"e={_format_vec_or_empty(current.get('euler'), self.float_precision, current_enabled)}, "
                f"v={_format_vec_or_empty(current.get('linvel'), self.float_precision, current_enabled)}, "
                f"a={_format_vec_or_empty(current.get('linacc'), self.float_precision, current_enabled)}"
            )

        lines = ["Current State (frame=world, euler order=[roll,yaw,pitch], units=[m,rad,m/s,m/s^2]):"]
        lines.append(f"- pos={_format_vec_or_empty(current.get('pos'), self.float_precision, current_enabled)}")
        lines.append(f"- euler_ryp={_format_vec_or_empty(current.get('euler'), self.float_precision, current_enabled)}")
        lines.append(f"- linvel={_format_vec_or_empty(current.get('linvel'), self.float_precision, current_enabled)}")
        lines.append(f"- linacc={_format_vec_or_empty(current.get('linacc'), self.float_precision, current_enabled)}")
        return "\n".join(lines)

    def build_user_instruction(self, example: Dict[str, Any]) -> str:
        base_instruction = str(example.get("lang", "")).strip()
        if not base_instruction:
            base_instruction = "Follow the mission objective from visual context."

        prompt_context = example.get("prompt_context")
        if not isinstance(prompt_context, dict):
            prompt_context = {}

        context_block = self._build_context_block(prompt_context)
        return f"What action should the UAV take to {base_instruction}\n\n{context_block}"

    def build_batch_prompts(self, examples: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Return assembled prompts for a batch."""
        instructions = [self.build_user_instruction(ex) for ex in examples]
        system_prompt = self.build_system_prompt()
        if system_prompt is None:
            return {"instructions": instructions, "system_prompts": None}
        return {"instructions": instructions, "system_prompts": [system_prompt for _ in examples]}

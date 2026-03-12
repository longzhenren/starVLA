# Copyright 2026 UAV-VLA Amur@BUAA-ColaLAB
# StateManager: P/V/A state composition and management for UAV control
# StateManager: 无人机控制的 位置/速度/加速度 状态组合与管理

"""
StateManager — 状态管理器
========================

功能概述:
    根据 input_mode 配置, 动态组装无人机的状态向量 (state) 和动作向量 (action)。
    支持以下组合模式:

    ┌───────┬────────────────────────────────────────────────────────────────────────────┬──────┐
    │ 模式  │ 含义                                                                       │ 维度 │
    ├───────┼────────────────────────────────────────────────────────────────────────────┼──────┤
    │  PW   │ 位置delta+姿态delta [Δx, Δy, Δz, Δroll, Δyaw, Δpitch]                     │  6   │
    │  PWVA │ 位置delta+姿态delta+速度+加速度 [Δx,Δy,Δz, Δr,Δy,Δp, vx,vy,vz, ax,ay,az]  │ 12   │
    └───────┴────────────────────────────────────────────────────────────────────────────┴──────┘

    若 include_yaw=True, 则在末尾追加相对航向角 (yaw), 维度 +1。

关键设计:
    - **所有状态均位于局部坐标系** (local frame, 相对于轨迹起点)
    - Action 使用 obs_* 列 (未来观测状态), 而非 cmd_* 列
    - 支持 minmax / zscore 两种归一化方式

典型数据流:
    CSV 原始数据
        → LocalFrameTransformer (全局坐标 → 局部坐标)
        → StateManager.compose_state()   → 当前状态 [D]
        → StateManager.compose_action()  → 未来动作 [H, D]  (H=预测时域)
"""

from typing import Dict, List, Optional, Tuple, Literal
from dataclasses import dataclass, field
import numpy as np
import torch


# ===== CSV 列名映射 =====
# 状态列: 从无人机 CSV 数据中提取观测 (observation) 列
STATE_COLUMNS = {
    # 当前观测 (obs_* 列) — 在全局坐标系下
    "position": ["obs_pos_x", "obs_pos_y", "obs_pos_z"],          # 位置 [m]
    "velocity": ["obs_linvel_x", "obs_linvel_y", "obs_linvel_z"],  # 线速度 [m/s]
    "acceleration": ["obs_linacc_x", "obs_linacc_y", "obs_linacc_z"],  # 线加速度 [m/s²]
    "orientation_quat": ["obs_att_w", "obs_att_x", "obs_att_y", "obs_att_z"],  # 姿态四元数
    "orientation_euler": ["obs_roll", "obs_yaw", "obs_pitch"],  # 欧拉角 [rad], 模型顺序 [roll, yaw, pitch]
    "angular_velocity": ["obs_angvel_x", "obs_angvel_y", "obs_angvel_z"],  # 角速度 [rad/s]
}

# 动作列: 动作 = 未来观测状态 (使用 obs_* 列, 不使用 cmd_* 列)
# 动作由未来 H 步的 obs_* 数据组成
ACTION_COLUMNS = {
    "position": ["obs_pos_x", "obs_pos_y", "obs_pos_z"],
    "velocity": ["obs_linvel_x", "obs_linvel_y", "obs_linvel_z"],
    "acceleration": ["obs_linacc_x", "obs_linacc_y", "obs_linacc_z"],
    "orientation_euler": ["obs_roll", "obs_yaw", "obs_pitch"],
    "angular_velocity": ["obs_angvel_x", "obs_angvel_y", "obs_angvel_z"],
}

# 支持的状态模式
SUPPORTED_MODES = ["PW", "PWVA"]

# 各模式对应的维度 (不含 yaw)
MODE_DIMS = {
    "PW": 6,    # 位置delta+姿态delta: [Δx, Δy, Δz, Δroll, Δyaw, Δpitch]
    "PWVA": 12, # 位置delta+姿态delta+速度+加速度: [Δx, Δy, Δz, Δroll, Δyaw, Δpitch, vx, vy, vz, ax, ay, az]
}


@dataclass
class StateManagerConfig:
    """Configuration for StateManager.
    状态管理器配置类 — 控制状态/动作向量的组合方式与归一化策略。
    """
    # 状态输入模式: 决定从 obs_* 列中提取哪些物理量构成状态向量
    # 可选值: "PW"(位置delta+姿态delta), "PWVA"(位置delta+姿态delta+速度+加速度)
    input_mode: str = "PWVA"  # State input mode
    # 动作输出模式: 决定未来 H 步的动作向量包含哪些物理量
    # 通常与 input_mode 保持一致 (PW 或 PWVA)
    output_mode: str = "PWVA"  # Action output mode
    # 是否在状态/动作向量末尾追加相对航向角 (yaw), 追加后维度 +1
    include_yaw: bool = False  # Whether to include relative yaw
    # 是否使用delta量 (相邻帧变化量) 表示位置和位姿
    # True: 位置和位姿使用 Δp = p_t - p_{t-1}, Δyaw = yaw_t - yaw_{t-1}
    # False: 位置和位姿使用局部坐标系下的绝对值 (相对于起点)
    use_delta: bool = False  # Whether to use delta (frame-to-frame changes) for position and orientation
    # 时间步长 (秒), 默认 0.2s 对应 5Hz 控制频率
    # 用于物理一致性验证中的运动学方程
    dt: float = 0.2  # Time step (5Hz default)
    # 是否对状态/动作向量进行归一化 (训练时通常开启)
    normalize: bool = True  # Whether to normalize states
    # 归一化方式:
    #   "minmax"  — 缩放到 [-1, 1] 范围
    #   "zscore"  — 零均值单位方差标准化
    #   "none"    — 不做归一化
    normalize_mode: str = "minmax"  # Normalization mode: minmax, zscore, none

    # ===== 归一化边界 (若未指定, 将从训练数据中自动统计) =====
    # Normalization bounds (will be computed from data if not provided)
    # 位置归一化边界 (min, max), 单位: 米
    pos_bounds: Optional[Tuple[float, float]] = None  # (min, max) for position
    # 速度归一化边界 (min, max), 单位: 米/秒
    vel_bounds: Optional[Tuple[float, float]] = None  # (min, max) for velocity
    # 加速度归一化边界 (min, max), 单位: 米/秒²
    acc_bounds: Optional[Tuple[float, float]] = None  # (min, max) for acceleration
    # 航向角归一化边界, 固定为 [-pi, pi] (弧度制)
    yaw_bounds: Tuple[float, float] = (-np.pi, np.pi)  # Yaw is always in [-pi, pi]


class StateManager:
    """
    Manages P/V/A state composition for UAV control.
    状态管理器 — 负责从原始观测数据中组装状态/动作向量, 并提供归一化与物理一致性校验。

    Key responsibilities:
    1. Compose state vectors from raw observation columns
    2. Compose action vectors from raw command columns
    3. Support dynamic mode switching (PW, PWVA)
    4. Handle normalization/denormalization
    5. Validate physical consistency

    核心职责:
    1. 从 obs_* 原始列组装状态向量 (compose_state)
    2. 从未来 obs_* 列组装动作向量 (compose_action), 注意不使用 cmd_* 列
    3. 支持动态模式切换 (PW / PWVA)
    4. 归一化 (minmax / zscore) 与反归一化
    5. 物理一致性验证 (牛顿运动学方程)

    All states/actions are expected to be in LOCAL FRAME.
    Use LocalFrameTransformer before passing data to StateManager.
    所有状态/动作应已转换到局部坐标系 (local frame), 调用前需先经过 LocalFrameTransformer。
    """

    def __init__(self, config: StateManagerConfig):
        """
        Initialize StateManager.
        初始化状态管理器: 验证模式合法性, 计算状态/动作维度。

        Args:
            config: StateManagerConfig with mode and normalization settings
                    配置对象, 包含输入/输出模式、归一化策略等
        """
        self.config = config
        # 验证 input_mode 和 output_mode 是否在 SUPPORTED_MODES 中
        self._validate_modes()

        # Compute dimensions
        # 根据模式计算维度, 例如 "PWVA" → 12, 若 include_yaw=True 则 +1
        # state_dim: 状态向量维度 (由 input_mode 决定)
        self.state_dim = self._compute_dim(config.input_mode, config.include_yaw)
        # action_dim: 动作向量维度 (由 output_mode 决定)
        self.action_dim = self._compute_dim(config.output_mode, config.include_yaw)

        # Initialize normalization stats (will be set by set_statistics)
        # 归一化统计量, 需通过 set_statistics() 或 compute_statistics() 设置
        # 格式: {"state": {"mean": [D], "std": [D], "min": [D], "max": [D]},
        #         "action": {"mean": [D], "std": [D], "min": [D], "max": [D]}}
        self._stats = None

    def _validate_modes(self):
        """Validate input/output modes.
        验证输入/输出模式是否合法 (必须在 SUPPORTED_MODES 列表中)。
        """
        if self.config.input_mode not in SUPPORTED_MODES:
            raise ValueError(f"Unsupported input_mode: {self.config.input_mode}. "
                           f"Supported: {SUPPORTED_MODES}")
        if self.config.output_mode not in SUPPORTED_MODES:
            raise ValueError(f"Unsupported output_mode: {self.config.output_mode}. "
                           f"Supported: {SUPPORTED_MODES}")

    def _compute_dim(self, mode: str, include_yaw: bool = False) -> int:
        """Compute state/action dimension based on mode.
        根据模式字符串计算向量维度。
        例如: "PWVA" → 12, "PW" → 6; 若 include_yaw=True 则再 +1。
        """
        # 从 MODE_DIMS 查表获取基础维度
        dim = MODE_DIMS.get(mode, 0)
        # 若包含航向角, 维度 +1
        if include_yaw:
            dim += 1
        return dim

    @property
    def input_dim(self) -> int:
        """Return state input dimension.
        返回状态输入维度 (等同于 self.state_dim)。
        """
        return self.state_dim

    @property
    def output_dim(self) -> int:
        """Return action output dimension.
        返回动作输出维度 (等同于 self.action_dim)。
        """
        return self.action_dim

    def get_state_columns(self) -> List[str]:
        """Get list of required state columns based on input_mode.
        根据 input_mode 返回需要从 CSV 中读取的状态列名列表。
        例如: input_mode="PWVA" → ["obs_pos_x","obs_pos_y","obs_pos_z",
                                    "obs_roll","obs_pitch","obs_yaw",
                                    "obs_linvel_x","obs_linvel_y","obs_linvel_z",
                                    "obs_linacc_x","obs_linacc_y","obs_linacc_z"]
        """
        columns = []
        mode = self.config.input_mode

        # 按 P → W → V → A → yaw 的顺序依次追加列名
        if "P" in mode:
            columns.extend(STATE_COLUMNS["position"])
        if "W" in mode:
            columns.extend(STATE_COLUMNS["orientation_euler"])  # [roll, yaw, pitch]
        if "V" in mode:
            columns.extend(STATE_COLUMNS["velocity"])
        if "A" in mode:
            columns.extend(STATE_COLUMNS["acceleration"])
        if self.config.include_yaw:
            columns.append("obs_yaw")

        return columns

    def get_action_columns(self) -> List[str]:
        """Get list of required action columns based on output_mode.
        根据 output_mode 返回需要从 CSV 中读取的动作列名列表。

        Note: Actions use obs_* columns (future observation states),
        NOT cmd_* columns.
        注意: 动作使用 obs_* 列 (未来观测状态), 而非 cmd_* 列。
        """
        columns = []
        mode = self.config.output_mode

        # 按 P → W → V → A → yaw 的顺序依次追加列名 (与状态列名相同, 但来自未来时间步)
        if "P" in mode:
            columns.extend(ACTION_COLUMNS["position"])
        if "W" in mode:
            columns.extend(ACTION_COLUMNS["orientation_euler"])  # [roll, yaw, pitch]
        if "V" in mode:
            columns.extend(ACTION_COLUMNS["velocity"])
        if "A" in mode:
            columns.extend(ACTION_COLUMNS["acceleration"])
        if self.config.include_yaw:
            columns.append("obs_yaw")

        return columns

    def compose_state(self, obs_data: Dict[str, np.ndarray], prev_obs_data: Optional[Dict[str, np.ndarray]] = None) -> np.ndarray:
        """
        Compose state vector from observation data.
        从观测数据字典中组装状态向量。

        输入: obs_data 字典, 每个值为标量或 [T] 数组
              prev_obs_data 字典 (可选), 用于计算delta量, 仅在 use_delta=True 时需要
        输出: state [D] 或 [T, D], 其中 D = state_dim

        Args:
            obs_data: Dictionary mapping column names to values.
                     Each value can be scalar or array of shape [T] for trajectory.
                     观测数据字典, 键为 CSV 列名 (如 "obs_pos_x"), 值为标量或 [T] 数组
            prev_obs_data: Previous observation data for computing deltas (only needed if use_delta=True).
                          前一帧观测数据, 用于计算delta量 (仅在 use_delta=True 时需要)

        Returns:
            state: np.ndarray of shape [D] or [T, D] where D = state_dim
                   状态向量, 形状为 [D] (单时间步) 或 [T, D] (多时间步)
        """
        # 存放各物理分量的列表, 最后沿最后一轴拼接
        components = []
        mode = self.config.input_mode

        # Extract position
        # 提取位置分量: [x, y, z] → 形状 [3] 或 [T, 3]
        if "P" in mode:
            pos = np.stack([
                obs_data["obs_pos_x"],
                obs_data["obs_pos_y"],
                obs_data["obs_pos_z"]
            ], axis=-1)

            # 如果使用delta量模式, 计算位置变化量 Δp = p_t - p_{t-1}
            if self.config.use_delta and prev_obs_data is not None:
                prev_pos = np.stack([
                    prev_obs_data["obs_pos_x"],
                    prev_obs_data["obs_pos_y"],
                    prev_obs_data["obs_pos_z"]
                ], axis=-1)
                pos = pos - prev_pos  # Delta position

            components.append(pos)

        # Extract attitude (orientation): [roll, yaw, pitch] → 形状 [3] 或 [T, 3]
        if "W" in mode:
            att = np.stack([
                obs_data["obs_roll"],
                obs_data["obs_yaw"],
                obs_data["obs_pitch"],
            ], axis=-1)
            if self.config.use_delta and prev_obs_data is not None:
                prev_att = np.stack([
                    prev_obs_data["obs_roll"],
                    prev_obs_data["obs_yaw"],
                    prev_obs_data["obs_pitch"],
                ], axis=-1)
                att = att - prev_att
                att = np.arctan2(np.sin(att), np.cos(att))
            components.append(att)

        # Extract velocity
        # 提取速度分量: [vx, vy, vz] → 形状 [3] 或 [T, 3]
        # 速度使用实际量, 不计算delta
        if "V" in mode:
            vel = np.stack([
                obs_data["obs_linvel_x"],
                obs_data["obs_linvel_y"],
                obs_data["obs_linvel_z"]
            ], axis=-1)
            components.append(vel)

        # Extract acceleration
        # 提取加速度分量: [ax, ay, az] → 形状 [3] 或 [T, 3]
        # 加速度使用实际量, 不计算delta
        if "A" in mode:
            acc = np.stack([
                obs_data["obs_linacc_x"],
                obs_data["obs_linacc_y"],
                obs_data["obs_linacc_z"]
            ], axis=-1)
            components.append(acc)

        # Extract yaw if requested
        # 提取航向角 (可选): [yaw] → 形状 [1] 或 [T, 1]
        if self.config.include_yaw:
            yaw = obs_data["obs_yaw"]

            # 如果使用delta量模式, 计算航向角变化量 Δyaw = yaw_t - yaw_{t-1}
            if self.config.use_delta and prev_obs_data is not None:
                prev_yaw = prev_obs_data["obs_yaw"]
                yaw = yaw - prev_yaw  # Delta yaw
                # 将delta yaw归一化到 [-pi, pi] 范围
                yaw = np.arctan2(np.sin(yaw), np.cos(yaw))

            # 标量 → [1], 确保可与其他分量拼接
            if yaw.ndim == 0:
                yaw = yaw.reshape(1)
            # [T] → [T, 1], 对齐最后一轴
            elif yaw.ndim == 1:
                yaw = yaw.reshape(-1, 1)
            components.append(yaw)

        # Concatenate all components
        # 沿最后一轴拼接所有分量: [3]+[3]+[3]+[1] → [D] 或 [T, D]
        # 例如 PWVA 模式: [T,3] + [T,3] + [T,3] + [T,3] → [T, 12]
        state = np.concatenate(components, axis=-1)

        # Normalize if enabled
        # 若开启归一化且已设置统计量, 对 state 进行归一化
        # 归一化后形状不变: [D] → [D] 或 [T, D] → [T, D]
        if self.config.normalize and self._stats is not None:
            state = self._normalize(state, "state")

        return state.astype(np.float32)

    def compose_action(self, obs_data: Dict[str, np.ndarray], prev_obs_data: Optional[Dict[str, np.ndarray]] = None) -> np.ndarray:
        """
        Compose action vector from future observation data.
        从未来时间步的观测数据中组装动作向量。

        Actions are future observation states (NOT cmd_* columns).
        The obs_data should contain future timestep observations.
        动作 = 未来 H 步的 obs_* 观测状态, 不使用 cmd_* 列。

        输入: obs_data 字典, 每个值为标量或 [H] 数组 (H = 预测时域长度)
              prev_obs_data 字典 (可选), 用于计算delta量, 仅在 use_delta=True 时需要
        输出: action [D] 或 [H, D], 其中 D = action_dim

        Args:
            obs_data: Dictionary mapping column names to values.
                     Each value can be scalar or array of shape [T] for trajectory.
                     未来观测数据字典, 键为 CSV 列名, 值为标量或 [H] 数组
            prev_obs_data: Previous observation data for computing deltas (only needed if use_delta=True).
                          前一帧观测数据, 用于计算delta量 (仅在 use_delta=True 时需要)

        Returns:
            action: np.ndarray of shape [D] or [T, D] where D = action_dim
                    动作向量, 形状为 [D] (单时间步) 或 [H, D] (多时间步)
        """
        # 存放各物理分量的列表, 最后沿最后一轴拼接
        components = []
        mode = self.config.output_mode

        # Extract position
        # 提取位置分量: [x, y, z] → 形状 [3] 或 [H, 3]
        if "P" in mode:
            pos = np.stack([
                obs_data["obs_pos_x"],
                obs_data["obs_pos_y"],
                obs_data["obs_pos_z"]
            ], axis=-1)

            # 如果使用delta量模式, 计算位置变化量
            # 对于action序列 [H, 3], 计算每一步相对于前一步的delta
            if self.config.use_delta:
                if pos.ndim == 1:
                    # 单时间步: 需要prev_obs_data来计算delta
                    if prev_obs_data is not None:
                        prev_pos = np.stack([
                            prev_obs_data["obs_pos_x"],
                            prev_obs_data["obs_pos_y"],
                            prev_obs_data["obs_pos_z"]
                        ], axis=-1)
                        pos = pos - prev_pos
                elif pos.ndim == 2:
                    # 多时间步 [H, 3]: 计算相邻帧之间的delta
                    # delta[0] = pos[0] - prev_pos (需要prev_obs_data)
                    # delta[i] = pos[i] - pos[i-1] for i > 0
                    pos_deltas = np.zeros_like(pos)
                    if prev_obs_data is not None:
                        prev_pos = np.stack([
                            prev_obs_data["obs_pos_x"],
                            prev_obs_data["obs_pos_y"],
                            prev_obs_data["obs_pos_z"]
                        ], axis=-1)
                        pos_deltas[0] = pos[0] - prev_pos
                    else:
                        pos_deltas[0] = pos[0]  # 第一帧无前一帧, 使用绝对位置

                    # 计算后续帧的delta
                    for i in range(1, len(pos)):
                        pos_deltas[i] = pos[i] - pos[i-1]
                    pos = pos_deltas

            components.append(pos)

        # Extract attitude (orientation): [roll, yaw, pitch] → 形状 [3] 或 [H, 3]
        if "W" in mode:
            att = np.stack([
                obs_data["obs_roll"],
                obs_data["obs_yaw"],
                obs_data["obs_pitch"],
            ], axis=-1)
            if self.config.use_delta:
                if att.ndim == 1:
                    if prev_obs_data is not None:
                        prev_att = np.stack([
                            prev_obs_data["obs_roll"],
                            prev_obs_data["obs_yaw"],
                            prev_obs_data["obs_pitch"],
                        ], axis=-1)
                        att = att - prev_att
                        att = np.arctan2(np.sin(att), np.cos(att))
                elif att.ndim == 2:
                    att_deltas = np.zeros_like(att)
                    if prev_obs_data is not None:
                        prev_att = np.stack([
                            prev_obs_data["obs_roll"],
                            prev_obs_data["obs_yaw"],
                            prev_obs_data["obs_pitch"],
                        ], axis=-1)
                        att_deltas[0] = att[0] - prev_att
                        att_deltas[0] = np.arctan2(np.sin(att_deltas[0]), np.cos(att_deltas[0]))
                    else:
                        att_deltas[0] = att[0]
                    for i in range(1, len(att)):
                        att_deltas[i] = att[i] - att[i-1]
                        att_deltas[i] = np.arctan2(np.sin(att_deltas[i]), np.cos(att_deltas[i]))
                    att = att_deltas
            components.append(att)

        # Extract velocity
        # 提取速度分量: [vx, vy, vz] → 形状 [3] 或 [H, 3]
        # 速度使用实际量, 不计算delta
        if "V" in mode:
            vel = np.stack([
                obs_data["obs_linvel_x"],
                obs_data["obs_linvel_y"],
                obs_data["obs_linvel_z"]
            ], axis=-1)
            components.append(vel)

        # Extract acceleration
        # 提取加速度分量: [ax, ay, az] → 形状 [3] 或 [H, 3]
        # 加速度使用实际量, 不计算delta
        if "A" in mode:
            acc = np.stack([
                obs_data["obs_linacc_x"],
                obs_data["obs_linacc_y"],
                obs_data["obs_linacc_z"]
            ], axis=-1)
            components.append(acc)

        # Extract yaw if requested
        # 提取航向角 (可选): [yaw] → 形状 [1] 或 [H, 1]
        if self.config.include_yaw:
            yaw = obs_data["obs_yaw"]

            # 如果使用delta量模式, 计算航向角变化量
            if self.config.use_delta:
                if yaw.ndim == 0:
                    # 单时间步: 需要prev_obs_data来计算delta
                    if prev_obs_data is not None:
                        prev_yaw = prev_obs_data["obs_yaw"]
                        yaw = yaw - prev_yaw
                        # 将delta yaw归一化到 [-pi, pi] 范围
                        yaw = np.arctan2(np.sin(yaw), np.cos(yaw))
                elif yaw.ndim == 1:
                    # 多时间步 [H]: 计算相邻帧之间的delta
                    yaw_deltas = np.zeros_like(yaw)
                    if prev_obs_data is not None:
                        prev_yaw = prev_obs_data["obs_yaw"]
                        yaw_deltas[0] = yaw[0] - prev_yaw
                        yaw_deltas[0] = np.arctan2(np.sin(yaw_deltas[0]), np.cos(yaw_deltas[0]))
                    else:
                        yaw_deltas[0] = yaw[0]

                    for i in range(1, len(yaw)):
                        yaw_deltas[i] = yaw[i] - yaw[i-1]
                        yaw_deltas[i] = np.arctan2(np.sin(yaw_deltas[i]), np.cos(yaw_deltas[i]))
                    yaw = yaw_deltas

            # 标量 → [1], 确保可与其他分量拼接
            if yaw.ndim == 0:
                yaw = yaw.reshape(1)
            # [H] → [H, 1], 对齐最后一轴
            elif yaw.ndim == 1:
                yaw = yaw.reshape(-1, 1)
            components.append(yaw)

        # Concatenate all components
        # 沿最后一轴拼接所有分量: 例如 PWVA 模式 [H,3]+[H,3]+[H,3]+[H,3] → [H, 12]
        action = np.concatenate(components, axis=-1)

        # Normalize if enabled
        # 若开启归一化且已设置统计量, 对 action 进行归一化
        # 归一化后形状不变: [D] → [D] 或 [H, D] → [H, D]
        if self.config.normalize and self._stats is not None:
            action = self._normalize(action, "action")

        return action.astype(np.float32)

    def set_statistics(self, stats: Dict[str, Dict[str, float]]):
        """
        Set normalization statistics.
        设置归一化统计量 (从外部传入, 例如从预先计算的文件中加载)。

        Args:
            stats: Dictionary with keys 'state' and 'action', each containing
                   'mean', 'std', 'min', 'max' arrays matching state/action dims
                   归一化统计字典, 格式:
                   {"state": {"mean": [D], "std": [D], "min": [D], "max": [D]},
                    "action": {"mean": [D], "std": [D], "min": [D], "max": [D]}}
                   其中 [D] 为与状态/动作维度对应的一维数组
        """
        self._stats = stats

    def compute_statistics(self, trajectories: List[Dict]) -> Dict:
        """
        Compute normalization statistics from a list of trajectories.
        从一组轨迹数据中计算归一化统计量 (均值、标准差、最小值、最大值)。

        输入: trajectories — 轨迹字典列表, 每条轨迹包含 "state" 和/或 "action" 键
              其中 traj["state"] 形状为 [T_i, D_state], traj["action"] 形状为 [T_i, D_action]
        输出: stats 字典, 包含按维度统计的 mean/std/min/max, 每个形状为 [D]

        Args:
            trajectories: List of trajectory dictionaries with state/action data

        Returns:
            stats: Dictionary with normalization statistics
        """
        all_states = []
        all_actions = []

        # 遍历所有轨迹, 收集状态和动作数据
        for traj in trajectories:
            if "state" in traj:
                all_states.append(traj["state"])
            if "action" in traj:
                all_actions.append(traj["action"])

        stats = {}

        if all_states:
            # 拼接所有轨迹的状态: [T1, D] + [T2, D] + ... → [N, D], N = sum(T_i)
            states = np.concatenate(all_states, axis=0)
            # 沿样本轴 (axis=0) 计算统计量, 每个统计值形状为 [D]
            stats["state"] = {
                "mean": np.mean(states, axis=0),       # 均值 [D]
                "std": np.std(states, axis=0) + 1e-8,   # 标准差 [D], 加 eps 防除零
                "min": np.min(states, axis=0),           # 最小值 [D]
                "max": np.max(states, axis=0),           # 最大值 [D]
            }

        if all_actions:
            # 拼接所有轨迹的动作: [T1, D] + [T2, D] + ... → [N, D]
            actions = np.concatenate(all_actions, axis=0)
            # 沿样本轴 (axis=0) 计算统计量, 每个统计值形状为 [D]
            stats["action"] = {
                "mean": np.mean(actions, axis=0),       # 均值 [D]
                "std": np.std(actions, axis=0) + 1e-8,   # 标准差 [D], 加 eps 防除零
                "min": np.min(actions, axis=0),           # 最小值 [D]
                "max": np.max(actions, axis=0),           # 最大值 [D]
            }

        # 保存统计量到实例变量, 后续 _normalize / denormalize 使用
        self._stats = stats
        return stats

    def _normalize(self, data: np.ndarray, data_type: str) -> np.ndarray:
        """
        Normalize data using stored statistics.
        使用已存储的统计量对数据进行归一化。

        输入: data [..., D] — 原始数据, 最后一轴为特征维度
        输出: normalized [..., D] — 归一化后的数据, 形状不变

        数学公式:
            minmax 模式:
                range = max - min                       (逐维度计算)
                normalized = 2 * (data - min) / range - 1   → 映射到 [-1, 1]
            zscore 模式:
                normalized = (data - mean) / std            → 零均值, 单位方差

        Args:
            data: Input array of shape [..., D]
                  输入数组, 最后一维 D 对应 state_dim 或 action_dim
            data_type: 'state' or 'action'
                       指定使用哪组统计量

        Returns:
            Normalized array
            归一化后的数组, 形状与输入相同, 值被裁剪到 [-10, 10] 防止极端值
        """
        # 若统计量未设置或不包含对应类型, 直接返回原数据
        if self._stats is None or data_type not in self._stats:
            return data

        s = self._stats[data_type]

        if self.config.normalize_mode == "minmax":
            # Scale to [-1, 1]
            # MinMax 归一化: 将数据线性映射到 [-1, 1] 区间
            # 步骤 1: 计算每个维度的值域 range = max - min, 形状 [D]
            data_range = s["max"] - s["min"]
            # 步骤 2: 防除零 — 若某维度的 range < 1e-8 (几乎常量), 将其设为 1.0
            data_range = np.where(data_range < 1e-8, 1.0, data_range)
            # 步骤 3: 线性变换 — (data - min) / range ∈ [0, 1], 再 *2 - 1 ∈ [-1, 1]
            normalized = 2.0 * (data - s["min"]) / data_range - 1.0
        elif self.config.normalize_mode == "zscore":
            # Z-score normalization
            # Z-score 标准化: (data - mean) / std, 结果近似服从 N(0, 1)
            normalized = (data - s["mean"]) / s["std"]
        else:
            # 不做归一化, 直接返回
            normalized = data

        # 裁剪极端值到 [-10, 10], 防止异常数据导致训练不稳定
        return np.clip(normalized, -10.0, 10.0)  # Clip extreme values

    def denormalize(self, data: np.ndarray, data_type: str) -> np.ndarray:
        """
        Denormalize data using stored statistics.
        反归一化: 将归一化后的数据恢复到原始物理量纲。

        输入: data [..., D] — 归一化后的数据
        输出: denormalized [..., D] — 恢复原始量纲的数据

        数学公式 (与 _normalize 互逆):
            minmax 模式 (逆变换):
                denormalized = (data + 1) / 2 * range + min
                即: [-1, 1] → [0, 1] → [min, max]
            zscore 模式 (逆变换):
                denormalized = data * std + mean
                即: N(0,1) → N(mean, std)

        Args:
            data: Normalized array of shape [..., D]
                  归一化后的数组
            data_type: 'state' or 'action'
                       指定使用哪组统计量进行反变换

        Returns:
            Denormalized array
            恢复原始量纲的数组, 形状与输入相同
        """
        # 若统计量未设置或不包含对应类型, 直接返回原数据
        if self._stats is None or data_type not in self._stats:
            return data

        s = self._stats[data_type]

        if self.config.normalize_mode == "minmax":
            # MinMax 反归一化: [-1, 1] → [min, max]
            # range = max - min, 形状 [D]
            data_range = s["max"] - s["min"]
            # (data + 1) / 2 将 [-1, 1] 映射回 [0, 1], 再乘以 range 并加 min
            denormalized = (data + 1.0) / 2.0 * data_range + s["min"]
        elif self.config.normalize_mode == "zscore":
            # Z-score 反标准化: data * std + mean, 恢复原始分布
            denormalized = data * s["std"] + s["mean"]
        else:
            # 未做归一化, 直接返回
            denormalized = data

        return denormalized

    def validate_physics_consistency(
        self,
        state_seq: np.ndarray,
        dt: Optional[float] = None
    ) -> Dict[str, float]:
        """
        Validate physical consistency of a state sequence.
        验证状态序列的物理一致性 — 检查 P/V/A 之间是否满足牛顿运动学方程。

        输入: state_seq [T, D] — 时间序列状态, T 为时间步数, D 为状态维度
        输出: results 字典 — 包含各项一致性误差 (MAE), 值越小越一致

        基于牛顿运动学的离散化方程:
            PWVA 模式 (匀加速假设, p为delta):
                速度一致性:  v(t+1) = v(t) + a(t) * dt
                位置delta一致性:  Δp(t) = v(t-1)*dt + 0.5*a(t-1)*dt^2
            PW 模式: 无速度/加速度, 无法进行物理一致性验证

        For PWVA mode, checks:
        - v_{t+1} ≈ v_t + a_t * dt
        - p_{t+1} ≈ p_t + v_t * dt + 0.5 * a_t * dt^2

        Args:
            state_seq: State sequence of shape [T, D]
                       状态序列, 形状 [T, D], 其中 D 取决于 input_mode
            dt: Time step (uses config.dt if not provided)
                时间步长 (秒), 若未指定则使用 config.dt

        Returns:
            Dictionary with consistency metrics
            一致性指标字典, 键为指标名, 值为 MAE (平均绝对误差)
        """
        # 若未指定 dt, 使用配置中的默认值 (通常 0.2s = 5Hz)
        if dt is None:
            dt = self.config.dt

        mode = self.config.input_mode
        results = {}

        if mode == "PWVA":
            # Extract P, W, V, A — PWVA: P at 0:3, W at 3:6, V at 6:9, A at 9:12
            # state_seq [T, 12] → p [T, 3], v [T, 3], a [T, 3]
            p = state_seq[:, 0:3]    # 位置delta: 列 0-2 (Δx, Δy, Δz)
            v = state_seq[:, 6:9]     # 速度: 列 6-8 (vx, vy, vz)
            a = state_seq[:, 9:12]    # 加速度: 列 9-11 (ax, ay, az)

            # Check velocity consistency: v_{t+1} = v_t + a_t * dt
            v_pred = v[:-1] + a[:-1] * dt
            v_actual = v[1:]
            v_error = np.mean(np.abs(v_pred - v_actual))
            results["velocity_consistency_error"] = float(v_error)

            # Check position consistency: 对于delta量, Δp(t) = v(t-1)*dt + 0.5*a(t-1)*dt^2
            # p[i] = delta from step i-1 to i, 应满足 p[i] ≈ v[i-1]*dt + 0.5*a[i-1]*dt^2
            p_pred = v[:-1] * dt + 0.5 * a[:-1] * dt**2  # [T-1, 3]
            p_actual = p[1:]                               # [T-1, 3]
            p_error = np.mean(np.abs(p_pred - p_actual))
            results["position_consistency_error"] = float(p_error)

        elif mode == "PW":
            # PW 模式仅含位置delta+姿态delta, 无速度/加速度, 无法进行物理一致性验证
            pass

        return results

    def get_component_indices(self, mode: Optional[str] = None) -> Dict[str, Tuple[int, int]]:
        """
        Get indices for each component in the state/action vector.
        获取状态/动作向量中各物理分量的索引区间。

        输入: mode 模式字符串 (若为 None 则使用 input_mode)
        输出: 字典, 键为分量名, 值为 (start, end) 索引元组

        例如 mode="PWVA", include_yaw=True:
            {"position": (0, 3), "attitude": (3, 6), "velocity": (6, 9), "acceleration": (9, 12), "yaw": (12, 13)}
        可用于 data[..., start:end] 切片提取对应分量。

        Args:
            mode: Mode string (uses input_mode if not provided)
                  模式字符串, 若未指定则默认使用 input_mode

        Returns:
            Dictionary mapping component names to (start, end) indices
            分量名到索引区间的映射字典
        """
        if mode is None:
            mode = self.config.input_mode

        indices = {}
        # offset 记录当前分量在向量中的起始位置, 按 P → W → V → A → yaw 顺序递增
        offset = 0

        # 位置分量占 3 维: [x, y, z] 或 [Δx, Δy, Δz], 索引 [offset, offset+3)
        if "P" in mode:
            indices["position"] = (offset, offset + 3)
            offset += 3
        # 姿态分量占 3 维: [roll, yaw, pitch] 或 [Δroll, Δyaw, Δpitch], 索引 [offset, offset+3)
        if "W" in mode:
            indices["attitude"] = (offset, offset + 3)
            offset += 3
        # 速度分量占 3 维: [vx, vy, vz], 索引 [offset, offset+3)
        if "V" in mode:
            indices["velocity"] = (offset, offset + 3)
            offset += 3
        # 加速度分量占 3 维: [ax, ay, az], 索引 [offset, offset+3)
        if "A" in mode:
            indices["acceleration"] = (offset, offset + 3)
            offset += 3
        # 航向角分量占 1 维: [yaw], 索引 [offset, offset+1)
        if self.config.include_yaw:
            indices["yaw"] = (offset, offset + 1)
            offset += 1

        return indices

    def split_components(
        self,
        data: np.ndarray,
        mode: Optional[str] = None
    ) -> Dict[str, np.ndarray]:
        """
        Split state/action vector into named components.
        将状态/动作向量沿最后一轴拆分为命名分量。

        输入: data [..., D] — 状态或动作向量
        输出: 字典, 键为分量名, 值为对应切片的数组

        例如 mode="PWVA", data 形状 [B, T, 12]:
            {"position": [B, T, 3], "attitude": [B, T, 3], "velocity": [B, T, 3], "acceleration": [B, T, 3]}

        Args:
            data: Array of shape [..., D]
                  状态或动作数组, 最后一维 D 对应 state_dim 或 action_dim
            mode: Mode string (uses input_mode if not provided)
                  模式字符串, 若未指定则默认使用 input_mode

        Returns:
            Dictionary mapping component names to arrays
            分量名到数组切片的映射字典
        """
        # 获取各分量的索引区间
        indices = self.get_component_indices(mode)
        components = {}

        # 按索引区间切片: data[..., start:end] 保持前面所有维度不变
        for name, (start, end) in indices.items():
            components[name] = data[..., start:end]

        return components

    def __repr__(self) -> str:
        return (f"StateManager(input_mode={self.config.input_mode}, "
                f"output_mode={self.config.output_mode}, "
                f"state_dim={self.state_dim}, action_dim={self.action_dim}, "
                f"include_yaw={self.config.include_yaw})")


def create_state_manager(
    input_mode: str = "PWVA",
    output_mode: str = "PWVA",
    include_yaw: bool = False,
    use_delta: bool = False,
    dt: float = 0.2,
    normalize: bool = True,
    normalize_mode: str = "minmax"
) -> StateManager:
    """
    Factory function to create StateManager.
    工厂函数 — 快捷创建 StateManager 实例, 避免手动构造 StateManagerConfig。

    典型用法:
        # 使用 PWVA 模式（位置delta+姿态delta+速度+加速度）
        sm = create_state_manager(input_mode="PWVA", output_mode="PWVA", dt=0.2)
        # sm.state_dim = 12, sm.action_dim = 12

        # 使用delta量（相邻帧变化量）
        sm = create_state_manager(input_mode="PWVA", output_mode="PWVA", use_delta=True, dt=0.2)
        # 位置和位姿使用Δp和Δatt，速度和加速度使用实际量

        sm = create_state_manager(input_mode="PW", output_mode="PW", include_yaw=True)
        # sm.state_dim = 7 (6 + 1), sm.action_dim = 7

    Args:
        input_mode: State input mode (PW, PWVA)
                    状态输入模式, 决定状态向量包含哪些物理量
        output_mode: Action output mode (PW, PWVA)
                     动作输出模式, 决定动作向量包含哪些物理量
        include_yaw: Whether to include relative yaw
                     是否追加相对航向角, 追加后维度 +1
        use_delta: Whether to use delta (frame-to-frame changes) for position and orientation
                   是否使用delta量（相邻帧变化量）表示位置和位姿
                   True: 位置和位姿使用Δp和Δyaw，速度和加速度使用实际量
                   False: 所有量使用局部坐标系下的绝对值
        dt: Time step in seconds (default 0.2 = 5Hz)
            时间步长 (秒), 用于物理一致性验证
        normalize: Whether to normalize states/actions
                   是否开启归一化
        normalize_mode: Normalization mode (minmax, zscore, none)
                        归一化方式

    Returns:
        Configured StateManager instance
        配置好的 StateManager 实例
    """
    # 构造配置对象
    config = StateManagerConfig(
        input_mode=input_mode,
        output_mode=output_mode,
        include_yaw=include_yaw,
        use_delta=use_delta,
        dt=dt,
        normalize=normalize,
        normalize_mode=normalize_mode,
    )
    # 用配置对象创建并返回 StateManager
    return StateManager(config)

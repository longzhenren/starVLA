# Copyright 2026 UAV-VLA Amur@BUAA-ColaLAB
# LocalFrameTransformer: GPS/World coordinate to Local Cartesian frame transformation
# 局部坐标系变换器: 将全局 GPS/世界坐标转换为局部笛卡尔坐标系

"""
LocalFrameTransformer / 局部坐标系变换器
=========================================
Converts global GPS/world coordinates to local Cartesian frame.
将全局 GPS/世界坐标转换为局部笛卡尔坐标系。

局部坐标系以每条轨迹的第一帧 (t=0) 为锚点:
The local frame is anchored at the first frame of each trajectory (t=0):
- 原点 (Origin): t=0 时刻的位置 p_origin = [x₀, y₀, z₀]
- X轴 (X-axis): 与初始航向 (yaw) 对齐; 若航向不可用则与世界 X 轴对齐
- Z轴 (Z-axis): 向上, 与世界 Z 轴一致
- Y轴 (Y-axis): 满足右手坐标系

关键变换公式 / Key transformation formulas:
1. 位置变换 (Position):  p_local = R_z(-yaw₀) @ (p_global - p_origin)
2. 速度变换 (Velocity):  v_local = R_z(-yaw₀) @ v_global       (仅旋转, 无平移)
3. 加速度变换 (Acceleration): a_local = R_z(-yaw₀) @ a_global  (与速度变换相同)
4. 航向角变换 (Yaw):     yaw_local = wrap(yaw_global - yaw_origin)  (归一化到 [-π, π])

其中 R_z(θ) 为绕 Z 轴的旋转矩阵:
    ┌ cos(θ)  -sin(θ)  0 ┐
    │ sin(θ)   cos(θ)  0 │
    └   0        0     1 ┘

这是具身智能模型中的「空间锚点技巧」(Spatial Anchor Trick),
使模型对绝对世界位置具有不变性, 只关注相对运动。
"""

from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 辅助函数 / Helper Functions
# ---------------------------------------------------------------------------

def wrap_angle(angle: np.ndarray) -> np.ndarray:
    """Wrap angle to [-π, π]. / 角度归一化到 [-π, π]。

    角度归一化公式: wrapped = (angle + π) mod 2π - π
    例如: 输入 3π → (3π + π) mod 2π - π = 4π mod 2π - π = 0 - π = -π
    例如: 输入 -2π → (-2π + π) mod 2π - π = -π mod 2π - π = π - π = 0
    确保所有角度值落在 [-π, π] 范围内, 避免 2π 跳变问题。
    """
    return (angle + np.pi) % (2 * np.pi) - np.pi


def rotation_matrix_z(yaw: float) -> np.ndarray:
    """
    Create 3x3 rotation matrix for rotation around Z-axis.
    绕Z轴旋转矩阵 R_z(yaw)。

    构造的 3x3 旋转矩阵如下:
        ┌ cos(yaw)  -sin(yaw)  0 ┐
        │ sin(yaw)   cos(yaw)  0 │
        └    0          0      1 ┘

    Z 轴分量不变 (第三行第三列为 1), 仅在 XY 平面内旋转。
    当 yaw > 0 时为逆时针旋转 (从 Z 轴正方向俯视)。

    Args:
        yaw: Rotation angle in radians / 旋转角度 (弧度)

    Returns:
        3x3 rotation matrix / 3x3 旋转矩阵
    """
    # c = cos(yaw), s = sin(yaw) — 旋转矩阵的基本三角函数分量
    c, s = np.cos(yaw), np.sin(yaw)
    # 构造绕 Z 轴的旋转矩阵 R_z(yaw)
    # 第一行: [cos, -sin, 0] — X' 轴在旧坐标系中的方向
    # 第二行: [sin,  cos, 0] — Y' 轴在旧坐标系中的方向
    # 第三行: [0,    0,   1] — Z  轴不变
    return np.array([
        [c, -s, 0],
        [s,  c, 0],
        [0,  0, 1]
    ])


def quaternion_to_euler(q: np.ndarray) -> Tuple[float, float, float]:
    """
    Convert quaternion [w, x, y, z] to Euler angles [roll, pitch, yaw].
    四元数转欧拉角: q = [w, x, y, z] → (roll, pitch, yaw)。

    四元数 q = w + xi + yj + zk 是表示三维旋转的紧凑无万向锁表示。
    此函数将其转换为 ZYX 内旋顺序的欧拉角 (Tait-Bryan angles):
      - roll  (横滚): 绕 X 轴旋转
      - pitch (俯仰): 绕 Y 轴旋转
      - yaw   (偏航): 绕 Z 轴旋转

    注意: 当 pitch 接近 ±π/2 时存在万向锁 (gimbal lock),
    此时 sinp ≥ 1, 直接截断为 ±π/2。

    Args:
        q: Quaternion array [w, x, y, z] / 四元数数组 [w, x, y, z]

    Returns:
        Tuple of (roll, pitch, yaw) in radians / 欧拉角元组 (弧度)
    """
    # 提取四元数分量: w 为实部, x/y/z 为虚部
    w, x, y, z = q[0], q[1], q[2], q[3]

    # Roll (横滚角, 绕 X 轴旋转)
    # 公式: roll = atan2(2(wx + yz), 1 - 2(x² + y²))
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    # Pitch (俯仰角, 绕 Y 轴旋转)
    # 公式: pitch = arcsin(2(wy - zx))
    # 当 |sinp| ≥ 1 时触发万向锁, 截断为 ±π/2
    sinp = 2 * (w * y - z * x)
    if np.abs(sinp) >= 1:
        # 万向锁保护: 防止 arcsin 输入超出 [-1, 1] 范围
        pitch = np.sign(sinp) * np.pi / 2
    else:
        pitch = np.arcsin(sinp)

    # Yaw (偏航角, 绕 Z 轴旋转) — 这是 UAV 航向角, 用于构造局部坐标系
    # 公式: yaw = atan2(2(wz + xy), 1 - 2(y² + z²))
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)

    return roll, pitch, yaw


# ---------------------------------------------------------------------------
# 局部坐标系变换器类 / LocalFrameTransformer Class
# ---------------------------------------------------------------------------

class LocalFrameTransformer:
    """
    Transforms trajectory data from global/world frame to local frame.
    将轨迹数据从全局/世界坐标系变换到局部坐标系。

    局部坐标系以轨迹的第一帧为锚点:
    The local frame is anchored at the trajectory's first frame:
    - 原点设在初始位置 p_origin
    - X 轴与初始航向 yaw₀ 对齐 (可选)

    这是具身智能模型中的「空间锚点技巧」(Spatial Anchor Trick),
    使模型对绝对世界位置具有不变性, 只需学习相对运动模式。
    This is the "Spatial Anchor Trick" for embodied AI models,
    making the model invariant to absolute world position.
    """

    def __init__(
        self,
        align_heading: bool = True,
        origin_idx: int = 0,
        preserve_z: bool = True
    ):
        """
        Initialize LocalFrameTransformer.
        初始化局部坐标系变换器。

        Args:
            align_heading: 是否将 X 轴与初始航向对齐 / Whether to align X-axis with initial heading
            origin_idx: 用作原点的帧索引 (默认: 0, 即第一帧) / Index of frame to use as origin
            preserve_z: 是否保留世界坐标系的 Z 轴 (高度) / Whether to preserve Z (altitude) in world frame
        """
        self.align_heading = align_heading    # 是否启用航向对齐
        self.origin_idx = origin_idx          # 原点帧索引 (通常为 0)
        self.preserve_z = preserve_z          # 是否保留世界 Z 轴高度 (UAV 高度通常保留绝对值)

        # 以下属性将在 set_origin() 中设置
        # Will be set by set_origin()
        self._origin_pos = None          # 原点位置 [x₀, y₀, z₀]
        self._origin_yaw = None          # 原点航向角 yaw₀ (弧度)
        self._rotation_matrix = None     # 旋转矩阵 R = R_z(-yaw₀), 形状 [3, 3]

    def set_origin(
        self,
        origin_pos: np.ndarray,
        origin_yaw: Optional[float] = None
    ):
        """
        Set the origin for local frame transformation.
        设置局部坐标系的原点。

        Args:
            origin_pos: 原点位置 [x, y, z] / Origin position [x, y, z]
            origin_yaw: 原点航向角 (弧度, 可选) / Origin yaw angle in radians (optional)
        """
        # 存储原点位置, 转为 float64 确保精度
        self._origin_pos = np.asarray(origin_pos, dtype=np.float64)
        # 若未提供航向角, 默认为 0 (不旋转)
        self._origin_yaw = origin_yaw if origin_yaw is not None else 0.0

        if self.align_heading and origin_yaw is not None:
            # 构造旋转矩阵: R = R_z(-yaw₀)
            # 使用负 yaw 是为了将初始航向旋转到与 X 轴对齐
            # 即: 如果无人机初始朝向 yaw₀, 旋转 -yaw₀ 后朝向变为 0 (X 轴方向)
            # Rotation to align heading with X-axis
            self._rotation_matrix = rotation_matrix_z(-origin_yaw)
        else:
            # 不旋转, 使用单位矩阵 I₃
            self._rotation_matrix = np.eye(3)

    def set_origin_from_dataframe(
        self,
        df: pd.DataFrame,
        idx: Optional[int] = None
    ):
        """
        Set origin from a trajectory DataFrame.
        从轨迹 DataFrame 中自动提取原点信息。

        从第 idx 行提取原点位置 [obs_pos_x, obs_pos_y, obs_pos_z] 和航向角 obs_yaw。
        若 DataFrame 中无 obs_yaw 列, 则尝试从四元数 [obs_att_w/x/y/z] 转换。
        若均不可用, 默认 yaw = 0。

        Args:
            df: 轨迹 DataFrame, 需包含 obs_pos_x/y/z 列 / Trajectory DataFrame
            idx: 用作原点的帧索引 (默认: self.origin_idx) / Frame index to use as origin
        """
        if idx is None:
            idx = self.origin_idx

        # 取第 idx 行作为原点帧
        row = df.iloc[idx]
        # 提取原点位置 p_origin = [x₀, y₀, z₀]
        origin_pos = np.array([
            row["obs_pos_x"],
            row["obs_pos_y"],
            row["obs_pos_z"]
        ])

        # 获取航向角 yaw₀: 优先从欧拉角列获取, 其次从四元数转换
        # Get yaw from Euler angles or quaternion
        if "obs_yaw" in df.columns:
            # 方式一: 直接从 obs_yaw 列读取
            origin_yaw = row["obs_yaw"]
        elif all(c in df.columns for c in ["obs_att_w", "obs_att_x", "obs_att_y", "obs_att_z"]):
            # 方式二: 从四元数 [w, x, y, z] 转换为欧拉角, 取 yaw 分量
            q = np.array([row["obs_att_w"], row["obs_att_x"], row["obs_att_y"], row["obs_att_z"]])
            _, _, origin_yaw = quaternion_to_euler(q)
        else:
            # 方式三: 无航向信息, 默认 yaw₀ = 0 (不旋转)
            origin_yaw = 0.0

        self.set_origin(origin_pos, origin_yaw)

    def transform_position(self, pos: np.ndarray) -> np.ndarray:
        """
        Transform position from global to local frame.
        位置变换: 全局坐标 → 局部坐标。

        变换流程:
        1. 平移: pos_centered = pos_global - p_origin  (将原点移到 t=0 位置)
        2. 旋转: pos_local = R @ pos_centered           (将航向对齐到 X 轴)
        3. Z 轴保留 (可选): 保持世界坐标系的高度值不变

        # pos: [N, 3] 全局坐标 → pos_local: [N, 3] 局部坐标

        Args:
            pos: Position array of shape [..., 3] / 位置数组, 形状 [..., 3]

        Returns:
            Local position array of same shape / 局部坐标位置数组, 形状不变
        """
        if self._origin_pos is None:
            raise RuntimeError("Origin not set. Call set_origin() first.")

        # 第一步: 平移 — 减去原点位置, 使 t=0 的位置变为 [0, 0, 0]
        # Translate to origin
        pos_centered = pos - self._origin_pos

        # 第二步: 旋转 — 将航向对齐到 X 轴方向
        # Rotate if heading alignment is enabled
        if self.align_heading:
            # 处理单点 [3] 和轨迹 [N, 3] 两种情况
            # Handle both single point and trajectory
            original_shape = pos_centered.shape
            if pos_centered.ndim == 1:
                # 单点: R @ p, 矩阵乘向量 [3, 3] @ [3] = [3]
                pos_local = self._rotation_matrix @ pos_centered
            else:
                # 批量轨迹点: [N, 3] @ [3, 3].T = [N, 3]
                # 等价于对每个点做 R @ p, 但利用矩阵乘法批量计算
                # Reshape for batch matrix multiply: [N, 3] @ [3, 3].T = [N, 3]
                pos_local = pos_centered @ self._rotation_matrix.T
        else:
            pos_local = pos_centered

        # 第三步 (可选): 保留世界坐标系的 Z 轴 (高度)
        # UAV 场景中高度通常使用绝对值, 不做旋转变换
        # Optionally preserve world Z
        if self.preserve_z:
            if pos_local.ndim == 1:
                pos_local[2] = pos[2]
            else:
                pos_local[..., 2] = pos[..., 2]

        return pos_local.astype(np.float32)

    def transform_velocity(self, vel: np.ndarray) -> np.ndarray:
        """
        Transform velocity from global to local frame.
        速度变换: 全局坐标 → 局部坐标 (仅旋转, 无平移)。

        速度是自由向量, 不受平移影响, 只需旋转:
          v_local = R @ v_global

        # vel: [N, 3] 全局速度 → vel_local: [N, 3] 局部速度

        与位置变换的区别: 不需要减去原点位置 (无平移步骤)。

        Args:
            vel: Velocity array of shape [..., 3] / 速度数组, 形状 [..., 3]

        Returns:
            Local velocity array of same shape / 局部坐标速度数组, 形状不变
        """
        # 若旋转矩阵未设置, 直接返回原始速度
        if self._rotation_matrix is None:
            return vel.astype(np.float32)

        if self.align_heading:
            if vel.ndim == 1:
                # 单点: R @ v, [3, 3] @ [3] = [3]
                vel_local = self._rotation_matrix @ vel
            else:
                # 批量: [N, 3] @ [3, 3].T = [N, 3] (与位置变换相同的旋转操作)
                vel_local = vel @ self._rotation_matrix.T
        else:
            vel_local = vel

        return vel_local.astype(np.float32)

    def transform_acceleration(self, acc: np.ndarray) -> np.ndarray:
        """
        Transform acceleration from global to local frame.
        加速度变换: 全局坐标 → 局部坐标。

        加速度与速度同为自由向量, 变换方式完全相同: a_local = R @ a_global。
        Same as velocity transformation since acceleration is a vector.

        # acc: [N, 3] 全局加速度 → acc_local: [N, 3] 局部加速度

        Args:
            acc: Acceleration array of shape [..., 3] / 加速度数组, 形状 [..., 3]

        Returns:
            Local acceleration array of same shape / 局部坐标加速度数组, 形状不变
        """
        # 加速度变换直接复用速度变换逻辑 (仅旋转, 无平移)
        return self.transform_velocity(acc)

    def transform_yaw(self, yaw: np.ndarray) -> np.ndarray:
        """
        Transform yaw from global to local frame (relative to origin yaw).
        航向角变换: 全局偏航角 → 局部偏航角 (相对于原点航向)。

        变换公式: yaw_local = wrap(yaw_global - yaw_origin)
        结果归一化到 [-π, π] 范围, 避免角度跳变。

        Args:
            yaw: Yaw array of shape [...] / 偏航角数组

        Returns:
            Local yaw array of same shape, wrapped to [-π, π]
            局部偏航角数组, 归一化到 [-π, π]
        """
        # 若原点航向未设置, 仅做角度归一化
        if self._origin_yaw is None:
            return wrap_angle(yaw).astype(np.float32)

        # 减去原点航向角, 得到相对航向
        yaw_local = yaw - self._origin_yaw
        # 归一化到 [-π, π], 确保结果无 2π 跳变
        return wrap_angle(yaw_local).astype(np.float32)

    def transform_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform entire trajectory DataFrame to local frame.
        将整个轨迹 DataFrame 从全局坐标系变换到局部坐标系。

        逐列变换流程:
        1. 从第一帧提取原点 (位置 + 航向角), 调用 set_origin_from_dataframe()
        2. 观测位置列 obs_pos_x/y/z:      位置变换 (平移 + 旋转)
        3. 指令位置列 cmd_x/y/z:           位置变换 (平移 + 旋转)
        4. 观测速度列 obs_linvel_x/y/z:    速度变换 (仅旋转)
        5. 指令速度列 cmd_vx/vy/vz:        速度变换 (仅旋转)
        6. 观测加速度列 obs_linacc_x/y/z:  加速度变换 (仅旋转)
        7. 指令加速度列 cmd_ax/ay/az:      加速度变换 (仅旋转)
        8. 航向角列 obs_yaw / cmd_yaw:     相对航向变换 (减去原点 yaw 并归一化)

        每组列仅在 DataFrame 中存在时才进行变换, 缺失列将被跳过。

        Args:
            df: 包含全局坐标的轨迹 DataFrame / Trajectory DataFrame with global coordinates

        Returns:
            新的 DataFrame, 包含局部坐标 / New DataFrame with local coordinates
        """
        # 从第一帧自动提取原点位置和航向角
        # Set origin from first frame
        self.set_origin_from_dataframe(df)

        # 创建副本, 避免修改原始数据
        # Create copy
        df_local = df.copy()

        # --- 位置变换 (Position) ---
        # 观测位置: obs_pos_x/y/z [N, 3] 全局坐标 → 局部坐标
        # Transform observation positions
        if all(c in df.columns for c in ["obs_pos_x", "obs_pos_y", "obs_pos_z"]):
            pos_global = df[["obs_pos_x", "obs_pos_y", "obs_pos_z"]].values
            pos_local = self.transform_position(pos_global)
            df_local["obs_pos_x"] = pos_local[:, 0]
            df_local["obs_pos_y"] = pos_local[:, 1]
            df_local["obs_pos_z"] = pos_local[:, 2]

        # 指令位置: cmd_x/y/z [N, 3] 全局坐标 → 局部坐标
        # Transform command positions
        if all(c in df.columns for c in ["cmd_x", "cmd_y", "cmd_z"]):
            cmd_pos_global = df[["cmd_x", "cmd_y", "cmd_z"]].values
            cmd_pos_local = self.transform_position(cmd_pos_global)
            df_local["cmd_x"] = cmd_pos_local[:, 0]
            df_local["cmd_y"] = cmd_pos_local[:, 1]
            df_local["cmd_z"] = cmd_pos_local[:, 2]

        # --- 速度变换 (Velocity) — 仅旋转, 无平移 ---
        # 观测线速度: obs_linvel_x/y/z [N, 3] 全局速度 → 局部速度
        # Transform observation velocities
        if all(c in df.columns for c in ["obs_linvel_x", "obs_linvel_y", "obs_linvel_z"]):
            vel_global = df[["obs_linvel_x", "obs_linvel_y", "obs_linvel_z"]].values
            vel_local = self.transform_velocity(vel_global)
            df_local["obs_linvel_x"] = vel_local[:, 0]
            df_local["obs_linvel_y"] = vel_local[:, 1]
            df_local["obs_linvel_z"] = vel_local[:, 2]

        # 指令速度: cmd_vx/vy/vz [N, 3] 全局速度 → 局部速度
        # Transform command velocities
        if all(c in df.columns for c in ["cmd_vx", "cmd_vy", "cmd_vz"]):
            cmd_vel_global = df[["cmd_vx", "cmd_vy", "cmd_vz"]].values
            cmd_vel_local = self.transform_velocity(cmd_vel_global)
            df_local["cmd_vx"] = cmd_vel_local[:, 0]
            df_local["cmd_vy"] = cmd_vel_local[:, 1]
            df_local["cmd_vz"] = cmd_vel_local[:, 2]

        # --- 加速度变换 (Acceleration) — 仅旋转, 与速度变换相同 ---
        # 观测线加速度: obs_linacc_x/y/z [N, 3] 全局加速度 → 局部加速度
        # Transform observation accelerations
        if all(c in df.columns for c in ["obs_linacc_x", "obs_linacc_y", "obs_linacc_z"]):
            acc_global = df[["obs_linacc_x", "obs_linacc_y", "obs_linacc_z"]].values
            acc_local = self.transform_acceleration(acc_global)
            df_local["obs_linacc_x"] = acc_local[:, 0]
            df_local["obs_linacc_y"] = acc_local[:, 1]
            df_local["obs_linacc_z"] = acc_local[:, 2]

        # 指令加速度: cmd_ax/ay/az [N, 3] 全局加速度 → 局部加速度
        # Transform command accelerations
        if all(c in df.columns for c in ["cmd_ax", "cmd_ay", "cmd_az"]):
            cmd_acc_global = df[["cmd_ax", "cmd_ay", "cmd_az"]].values
            cmd_acc_local = self.transform_acceleration(cmd_acc_global)
            df_local["cmd_ax"] = cmd_acc_local[:, 0]
            df_local["cmd_ay"] = cmd_acc_local[:, 1]
            df_local["cmd_az"] = cmd_acc_local[:, 2]

        # --- 航向角变换 (Yaw) — 减去原点 yaw 并归一化到 [-π, π] ---
        # Transform yaw angles
        if "obs_yaw" in df.columns:
            # 观测航向角: yaw_local = wrap(yaw_global - yaw_origin)
            df_local["obs_yaw"] = self.transform_yaw(df["obs_yaw"].values)
        if "cmd_yaw" in df.columns:
            # 指令航向角: 同上
            df_local["cmd_yaw"] = self.transform_yaw(df["cmd_yaw"].values)

        return df_local

    def inverse_transform_position(self, pos_local: np.ndarray) -> np.ndarray:
        """
        Transform position from local back to global frame.
        逆位置变换: 局部坐标 → 全局坐标 (正变换的逆操作)。

        正变换: p_local = R @ (p_global - p_origin)
        逆变换: p_global = R⁻¹ @ p_local + p_origin = Rᵀ @ p_local + p_origin

        因为旋转矩阵是正交矩阵, 所以 R⁻¹ = Rᵀ (转置即为逆)。

        逆变换流程 (与正变换顺序相反):
        1. 逆旋转: pos_rotated = Rᵀ @ pos_local   (先旋转回全局方向)
        2. Z 轴保留 (可选): 恢复局部 Z 值
        3. 逆平移: pos_global = pos_rotated + p_origin  (再加回原点偏移)

        # pos_local: [N, 3] 局部坐标 → pos_global: [N, 3] 全局坐标

        Args:
            pos_local: 局部坐标位置数组, 形状 [..., 3] / Local position array of shape [..., 3]

        Returns:
            全局坐标位置数组, 形状不变 / Global position array of same shape
        """
        if self._origin_pos is None:
            raise RuntimeError("Origin not set. Call set_origin() first.")

        # 第一步: 逆旋转 — R⁻¹ = Rᵀ (正交矩阵的逆等于其转置)
        # Inverse rotation
        if self.align_heading:
            # R_inv = R_z(-yaw₀)ᵀ = R_z(yaw₀), 即旋转回原来的航向
            R_inv = self._rotation_matrix.T
            if pos_local.ndim == 1:
                # 单点: Rᵀ @ p, [3, 3] @ [3] = [3]
                pos_rotated = R_inv @ pos_local
            else:
                # 批量: [N, 3] @ (Rᵀ)ᵀ = [N, 3] @ R = [N, 3]
                pos_rotated = pos_local @ R_inv.T
        else:
            pos_rotated = pos_local

        # 第二步 (可选): Z 轴保留 — 如果正变换时保留了世界 Z, 逆变换时也保留局部 Z
        # Handle Z preservation
        if self.preserve_z:
            if pos_rotated.ndim == 1:
                pos_rotated[2] = pos_local[2]
            else:
                pos_rotated[..., 2] = pos_local[..., 2]

        # 第三步: 逆平移 — 加回原点位置偏移
        # Translate back
        pos_global = pos_rotated + self._origin_pos

        return pos_global.astype(np.float32)

    # -----------------------------------------------------------------------
    # 属性访问器 / Properties
    # -----------------------------------------------------------------------

    @property
    def origin_position(self) -> Optional[np.ndarray]:
        """Get the origin position. / 获取原点位置 [x₀, y₀, z₀]。"""
        return self._origin_pos

    @property
    def origin_yaw(self) -> Optional[float]:
        """Get the origin yaw angle. / 获取原点航向角 yaw₀ (弧度)。"""
        return self._origin_yaw

    def __repr__(self) -> str:
        return (f"LocalFrameTransformer(align_heading={self.align_heading}, "
                f"origin_idx={self.origin_idx}, preserve_z={self.preserve_z})")

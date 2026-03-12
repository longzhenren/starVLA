"""
Euler Angle Convention Utilities for UAV-VLA
=============================================

本项目存在两套 euler 顺序约定:

1. **标准 RPY** (Standard): [roll, pitch, yaw]
   - CSV 原始数据 (obs_roll, obs_pitch, obs_yaw)
   - Eval 参考轨迹 (eval_json)
   - 渲染服务器 (euler_order='xyz')
   - scipy Rotation.from_euler('xyz', [roll, pitch, yaw])

2. **模型约定** (Model): [roll, yaw, pitch]
   - JSON meta 训练数据 (trajectory.att / trajectory.euler)
   - V2 Dataloader 输出 (dims 3:6 of 12D PWVA)
   - 已训练模型的输出 (dims 3:6 = [Δroll, Δyaw, Δpitch])
   - stats_delta_10hz.json (att_p01 / att_p99)

数据流:
  CSV [r,p,y] → convert_v6 [r,y,p] → model [Δr,Δy,Δp] → swap → eval [r,p,y]

IMPORTANT: 已训练模型的输出不可更改, 所有转换必须以此为基准。

scipy 约定:
  - 'xyz' (小写) = 外旋 (extrinsic), 本项目统一使用
  - 'XYZ' (大写) = 内旋 (intrinsic), 禁止使用
  - from_quat() 接受 [x,y,z,w], 项目内部存储 [w,x,y,z]
"""

import numpy as np
from typing import Tuple, Union

SCIPY_EULER_ORDER = 'xyz'

# 12D PWVA 向量维度定义
DIM_POS = slice(0, 3)       # [Δx, Δy, Δz]
DIM_ATT = slice(3, 6)       # [Δroll, Δyaw, Δpitch]  ← 模型约定
DIM_VEL = slice(6, 9)       # [vx, vy, vz]
DIM_ACC = slice(9, 12)      # [ax, ay, az]

# 模型 att 维度索引 (在 3D att 向量内)
MODEL_ROLL_IDX = 0   # att[0] = roll
MODEL_YAW_IDX = 1    # att[1] = yaw    ← 注意: 不是 pitch!
MODEL_PITCH_IDX = 2  # att[2] = pitch  ← 注意: 不是 yaw!


def model_att_to_standard_rpy(model_att: np.ndarray) -> np.ndarray:
    """
    模型约定 [roll, yaw, pitch] → 标准 [roll, pitch, yaw]

    Args:
        model_att: shape (..., 3), 模型顺序的欧拉角 [roll, yaw, pitch]

    Returns:
        标准 RPY [roll, pitch, yaw], shape 与输入相同
    """
    out = np.array(model_att, dtype=np.float64)
    out[..., 1], out[..., 2] = model_att[..., 2].copy(), model_att[..., 1].copy()
    return out


def standard_rpy_to_model_att(rpy: np.ndarray) -> np.ndarray:
    """
    标准 [roll, pitch, yaw] → 模型约定 [roll, yaw, pitch]

    Args:
        rpy: shape (..., 3), 标准 RPY [roll, pitch, yaw]

    Returns:
        模型顺序 [roll, yaw, pitch], shape 与输入相同
    """
    out = np.array(rpy, dtype=np.float64)
    out[..., 1], out[..., 2] = rpy[..., 2].copy(), rpy[..., 1].copy()
    return out


def apply_model_delta_to_euler(euler_rpy: np.ndarray, model_delta: np.ndarray) -> np.ndarray:
    """
    将模型输出的 att delta 正确累加到标准 RPY 状态上。

    模型输出 dims[3:6] = [Δroll, Δyaw, Δpitch] (模型约定)
    eval 状态 euler     = [roll, pitch, yaw]     (标准 RPY)

    对应关系:
        euler[0] (roll)  += model_delta[0] (Δroll)
        euler[1] (pitch) += model_delta[2] (Δpitch)  ← 注意索引!
        euler[2] (yaw)   += model_delta[1] (Δyaw)    ← 注意索引!

    Args:
        euler_rpy: [roll, pitch, yaw] 当前状态 (弧度)
        model_delta: [Δroll, Δyaw, Δpitch] 模型输出的 att 增量

    Returns:
        更新后的 [roll, pitch, yaw], 归一化到 [-π, π]
    """
    new_euler = np.array(euler_rpy, dtype=np.float64)
    new_euler[0] += model_delta[0]  # roll  += Δroll
    new_euler[1] += model_delta[2]  # pitch += Δpitch (模型第 2 维)
    new_euler[2] += model_delta[1]  # yaw   += Δyaw   (模型第 1 维)
    new_euler = wrap_angles(new_euler)
    return new_euler


def wrap_angles(angles: np.ndarray) -> np.ndarray:
    """将角度归一化到 [-π, π]"""
    return (angles + np.pi) % (2 * np.pi) - np.pi


def euler_to_quat_wxyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """
    标准 RPY 欧拉角 → 四元数 [w, x, y, z] (项目内部格式)

    使用 scipy 内旋 'xyz' 约定。
    """
    from scipy.spatial.transform import Rotation
    rot = Rotation.from_euler(SCIPY_EULER_ORDER, [roll, pitch, yaw])
    q = rot.as_quat()  # scipy 返回 [x, y, z, w]
    return np.array([q[3], q[0], q[1], q[2]])


def quat_wxyz_to_euler(w: float, x: float, y: float, z: float) -> np.ndarray:
    """
    四元数 [w, x, y, z] → 标准 RPY 欧拉角 [roll, pitch, yaw]

    使用 scipy 内旋 'xyz' 约定。
    """
    from scipy.spatial.transform import Rotation
    rot = Rotation.from_quat([x, y, z, w])  # scipy 需要 [x, y, z, w]
    return rot.as_euler(SCIPY_EULER_ORDER, degrees=False)


def quat_wxyz_to_scipy(quat_wxyz: np.ndarray) -> np.ndarray:
    """[w, x, y, z] → [x, y, z, w] (scipy 格式)"""
    return np.array([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]])


def quat_scipy_to_wxyz(quat_xyzw: np.ndarray) -> np.ndarray:
    """[x, y, z, w] → [w, x, y, z] (项目内部格式)"""
    return np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]])


def euler_to_camera_quat_v6(
    roll: float, pitch: float, yaw: float,
    mount_rotation: Tuple[float, float, float] = (0.0, 0.0, 180.0),
    camera_offset: Tuple[float, float, float] = (0.15, 0.0, -0.1),
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Eval 端 [roll, pitch, yaw](弧度) → V6 兼容的 Isaac Sim 相机位姿。

    包含 0205_fix 坐标系翻转: [w, -x, y, -z]
    包含相机安装旋转 (默认 [0, 0, 180°])

    Returns:
        (camera_position_offset, camera_quat_wxyz)
    """
    from scipy.spatial.transform import Rotation

    body_rot = Rotation.from_euler(SCIPY_EULER_ORDER, [roll, pitch, yaw])
    q = body_rot.as_quat()  # [x, y, z, w]

    flipped = Rotation.from_quat([-q[0], q[1], -q[2], q[3]])

    mount_rot = Rotation.from_euler(SCIPY_EULER_ORDER, mount_rotation, degrees=True)
    cam_rot = flipped * mount_rot

    cam_offset = flipped.apply(np.array(camera_offset))
    cam_q = cam_rot.as_quat()  # [x, y, z, w]
    return cam_offset, quat_scipy_to_wxyz(cam_q)

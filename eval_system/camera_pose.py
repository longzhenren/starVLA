"""
eval_system/camera_pose.py — 统一相机位姿计算
================================================================

将数据坐标系中的机体位姿 (position + quaternion/euler) 转换为
Isaac Sim 中的相机世界位姿。

支持多种数据约定 (preset), 也可通过参数逐项覆盖。

坐标系背景:
  - 原始数据 (collected_012915, collected_0205):
      PX4 SITL 输出, Y 方向与 Isaac Sim 相反
  - fix 数据 (collected_full_0205_fix):
      已做 pos_y 取反 + yaw +180° 处理
  - Isaac Sim:
      Z-up 右手坐标系; camera.set_world_pose(pos, quat_xyzw)

变换流程 (以 '0205_fix' 预设为例):
  1. 位置 Y 不取反 (fix 已完成)
  2. 撤销 fix 添加的 180° yaw
  3. 四元数 Y 分量取反 (Y 轴反射 → Isaac Sim 坐标系)
  4. 在 Isaac Sim 坐标系下应用相机偏移和安装旋转
"""

import numpy as np
from scipy.spatial.transform import Rotation


# ─── 已知数据约定预设 ────────────────────────────────────────
DATA_PRESETS = {
    'original': {
        'description': '原始 PX4 数据 (collected_012915, collected_0205)',
        'negate_pos_y': True,
        'negate_quat_y': True,
        'undo_yaw_180': False,
    },
    '0205_fix': {
        'description': '预处理数据 (collected_full_0205_fix): Y 已取反, yaw 已 +180°',
        'negate_pos_y': False,
        'negate_quat_y': True,
        'undo_yaw_180': True,
    },
    'isaacsim_native': {
        'description': 'Isaac Sim 原生坐标, 无需额外变换',
        'negate_pos_y': False,
        'negate_quat_y': False,
        'undo_yaw_180': False,
    },
}


# ─── 默认相机安装参数 ────────────────────────────────────────
DEFAULT_CAMERA_OFFSET = np.array([0.3, 0.0, 0.0])
DEFAULT_CAMERA_ROTATION_DEG = np.array([0.0, 0.0, 180.0])


def compute_camera_pose(
    body_pos,
    body_quat_wxyz,
    camera_offset=None,
    camera_rotation_deg=None,
    preset='0205_fix',
    negate_pos_y=None,
    negate_quat_y=None,
    undo_yaw_180=None,
):
    """从机体四元数位姿计算相机世界位姿。

    Args:
        body_pos: [x, y, z] 机体在数据坐标系中的位置
        body_quat_wxyz: [w, x, y, z] 机体姿态四元数
        camera_offset: [dx, dy, dz] 机体坐标系下的相机偏移
        camera_rotation_deg: [rx, ry, rz] 机体坐标系下的相机旋转 (intrinsic xyz, degrees)
        preset: 数据约定预设名称
        negate_pos_y/negate_quat_y/undo_yaw_180: 显式覆盖预设参数

    Returns:
        (camera_position, camera_quat_wxyz)
        camera_quat_wxyz: [w, x, y, z] 格式, 需转为 [x,y,z,w] 传入 set_world_pose
    """
    if camera_offset is None:
        camera_offset = DEFAULT_CAMERA_OFFSET
    if camera_rotation_deg is None:
        camera_rotation_deg = DEFAULT_CAMERA_ROTATION_DEG

    cfg = DATA_PRESETS.get(preset, DATA_PRESETS['0205_fix']).copy()
    if negate_pos_y is not None:
        cfg['negate_pos_y'] = negate_pos_y
    if negate_quat_y is not None:
        cfg['negate_quat_y'] = negate_quat_y
    if undo_yaw_180 is not None:
        cfg['undo_yaw_180'] = undo_yaw_180

    pos = np.array(body_pos, dtype=np.float64)
    w, x, y, z = (float(v) for v in body_quat_wxyz)

    if cfg['negate_pos_y']:
        pos[1] = -pos[1]

    r = Rotation.from_quat([x, y, z, w])

    if cfg['undo_yaw_180']:
        r = r * Rotation.from_euler('z', -180, degrees=True)

    if cfg['negate_quat_y']:
        q = r.as_quat()  # [x, y, z, w]
        r = Rotation.from_quat([q[0], -q[1], q[2], q[3]])

    cam_local_rot = Rotation.from_euler('xyz', np.asarray(camera_rotation_deg, dtype=np.float64), degrees=True)
    camera_pos = pos + r.apply(np.asarray(camera_offset, dtype=np.float64))
    camera_rot = r * cam_local_rot
    cam_q = camera_rot.as_quat()  # [x, y, z, w]
    cam_quat_wxyz = np.array([cam_q[3], cam_q[0], cam_q[1], cam_q[2]])
    return camera_pos, cam_quat_wxyz


def compute_camera_pose_from_euler(
    body_pos,
    body_euler_rad,
    euler_order='xyz',
    camera_offset=None,
    camera_rotation_deg=None,
    preset='0205_fix',
    negate_pos_y=None,
    negate_quat_y=None,
    undo_yaw_180=None,
):
    """从机体 euler 角位姿计算相机世界位姿。

    适用于 eval 服务器：接收 euler 而非四元数。

    Args:
        body_pos: [x, y, z]
        body_euler_rad: euler 角 (弧度), 顺序由 euler_order 指定
        euler_order: scipy 格式 ('xyz', 'ZYX', etc.)
        其余参数同 compute_camera_pose
    """
    r = Rotation.from_euler(euler_order.lower(), np.asarray(body_euler_rad, dtype=np.float64))
    q_xyzw = r.as_quat()
    body_quat_wxyz = [q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]]
    return compute_camera_pose(
        body_pos, body_quat_wxyz,
        camera_offset=camera_offset,
        camera_rotation_deg=camera_rotation_deg,
        preset=preset,
        negate_pos_y=negate_pos_y,
        negate_quat_y=negate_quat_y,
        undo_yaw_180=undo_yaw_180,
    )


def wxyz_to_xyzw(quat_wxyz):
    """[w, x, y, z] → [x, y, z, w] (Isaac Sim set_world_pose 格式)"""
    return np.array([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]])


def xyzw_to_wxyz(quat_xyzw):
    """[x, y, z, w] → [w, x, y, z]"""
    return np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]])

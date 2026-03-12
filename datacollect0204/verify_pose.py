#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
验证新旧数据集的位姿处理结果
"""

import csv
import numpy as np
from scipy.spatial.transform import Rotation

def read_first_pose(csv_path):
    """读取CSV文件的第一行位姿数据"""
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        row = next(reader)
        return {
            'pos': [float(row['obs_pos_x']), float(row['obs_pos_y']), float(row['obs_pos_z'])],
            'att': [float(row['obs_att_w']), float(row['obs_att_x']),
                    float(row['obs_att_y']), float(row['obs_att_z'])]
        }

def compute_camera_pose_old(body_position, body_attitude, camera_offset, camera_rotation):
    """旧数据集的处理方式 (flip_y=True)"""
    body_position = np.array(body_position)
    body_attitude = np.array(body_attitude)

    # flip_y处理
    body_position = np.array([body_position[0], -body_position[1], body_position[2]])
    body_attitude = np.array([body_attitude[0], body_attitude[1], -body_attitude[2], body_attitude[3]])
    body_attitude = body_attitude / np.linalg.norm(body_attitude)

    # 计算相机位姿
    body_rot = Rotation.from_quat([
        body_attitude[1], body_attitude[2], body_attitude[3], body_attitude[0]
    ])
    cam_local_rot = Rotation.from_euler('xyz', camera_rotation, degrees=True)
    camera_position = body_position + body_rot.apply(camera_offset)
    camera_rot = body_rot * cam_local_rot
    cam_quat_xyzw = camera_rot.as_quat()
    camera_quaternion = np.array([cam_quat_xyzw[3], cam_quat_xyzw[0], cam_quat_xyzw[1], cam_quat_xyzw[2]])

    return camera_position, camera_quaternion

def compute_camera_pose_new(body_position, body_attitude, camera_offset, camera_rotation):
    """新数据集的处理方式 (flip_y=False) - 需要找到正确的处理"""
    body_position = np.array(body_position)
    body_attitude = np.array(body_attitude)

    # 新数据集：Y坐标已翻转，att_w和att_y符号相反
    # 尝试翻转att_w和att_y使其与旧数据集处理后一致
    body_attitude = np.array([-body_attitude[0], body_attitude[1], -body_attitude[2], body_attitude[3]])
    body_attitude = body_attitude / np.linalg.norm(body_attitude)

    # 计算相机位姿
    body_rot = Rotation.from_quat([
        body_attitude[1], body_attitude[2], body_attitude[3], body_attitude[0]
    ])
    cam_local_rot = Rotation.from_euler('xyz', camera_rotation, degrees=True)
    camera_position = body_position + body_rot.apply(camera_offset)
    camera_rot = body_rot * cam_local_rot
    cam_quat_xyzw = camera_rot.as_quat()
    camera_quaternion = np.array([cam_quat_xyzw[3], cam_quat_xyzw[0], cam_quat_xyzw[1], cam_quat_xyzw[2]])

    return camera_position, camera_quaternion

def main():
    # 读取数据
    old_csv = r'C:\Users\Amur\collected_012915\object\2025-03-14_21-21-25_log\data.csv'
    new_csv = r'C:\Users\Amur\collected_full_0205_fix\object\2025-03-14_21-21-25_log\data.csv'

    old_pose = read_first_pose(old_csv)
    new_pose = read_first_pose(new_csv)

    print("=" * 60)
    print("原始数据对比")
    print("=" * 60)
    print(f"旧数据集 pos: {old_pose['pos']}")
    print(f"新数据集 pos: {new_pose['pos']}")
    print(f"旧数据集 att: {old_pose['att']}")
    print(f"新数据集 att: {new_pose['att']}")

    # 相机参数
    camera_offset = np.array([0.3, 0.0, 0.0])
    camera_rotation = np.array([0.0, 0.0, 180.0])

    print()
    print("=" * 60)
    print("处理后对比")
    print("=" * 60)

    # 旧数据集处理
    old_cam_pos, old_cam_quat = compute_camera_pose_old(
        old_pose['pos'], old_pose['att'], camera_offset, camera_rotation
    )
    print(f"旧数据集处理后 cam_pos: {old_cam_pos}")
    print(f"旧数据集处理后 cam_quat: {old_cam_quat}")

    # 新数据集处理
    new_cam_pos, new_cam_quat = compute_camera_pose_new(
        new_pose['pos'], new_pose['att'], camera_offset, camera_rotation
    )
    print(f"新数据集处理后 cam_pos: {new_cam_pos}")
    print(f"新数据集处理后 cam_quat: {new_cam_quat}")

    # 计算差异
    print()
    print("=" * 60)
    print("差异分析")
    print("=" * 60)
    pos_diff = np.linalg.norm(old_cam_pos - new_cam_pos)
    quat_diff = np.linalg.norm(old_cam_quat - new_cam_quat)
    quat_diff_neg = np.linalg.norm(old_cam_quat + new_cam_quat)  # q和-q表示相同旋转

    print(f"位置差异: {pos_diff:.6f}")
    print(f"四元数差异: {quat_diff:.6f}")
    print(f"四元数差异(考虑符号): {min(quat_diff, quat_diff_neg):.6f}")

    if pos_diff < 0.001 and min(quat_diff, quat_diff_neg) < 0.001:
        print("\n✓ 处理结果一致!")
    else:
        print("\n✗ 处理结果不一致，需要调整")

if __name__ == "__main__":
    main()

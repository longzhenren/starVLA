#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
空文件重采集脚本
=============================================================================
功能：
1. scan 模式：扫描采集输出目录中的空文件（<1.5KB），生成重采集CSV和映射文件
2. distribute 模式：将重采集的图像分发到原位置，替换空文件

使用方法：
# 步骤1: 扫描空文件，生成重采集CSV
python recollect_empty.py scan --source-base "E:\collected_020316" --workspace "E:\recollect_workspace"

# 步骤2: 使用V5脚本重新采集
# python batch_collector_v5.py --collected-dir "E:\recollect_workspace" --output-base "E:\recollect_output" ...

# 步骤3: 分发重采集的图像
python recollect_empty.py distribute --workspace "E:\recollect_workspace" --recollect-output "E:\recollect_output" --source-base "E:\collected_020316"
"""

import os
import sys
import argparse
import shutil
import csv
import json
from pathlib import Path
from datetime import datetime
from collections import defaultdict

def log(message: str):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}", flush=True)


def scan_empty_files(source_base: Path, min_size_kb: float = 1.5):
    """
    扫描采集输出目录中的空文件

    Args:
        source_base: 采集输出的基础目录
        min_size_kb: 文件大小阈值（KB），小于此值视为空文件

    Returns:
        dict: {traj_name: [(index, filename, file_type), ...]}
    """
    empty_files = defaultdict(list)
    min_size_bytes = min_size_kb * 1024

    for traj_dir in source_base.iterdir():
        if not traj_dir.is_dir():
            continue

        offline_dir = traj_dir / "offline_images"
        if not offline_dir.exists():
            continue

        traj_name = traj_dir.name

        # 扫描RGB图像
        images_dir = offline_dir / "images"
        if images_dir.exists():
            for img_file in images_dir.glob("*.png"):
                if img_file.stat().st_size < min_size_bytes:
                    # 从文件名提取索引 (000123.png -> 123)
                    try:
                        index = int(img_file.stem)
                        empty_files[traj_name].append((index, img_file.name, "rgb"))
                    except ValueError:
                        continue

        # 扫描深度图像
        depths_dir = offline_dir / "depths"
        if depths_dir.exists():
            for depth_file in depths_dir.glob("*.png"):
                if depth_file.stat().st_size < min_size_bytes:
                    try:
                        index = int(depth_file.stem)
                        # 检查是否已经在列表中（RGB已经标记）
                        existing_indices = [item[0] for item in empty_files[traj_name] if item[2] == "rgb"]
                        if index not in existing_indices:
                            empty_files[traj_name].append((index, depth_file.name, "depth_only"))
                    except ValueError:
                        continue

    return empty_files


def collect_poses_from_metadata(source_base: Path, traj_name: str, indices: list):
    """
    从 collection_metadata.csv 中收集指定索引的姿态信息

    Args:
        source_base: 采集输出的基础目录
        traj_name: 轨迹名称
        indices: 需要收集的索引列表

    Returns:
        list: 姿态信息列表
    """
    metadata_file = source_base / traj_name / "offline_images" / "collection_metadata.csv"
    if not metadata_file.exists():
        return []

    poses = []
    indices_set = set(indices)

    with open(metadata_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            index = int(row.get('index', -1))
            if index in indices_set:
                # 从相机姿态反推机体姿态（这里直接使用相机姿态，因为V5会重新计算）
                # 实际上我们需要原始的机体姿态，所以需要从原始CSV获取
                poses.append({
                    'index': index,
                    'step_idx': int(row.get('step_idx', index)),
                    'cam_pos_x': float(row.get('cam_pos_x', 0)),
                    'cam_pos_y': float(row.get('cam_pos_y', 0)),
                    'cam_pos_z': float(row.get('cam_pos_z', 0)),
                    'cam_quat_w': float(row.get('cam_quat_w', 1)),
                    'cam_quat_x': float(row.get('cam_quat_x', 0)),
                    'cam_quat_y': float(row.get('cam_quat_y', 0)),
                    'cam_quat_z': float(row.get('cam_quat_z', 0)),
                    'timestamp': float(row.get('timestamp', 0)),
                })

    return poses


def collect_poses_from_original_csv(csv_base: Path, traj_name: str, indices: list):
    """
    从原始 data.csv 中收集指定索引的姿态信息

    Args:
        csv_base: 原始CSV的基础目录
        traj_name: 轨迹名称
        indices: 需要收集的索引列表（对应CSV中的行号，从0开始）

    Returns:
        list: 姿态信息列表
    """
    # 尝试多个可能的CSV路径
    possible_paths = [
        csv_base / traj_name / "data.csv",
        csv_base / traj_name / "data_no_image.csv",
    ]

    csv_file = None
    for path in possible_paths:
        if path.exists():
            csv_file = path
            break

    if csv_file is None:
        return []

    poses = []
    indices_set = set(indices)

    with open(csv_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if i in indices_set:
                poses.append({
                    'original_index': i,
                    'step_idx': int(row.get('step_idx', i)),
                    'obs_pos_x': float(row.get('obs_pos_x', 0)),
                    'obs_pos_y': float(row.get('obs_pos_y', 0)),
                    'obs_pos_z': float(row.get('obs_pos_z', 0)),
                    'obs_att_w': float(row.get('obs_att_w', 1)),
                    'obs_att_x': float(row.get('obs_att_x', 0)),
                    'obs_att_y': float(row.get('obs_att_y', 0)),
                    'obs_att_z': float(row.get('obs_att_z', 0)),
                    'sim_time': float(row.get('sim_time', 0)),
                })

    return poses


def cmd_scan(args):
    """scan 命令：扫描空文件，生成重采集CSV和映射文件"""
    source_base = Path(args.source_base).resolve()
    csv_base = Path(args.csv_base).resolve() if args.csv_base else None
    workspace = Path(args.workspace).resolve()
    min_size_kb = args.min_size

    if not source_base.exists():
        log(f"[ERROR] 采集输出目录不存在: {source_base}")
        return 1

    log("=" * 60)
    log("扫描空文件")
    log("=" * 60)
    log(f"采集输出目录: {source_base}")
    log(f"原始CSV目录: {csv_base}")
    log(f"工作目录: {workspace}")
    log(f"文件大小阈值: {min_size_kb} KB")
    log("=" * 60)

    # 扫描空文件
    log("正在扫描空文件...")
    empty_files = scan_empty_files(source_base, min_size_kb)

    total_empty = sum(len(files) for files in empty_files.values())
    log(f"找到 {total_empty} 个空文件，分布在 {len(empty_files)} 个轨迹中")

    if total_empty == 0:
        log("没有空文件需要重采集")
        return 0

    # 创建工作目录
    workspace.mkdir(parents=True, exist_ok=True)

    # 收集姿态信息并生成重采集CSV
    recollect_log_dir = workspace / "recollect_log"
    recollect_log_dir.mkdir(parents=True, exist_ok=True)

    all_poses = []
    mapping = []  # 记录新索引到原始位置的映射

    new_index = 0
    for traj_name, files in sorted(empty_files.items()):
        indices = sorted(set(item[0] for item in files))
        log(f"  {traj_name}: {len(indices)} 个空帧")

        # 从原始CSV收集姿态
        if csv_base:
            poses = collect_poses_from_original_csv(csv_base, traj_name, indices)
        else:
            # 如果没有指定原始CSV目录，尝试从source_base的父目录查找
            # 假设结构是 source_base = E:\collected_020316, csv_base = C:\...\collected_012915\2
            poses = []

        if not poses:
            log(f"    [警告] 无法获取姿态信息，跳过")
            continue

        for pose in poses:
            # 添加到总列表
            all_poses.append(pose)

            # 记录映射关系
            mapping.append({
                'new_index': new_index,
                'traj_name': traj_name,
                'original_index': pose['original_index'],
                'original_filename': f"{pose['original_index']:06d}.png",
            })
            new_index += 1

    if not all_poses:
        log("[ERROR] 没有收集到任何姿态信息")
        return 1

    # 写入重采集CSV（供V5脚本使用）
    recollect_csv = recollect_log_dir / "data.csv"
    fieldnames = ['step_idx', 'obs_pos_x', 'obs_pos_y', 'obs_pos_z',
                  'obs_att_w', 'obs_att_x', 'obs_att_y', 'obs_att_z', 'sim_time']

    with open(recollect_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i, pose in enumerate(all_poses):
            row = {
                'step_idx': i,  # 使用新索引作为step_idx
                'obs_pos_x': pose['obs_pos_x'],
                'obs_pos_y': pose['obs_pos_y'],
                'obs_pos_z': pose['obs_pos_z'],
                'obs_att_w': pose['obs_att_w'],
                'obs_att_x': pose['obs_att_x'],
                'obs_att_y': pose['obs_att_y'],
                'obs_att_z': pose['obs_att_z'],
                'sim_time': pose['sim_time'],
            }
            writer.writerow(row)

    log(f"已生成重采集CSV: {recollect_csv}")
    log(f"  总帧数: {len(all_poses)}")

    # 写入映射文件
    mapping_file = workspace / "recollect_mapping.json"
    with open(mapping_file, 'w', encoding='utf-8') as f:
        json.dump({
            'source_base': str(source_base),
            'csv_base': str(csv_base) if csv_base else None,
            'total_frames': len(all_poses),
            'mapping': mapping,
        }, f, indent=2, ensure_ascii=False)

    log(f"已生成映射文件: {mapping_file}")

    log("=" * 60)
    log("扫描完成")
    log(f"下一步: 使用V5脚本重新采集")
    log(f"  python batch_collector_v5.py --collected-dir \"{workspace}\" --output-base \"<输出目录>\" --depth --num-cameras 12")
    log("=" * 60)

    return 0


def cmd_distribute(args):
    """distribute 命令：分发重采集的图像"""
    workspace = Path(args.workspace).resolve()
    recollect_output = Path(args.recollect_output).resolve()
    source_base = Path(args.source_base).resolve() if args.source_base else None

    mapping_file = workspace / "recollect_mapping.json"
    if not mapping_file.exists():
        log(f"[ERROR] 映射文件不存在: {mapping_file}")
        return 1

    # 读取映射文件
    with open(mapping_file, 'r', encoding='utf-8') as f:
        mapping_data = json.load(f)

    if source_base is None:
        source_base = Path(mapping_data['source_base'])

    log("=" * 60)
    log("分发重采集的图像")
    log("=" * 60)
    log(f"工作目录: {workspace}")
    log(f"重采集输出: {recollect_output}")
    log(f"目标目录: {source_base}")
    log(f"总帧数: {mapping_data['total_frames']}")
    log("=" * 60)

    # 查找重采集输出目录（支持两种路径格式）
    recollect_images_dir = recollect_output / "recollect_log" / "offline_images" / "images"
    recollect_depths_dir = recollect_output / "recollect_log" / "offline_images" / "depths"

    # 如果标准路径不存在，尝试直接路径
    if not recollect_images_dir.exists():
        recollect_images_dir = recollect_output / "offline_images" / "images"
        recollect_depths_dir = recollect_output / "offline_images" / "depths"

    if not recollect_images_dir.exists():
        log(f"[ERROR] 重采集图像目录不存在: {recollect_images_dir}")
        return 1

    log(f"重采集图像目录: {recollect_images_dir}")

    # 分发图像（二次校验：只替换原文件<1.5KB的文件）
    min_size_bytes = 1.5 * 1024  # 1.5KB
    rgb_success = 0
    rgb_skipped = 0
    rgb_failed = 0
    depth_success = 0
    depth_skipped = 0
    depth_failed = 0

    for item in mapping_data['mapping']:
        new_index = item['new_index']
        traj_name = item['traj_name']
        original_filename = item['original_filename']

        # 源文件（重采集输出）
        src_rgb = recollect_images_dir / f"{new_index:06d}.png"
        src_depth = recollect_depths_dir / f"{new_index:06d}.png"

        # 目标文件（原采集目录）
        dst_rgb = source_base / traj_name / "offline_images" / "images" / original_filename
        dst_depth = source_base / traj_name / "offline_images" / "depths" / original_filename

        # RGB 二次校验并复制
        if dst_rgb.exists() and dst_rgb.stat().st_size >= min_size_bytes:
            rgb_skipped += 1
        elif src_rgb.exists():
            try:
                shutil.copy2(src_rgb, dst_rgb)
                rgb_success += 1
            except Exception as e:
                log(f"  [RGB失败] {traj_name}/{original_filename}: {e}")
                rgb_failed += 1
        else:
            rgb_failed += 1

        # Depth 二次校验并复制
        if dst_depth.exists() and dst_depth.stat().st_size >= min_size_bytes:
            depth_skipped += 1
        elif src_depth.exists() and dst_depth.parent.exists():
            try:
                shutil.copy2(src_depth, dst_depth)
                depth_success += 1
            except Exception as e:
                log(f"  [Depth失败] {traj_name}/{original_filename}: {e}")
                depth_failed += 1
        else:
            depth_failed += 1

    log("=" * 60)
    log("分发完成")
    log(f"RGB - 成功: {rgb_success}, 跳过(>=1.5KB): {rgb_skipped}, 失败: {rgb_failed}")
    log(f"Depth - 成功: {depth_success}, 跳过(>=1.5KB): {depth_skipped}, 失败: {depth_failed}")
    log("=" * 60)

    return 0


def main():
    parser = argparse.ArgumentParser(description="空文件重采集脚本")
    subparsers = parser.add_subparsers(dest='command', help='子命令')

    # scan 子命令
    scan_parser = subparsers.add_parser('scan', help='扫描空文件，生成重采集CSV')
    scan_parser.add_argument("--source-base", type=str, required=True,
                             help="采集输出的基础目录 (例如 E:\\collected_020316)")
    scan_parser.add_argument("--csv-base", type=str, default=None,
                             help="原始CSV的基础目录 (例如 C:\\Users\\Amur\\collected_012915\\2)")
    scan_parser.add_argument("--workspace", type=str, required=True,
                             help="工作目录，用于存放重采集CSV和映射文件")
    scan_parser.add_argument("--min-size", type=float, default=1.5,
                             help="文件大小阈值（KB），小于此值视为空文件，默认1.5KB")

    # distribute 子命令
    dist_parser = subparsers.add_parser('distribute', help='分发重采集的图像')
    dist_parser.add_argument("--workspace", type=str, required=True,
                             help="工作目录（包含 recollect_mapping.json）")
    dist_parser.add_argument("--recollect-output", type=str, required=True,
                             help="V5重采集的输出目录")
    dist_parser.add_argument("--source-base", type=str, default=None,
                             help="目标目录（原采集输出目录），默认从映射文件读取")

    args = parser.parse_args()

    if args.command == 'scan':
        return cmd_scan(args)
    elif args.command == 'distribute':
        return cmd_distribute(args)
    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())

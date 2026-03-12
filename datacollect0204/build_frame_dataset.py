#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
构建帧级别的轨迹数据集
每一帧作为一个样本，直接上传parquet格式到HF Hub

euler 约定: 所有 euler 字段 (first_frame/trajectory/delta) 顺序均为
[roll, yaw, pitch]，与 V2 Dataloader 和训练数据一致。
源数据由 convert_v6_data.py 产出（已在 CSV→JSON 阶段交换 pitch/yaw）。
"""

import os
import sys
import json
import argparse
from pathlib import Path
from PIL import Image as PILImage
from datasets import Dataset, Features, Image, Value
from typing import Generator, Dict, Any
from datetime import datetime

def log(message: str):
    """打印日志"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}", flush=True)

def generate_frame_samples(source_dir: Path, trajectory_names: list = None, max_trajectories: int = 0) -> Generator[Dict[str, Any], None, None]:
    """
    生成器函数：逐帧yield样本

    Args:
        source_dir: 源数据目录
        trajectory_names: 轨迹名称列表（如果提供，则只处理这些轨迹）
        max_trajectories: 最大轨迹数量（0表示全部，用于测试）

    Yields:
        帧样本字典，包含：
        - task_id: 轨迹名称 (String)
        - frame_idx: 帧索引 (int32)
        - rgb_image: RGB图像
        - depth_image: 深度图像
        - json: JSON字符串，包含该帧的元数据
    """
    # 获取轨迹目录列表
    if trajectory_names is not None:
        trajectory_dirs = [source_dir / name for name in trajectory_names if (source_dir / name).is_dir()]
        total_trajs = len(trajectory_dirs)
        log(f"从配置文件加载 {total_trajs} 个轨迹")
    else:
        trajectory_dirs = sorted([d for d in source_dir.iterdir() if d.is_dir()])
        total_trajs = len(trajectory_dirs)
        log(f"找到 {total_trajs} 个轨迹目录")

    # 测试模式：限制数量
    if max_trajectories > 0:
        trajectory_dirs = trajectory_dirs[:max_trajectories]
        total_trajs = len(trajectory_dirs)
        log(f"测试模式：只处理前 {total_trajs} 个轨迹")

    total_frames = 0

    for traj_idx, traj_dir in enumerate(trajectory_dirs, 1):
        traj_name = traj_dir.name

        # 读取JSON文件
        json_file = traj_dir / f"{traj_name}.json"
        if not json_file.exists():
            log(f"[{traj_idx}/{total_trajs}] 跳过 {traj_name}: JSON文件不存在")
            continue

        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                traj_data = json.load(f)
        except Exception as e:
            log(f"[{traj_idx}/{total_trajs}] 跳过 {traj_name}: 读取JSON失败 - {e}")
            continue

        # 检查必需字段
        required_fields = ['first_frame', 'trajectory', 'delta']
        if not all(field in traj_data for field in required_fields):
            log(f"[{traj_idx}/{total_trajs}] 跳过 {traj_name}: 缺少必需字段")
            continue

        # 获取图像和深度图文件列表
        images_dir = traj_dir / "offline_images" / "images"
        depths_dir = traj_dir / "offline_images" / "depths"

        if not images_dir.exists():
            log(f"[{traj_idx}/{total_trajs}] 跳过 {traj_name}: 图像目录不存在")
            continue

        image_files = sorted(images_dir.glob("*.png"))
        depth_files = sorted(depths_dir.glob("*.png")) if depths_dir.exists() else []

        if len(image_files) == 0:
            log(f"[{traj_idx}/{total_trajs}] 跳过 {traj_name}: 没有图像")
            continue

        # 提取轨迹数据
        first_frame = traj_data['first_frame']
        trajectory = traj_data['trajectory']
        delta = traj_data['delta']

        # 获取时间戳列表
        timestamps = trajectory.get('timestamps', [])

        # 逐帧生成样本
        num_frames = len(image_files)
        log(f"[{traj_idx}/{total_trajs}] 处理 {traj_name}: {num_frames} 帧")

        for frame_idx in range(num_frames):
            # 加载RGB图像
            try:
                with PILImage.open(image_files[frame_idx]) as img:
                    if img.mode != 'RGB':
                        img = img.convert('RGB')
                    rgb_image = img.copy()
            except Exception as e:
                log(f"  警告: 加载图像失败 frame {frame_idx} - {e}")
                continue

            # 加载深度图
            depth_image = None
            if frame_idx < len(depth_files):
                try:
                    with PILImage.open(depth_files[frame_idx]) as depth:
                        if depth.mode != 'RGB':
                            depth = depth.convert('RGB')
                        depth_image = depth.copy()
                except Exception as e:
                    log(f"  警告: 加载深度图失败 frame {frame_idx} - {e}")

            # 构建该帧的元数据JSON
            frame_metadata = {
                'trajectory_name': traj_name,
                'instruction': traj_data.get('instruction', ''),
                'instruction_unified': traj_data.get('instruction_unified', ''),
                'target_description': traj_data.get('target_description', ''),
                'timestamp': timestamps[frame_idx] if frame_idx < len(timestamps) else 0.0,
            }

            # 添加first_frame数据（所有帧共享）
            frame_metadata['first_frame'] = {
                'time': first_frame.get('time', 0.0),
                'pos': first_frame.get('pos', [0.0, 0.0, 0.0]),
                'att': first_frame.get('att', [1.0, 0.0, 0.0, 0.0]),
                'euler': first_frame.get('euler', [0.0, 0.0, 0.0]),
                'linvel': first_frame.get('linvel', [0.0, 0.0, 0.0]),
                'angvel': first_frame.get('angvel', [0.0, 0.0, 0.0]),
                'linacc': first_frame.get('linacc', [0.0, 0.0, 0.0]),
            }

            # 添加该帧的轨迹数据（相对于first_frame）
            if frame_idx < len(trajectory.get('obs_pos', [])):
                frame_metadata['trajectory'] = {
                    'pos': trajectory['obs_pos'][frame_idx] if 'obs_pos' in trajectory else [0.0, 0.0, 0.0],
                    'att': trajectory['obs_att'][frame_idx] if 'obs_att' in trajectory else [1.0, 0.0, 0.0, 0.0],
                    'euler': trajectory['obs_euler'][frame_idx] if 'obs_euler' in trajectory else [0.0, 0.0, 0.0],
                    'linvel': trajectory['obs_linvel'][frame_idx] if 'obs_linvel' in trajectory else [0.0, 0.0, 0.0],
                    'angvel': trajectory['obs_angvel'][frame_idx] if 'obs_angvel' in trajectory else [0.0, 0.0, 0.0],
                    'linacc': trajectory['obs_linacc'][frame_idx] if 'obs_linacc' in trajectory else [0.0, 0.0, 0.0],
                }

            # 添加该帧的delta数据（相对于previous frame）
            if frame_idx < len(delta.get('obs_pos', [])):
                frame_metadata['delta'] = {
                    'pos': delta['obs_pos'][frame_idx] if 'obs_pos' in delta else [0.0, 0.0, 0.0],
                    'att': delta['obs_att'][frame_idx] if 'obs_att' in delta else [1.0, 0.0, 0.0, 0.0],
                    'euler': delta['obs_euler'][frame_idx] if 'obs_euler' in delta else [0.0, 0.0, 0.0],
                    'linvel': delta['obs_linvel'][frame_idx] if 'obs_linvel' in delta else [0.0, 0.0, 0.0],
                    'angvel': delta['obs_angvel'][frame_idx] if 'obs_angvel' in delta else [0.0, 0.0, 0.0],
                    'linacc': delta['obs_linacc'][frame_idx] if 'obs_linacc' in delta else [0.0, 0.0, 0.0],
                }

            # 构建样本
            sample = {
                'task_id': traj_name,
                'frame_idx': frame_idx,
                'rgb_image': rgb_image,
                'depth_image': depth_image,
                'json': json.dumps(frame_metadata, ensure_ascii=False),
            }

            total_frames += 1
            yield sample

        if (traj_idx % 100 == 0) or (traj_idx == total_trajs):
            log(f"进度: {traj_idx}/{total_trajs} 轨迹, {total_frames} 帧")

    log(f"完成: 总共 {total_trajs} 个轨迹, {total_frames} 帧")

def build_and_upload_dataset(source_dir: str, repo_id: str, shard_config: str = None,
                             cache_dir: str = None, private: bool = False, max_trajectories: int = 0):
    """
    构建数据集并直接上传到HF Hub

    Args:
        source_dir: 源数据目录
        repo_id: HF Hub仓库ID (例如: "username/dataset-name")
        shard_config: 分片配置文件路径（可选，如果提供则只处理配置中的轨迹）
        cache_dir: 自定义缓存目录
        private: 是否创建私有数据集
        max_trajectories: 最大轨迹数量（0表示全部，用于测试）
    """
    source_path = Path(source_dir)

    if not source_path.exists():
        raise ValueError(f"源目录不存在: {source_dir}")

    # 设置缓存目录
    if cache_dir:
        os.environ['HF_DATASETS_CACHE'] = cache_dir
        log(f"使用自定义缓存目录: {cache_dir}")

    log("=" * 60)
    log("构建帧级别的轨迹数据集")
    log("=" * 60)
    log(f"源目录: {source_dir}")
    log(f"HF Hub仓库: {repo_id}")
    log(f"私有数据集: {private}")
    log("=" * 60)

    # 读取分片配置（如果提供）
    trajectory_names = None
    if shard_config:
        log(f"从配置文件读取轨迹列表: {shard_config}")
        with open(shard_config, 'r', encoding='utf-8') as f:
            config = json.load(f)

        # 收集所有轨迹名称
        trajectory_names = []
        for shard in config:
            trajectory_names.extend(shard['trajectories'])

        log(f"配置文件包含 {len(trajectory_names)} 个轨迹")

    # 定义数据集特征
    features = Features({
        'task_id': Value('string'),
        'frame_idx': Value('int32'),
        'rgb_image': Image(),
        'depth_image': Image(),
        'json': Value('string'),
    })

    log("开始生成数据集（使用生成器模式）...")

    # 使用生成器创建数据集
    dataset = Dataset.from_generator(
        generate_frame_samples,
        features=features,
        gen_kwargs={
            'source_dir': source_path,
            'trajectory_names': trajectory_names,
            'max_trajectories': max_trajectories,
        },
        cache_dir=cache_dir,
    )

    log(f"数据集生成完成: {len(dataset)} 帧")
    log("=" * 60)

    # 直接上传到HF Hub（自动保存为parquet格式）
    log(f"开始上传到HF Hub: {repo_id}")
    log("这将自动保存为parquet格式...")

    dataset.push_to_hub(
        repo_id=repo_id,
        private=private,
        commit_message=f"Upload frame-level trajectory dataset ({len(dataset)} frames)"
    )

    log("=" * 60)
    log("数据集上传完成！")
    log(f"总帧数: {len(dataset)}")
    log(f"HF Hub: https://huggingface.co/datasets/{repo_id}")
    log("=" * 60)

def main():
    parser = argparse.ArgumentParser(description='构建帧级别的轨迹数据集并上传到HF Hub')
    parser.add_argument('--source-dir', type=str, required=True, help='源数据目录')
    parser.add_argument('--repo-id', type=str, required=True, help='HF Hub仓库ID (例如: username/dataset-name)')
    parser.add_argument('--shard-config', type=str, help='分片配置文件路径（可选）')
    parser.add_argument('--cache-dir', type=str, help='自定义缓存目录')
    parser.add_argument('--private', action='store_true', help='创建私有数据集')
    parser.add_argument('--max-trajectories', type=int, default=0, help='最大轨迹数量（0表示全部，用于测试）')

    args = parser.parse_args()

    try:
        build_and_upload_dataset(
            source_dir=args.source_dir,
            repo_id=args.repo_id,
            shard_config=args.shard_config,
            cache_dir=args.cache_dir,
            private=args.private,
            max_trajectories=args.max_trajectories,
        )
    except Exception as e:
        log(f"错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == '__main__':
    main()

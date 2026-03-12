#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
批量图像采集器 V6 - 动态Asset加载版
=============================================================================
核心特性：
1. 保留V5的CSV加载逻辑和相机位姿转换逻辑（原封不动）
2. 集成USD动态加载/删除功能
3. 按轨迹分组处理，每组轨迹对应特定的临时asset
4. 轨迹采集完成后自动清理临时asset

环境分类：
- 基础环境：USD场景文件（始终加载）
- 临时Asset：根据object_info.json动态加载，仅对当前轨迹有效
"""
#  ISAACSIM_PYTHON "/home/user/datacollect0204/batch_collector_v6.py" --collected-dir "/home/user/collected_full_0205_fix" --usd   "/home/user/export/Demo_Environment1.usda" --output-base "~/collected_no_obj_020522" --object-inf  "/home/user/datacollect0204/object_info.json" --no-asset --asset-root "/home/user/datacollect0204/new_asset/new_asset" --num-cameras 8 --headless --depth --no-flip-y
import sys
import os
import argparse
import glob
import json
import csv
import time
import math
import shutil
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
try:
    from delta_utils import compute_obs_deltas, transform_motion_series
except Exception as e:
    raise ImportError(
        "Failed to import delta_utils helpers. "
        "Collector requires strict delta generation and no legacy fallback."
    ) from e

# ---------------------------------------------------------------------------
# 参数解析
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="批量图像采集器 V6 (动态Asset加载)")

parser.add_argument("--collected-dir", type=str, required=True, help="collected目录路径")
parser.add_argument("--usd", type=str, required=True, help="USD基础场景文件路径")
parser.add_argument("--object-info", type=str, default="object_info.json", help="对象信息JSON文件路径")
parser.add_argument("--asset-root", type=str, default="./new_asset/new_asset", help="Asset资源根目录")
parser.add_argument("--resolution", type=int, nargs=2, default=[600, 600])
parser.add_argument("--depth", action="store_true", default=False, help="采集深度图像")
parser.add_argument("--headless", action="store_true", help="无头模式")
parser.add_argument("--skip-csv", type=int, default=0, help="跳过前N个CSV文件")
parser.add_argument("--max-csv", type=int, default=0, help="最大处理CSV数量，0表示全部")
parser.add_argument("--output-base", type=str, default=None, help="输出基础目录")
parser.add_argument("--filter", type=str, default=None, help="只采集指定的轨迹名称")
parser.add_argument("--num-cameras", type=int, default=12, help="并行相机数量")
parser.add_argument("--save-interval", type=int, default=100, help="元数据落盘间隔(帧数)")
parser.add_argument("--exposure", type=float, default=1.00, help="曝光值")
parser.add_argument("--no-asset", action="store_true", help="只采集不在object_info中的轨迹（无需加载asset）")
parser.add_argument("--no-flip-y", action="store_true", help="[已废弃,使用 --data-preset] 禁用Y坐标翻转")
parser.add_argument("--data-preset", type=str, default=None,
                    choices=['original', '0205_fix', 'isaacsim_native'],
                    help="数据坐标系预设: original=原始PX4, 0205_fix=已预处理(Y取反+yaw180), isaacsim_native=原生坐标")
parser.add_argument("--negate-pos-y", type=int, default=None, choices=[0, 1], help="覆盖预设: 是否取反位置Y")
parser.add_argument("--negate-quat-y", type=int, default=None, choices=[0, 1], help="覆盖预设: 是否取反四元数Y分量")
parser.add_argument("--undo-yaw-180", type=int, default=None, choices=[0, 1], help="覆盖预设: 是否撤销180°yaw旋转")
parser.add_argument(
    "--delta-frame",
    type=str,
    default="trajectory_local",
    choices=["global", "trajectory_local", "body_local"],
    help="训练 JSON 中 delta_pos 的坐标系 (默认 trajectory_local)",
)

ARGS = parser.parse_args()

print(f"[INFO] 正在启动 Isaac Sim (headless={ARGS.headless})...")
from isaacsim import SimulationApp
simulation_app = SimulationApp({
    "headless": ARGS.headless,
    "window_width": 1920,
    "window_height": 1080,
    "renderer": "RayTracedLighting",
})
print(f"[INFO] Isaac Sim 启动成功")

import omni.timeline
import omni.physx
omni.timeline.get_timeline_interface().stop()

import omni.usd
import omni.replicator.core as rep
import carb.settings
from omni.isaac.core.utils.prims import define_prim, delete_prim, get_current_stage
from pxr import UsdGeom, Gf

# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------
def log(prefix: str, message: str, level: str = "INFO"):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    print(f"[{timestamp}] [{level}] {prefix} {message}", flush=True)

def ensure_dir(path: Path):
    if not path.exists():
        try: os.makedirs(path, exist_ok=True)
        except: pass

# ---------------------------------------------------------------------------
# 核心逻辑1: CSV加载（原封不动保留自V5）
# ---------------------------------------------------------------------------
def load_poses_from_csv(csv_path: str):
    """从CSV文件加载位姿数据 - V5原始逻辑"""
    poses = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            try:
                poses.append({
                    'index': i,
                    'step_idx': int(row.get('step_idx', i)),
                    'pos_x': float(row['obs_pos_x']),
                    'pos_y': float(row['obs_pos_y']),
                    'pos_z': float(row['obs_pos_z']),
                    'att_w': float(row['obs_att_w']),
                    'att_x': float(row['obs_att_x']),
                    'att_y': float(row['obs_att_y']),
                    'att_z': float(row['obs_att_z']),
                    'timestamp': float(row.get('sim_time', 0)),
                })
            except (ValueError, KeyError):
                continue
    return poses

# ---------------------------------------------------------------------------
# 核心逻辑2: 相机位姿转换（修正版 — 使用 camera_pose 统一模块）
# ---------------------------------------------------------------------------
# 尝试导入共享模块；若不在 eval_system 中则内联实现
try:
    import sys as _sys
    _eval_dir = str(Path(__file__).resolve().parent.parent / "eval_system")
    if _eval_dir not in _sys.path:
        _sys.path.insert(0, _eval_dir)
    from camera_pose import compute_camera_pose, DATA_PRESETS
except ImportError:
    # ── 内联实现 (standalone 模式) ──
    DATA_PRESETS = {
        'original': {'negate_pos_y': True, 'negate_quat_y': True, 'undo_yaw_180': False},
        '0205_fix': {'negate_pos_y': False, 'negate_quat_y': True, 'undo_yaw_180': True},
        'isaacsim_native': {'negate_pos_y': False, 'negate_quat_y': False, 'undo_yaw_180': False},
    }

    def compute_camera_pose(body_pos, body_quat_wxyz, camera_offset, camera_rotation_deg,
                            preset='original', negate_pos_y=None, negate_quat_y=None,
                            undo_yaw_180=None, **_kw):
        cfg = DATA_PRESETS.get(preset, DATA_PRESETS['original']).copy()
        if negate_pos_y is not None: cfg['negate_pos_y'] = negate_pos_y
        if negate_quat_y is not None: cfg['negate_quat_y'] = negate_quat_y
        if undo_yaw_180 is not None: cfg['undo_yaw_180'] = undo_yaw_180

        pos = np.array(body_pos, dtype=np.float64)
        w, x, y, z = (float(v) for v in body_quat_wxyz)
        if cfg['negate_pos_y']:
            pos[1] = -pos[1]
        r = Rotation.from_quat([x, y, z, w])
        if cfg['undo_yaw_180']:
            r = r * Rotation.from_euler('z', -180, degrees=True)
        if cfg['negate_quat_y']:
            q = r.as_quat()
            r = Rotation.from_quat([q[0], -q[1], q[2], q[3]])
        cam_local_rot = Rotation.from_euler('xyz', np.asarray(camera_rotation_deg, dtype=np.float64), degrees=True)
        camera_pos = pos + r.apply(np.asarray(camera_offset, dtype=np.float64))
        camera_rot = r * cam_local_rot
        cam_q = camera_rot.as_quat()
        return camera_pos, np.array([cam_q[3], cam_q[0], cam_q[1], cam_q[2]])

# ---------------------------------------------------------------------------
# 核心逻辑3: USD动态加载/删除（提取自add_delete_usd.py）
# ---------------------------------------------------------------------------
class DynamicAssetManager:
    """动态Asset管理器 - 负责临时资产的加载和删除"""
    
    def __init__(self, asset_root: str):
        self.asset_root = Path(asset_root)
        self.loaded_assets = []  # 当前已加载的asset prim路径列表
        self.asset_counter = 0
        
    def add_usd_asset(self, usd_path: str, prim_path: str, position: tuple):
        """
        加载USD资产到场景指定位置（严格参照add_delete_usd.py原始逻辑）

        Args:
            usd_path: USD文件路径
            prim_path: 场景中的prim路径
            position: (x, y, z) 位置
        """
        if not os.path.isfile(usd_path) and not usd_path.startswith(("http", "omniverse")):
            log("[Asset]", f"USD文件不存在: {usd_path}", "ERROR")
            return False

        define_prim(prim_path, "Xform")
        stage = get_current_stage()
        prim = stage.GetPrimAtPath(prim_path)
        prim.GetReferences().AddReference(usd_path)

        xform = UsdGeom.Xformable(prim)
        xform.ClearXformOpOrder()
        xform.AddTranslateOp().Set(Gf.Vec3f(*position))
        xform.AddScaleOp().Set(Gf.Vec3f(1.0, 1.0, 1.0))
        
        self.loaded_assets.append(prim_path)
        log("[Asset]", f"已加载: {prim_path} @ {position}")
        return True
        
    def delete_usd_asset(self, prim_path: str):
        """删除指定的USD资产"""
        delete_prim(prim_path)
        if prim_path in self.loaded_assets:
            self.loaded_assets.remove(prim_path)
        log("[Asset]", f"已删除: {prim_path}")
        
    def clear_all_assets(self):
        """清除所有已加载的临时资产"""
        for prim_path in list(self.loaded_assets):
            self.delete_usd_asset(prim_path)
        self.loaded_assets = []
        log("[Asset]", "已清除所有临时资产")

    def load_asset_for_trajectory(self, traj_name: str, object_info: dict):
        """
        根据轨迹名称加载对应的临时资产
        
        Args:
            traj_name: 轨迹名称（如 "2025-05-02_11-55-04_log"）
            object_info: object_info.json的内容
            
        Returns:
            bool: 是否成功加载资产
        """
        # 从轨迹名称提取时间戳key（去掉_log后缀）
        traj_key = traj_name.replace("_log", "")
        
        if traj_key not in object_info:
            log("[Asset]", f"轨迹 {traj_name} 无对应资产配置，跳过加载")
            return False
            
        info = object_info[traj_key]
        pos = info.get("pos", [0, 0, 0])
        rot = info.get("rot", [0, 0, 0])
        instruction = info.get("instruction", "")
        
        # 从instruction解析资产类型
        asset_type = self._parse_asset_type(instruction)
        if not asset_type:
            log("[Asset]", f"无法从instruction解析资产类型: {instruction}", "WARN")
            return False
            
        # 查找对应的USD文件
        usd_file = self._find_asset_file(asset_type)
        if not usd_file:
            log("[Asset]", f"未找到资产文件: {asset_type}", "WARN")
            return False
            
        # 生成唯一的prim路径
        self.asset_counter += 1
        prim_path = f"/World/TempAsset_{self.asset_counter:04d}"

        # z坐标设置为0.0
        pos = (pos[0], pos[1], 0.0)
        return self.add_usd_asset(str(usd_file), prim_path, pos)
        
    def _parse_asset_type(self, instruction: str) -> str:
        """从instruction文本解析资产类型"""
        instruction_lower = instruction.lower()
        
        # 资产类型关键词映射
        asset_keywords = {
            "dog": "dog",
            "car": "car",
            "vehicle": "car",
            "person": "man",
            "people": "man",
            "man": "man",
            # 以下类型无对应资产文件，返回None跳过
            "streetlight": None,
            "tree": None,
            "umbrella": None,
            "sunshade": None,
        }
        
        for keyword, asset_type in asset_keywords.items():
            if keyword in instruction_lower:
                return asset_type
        return None
        
    def _find_asset_file(self, asset_type: str) -> Path:
        """查找指定类型的资产文件（随机选择一个）"""
        if not asset_type:
            return None
            
        pattern = self.asset_root / f"{asset_type}*.usd"
        files = list(glob.glob(str(pattern)))
        
        if not files:
            return None
            
        # 随机选择一个（或可以改为轮询）
        import random
        return Path(random.choice(files))

# ---------------------------------------------------------------------------
# 共享上下文与自定义Writer（保留自V5）
# ---------------------------------------------------------------------------
class SharedContext:
    """用于在主循环和Writer之间同步状态"""
    def __init__(self):
        self.current_step = 0
        self.batch_size = 12
        self.all_metadata = []
        self.total_frames = 0
        self.metadata_buffer = []
        self.executor = None

ctx = SharedContext()

def save_worker(rgb_data, depth_data, meta, enable_depth, flip_image=False):
    """后台写入任务"""
    try:
        tgt_dir = Path(meta['target_dir'])

        if rgb_data is not None:
            img_dir = tgt_dir / "images"
            os.makedirs(img_dir, exist_ok=True)
            save_path = img_dir / meta['filename']
            if len(rgb_data.shape) > 2 and rgb_data.shape[2] == 4:
                rgb_data = rgb_data[:, :, :3]
            # 新数据集需要翻转图像（上下翻转）
            if flip_image:
                rgb_data = np.flipud(rgb_data).copy()
            Image.fromarray(rgb_data).save(str(save_path))

        if enable_depth and depth_data is not None:
            depth_dir = tgt_dir / "depths"
            os.makedirs(depth_dir, exist_ok=True)
            save_path = depth_dir / meta['filename']
            # 新数据集需要翻转深度图（上下翻转）
            if flip_image:
                depth_data = np.flipud(depth_data).copy()
            d_mm = (np.clip(depth_data * 1000.0, 0, 65535)).astype(np.uint16)
            Image.fromarray(d_mm).save(str(save_path))

    except Exception as e:
        print(f"[Error] 保存失败 {meta['filename']}: {e}")

class FastBatchWriter(rep.Writer):
    """自定义Writer - 保留自V5"""
    def __init__(self, enable_depth=False):
        self.enable_depth = enable_depth
        self.annotators = ["rgb"]
        if enable_depth:
            self.annotators.append("distance_to_image_plane")

    def write(self, data):
        step = ctx.current_step
        batch_size = ctx.batch_size

        for i in range(batch_size):
            rp_name = f"RP_{i:02d}"
            rgb_key = f"rgb-{rp_name}"
            depth_key = f"distance_to_image_plane-{rp_name}"

            rgb_data = data.get(rgb_key)
            depth_data = data.get(depth_key) if self.enable_depth else None

            if rgb_data is None:
                continue

            global_idx = step * batch_size + i
            if global_idx >= ctx.total_frames:
                continue

            meta = ctx.all_metadata[global_idx]
            rgb_data = rgb_data.copy()
            if depth_data is not None:
                depth_data = depth_data.copy()

            if ctx.executor:
                ctx.executor.submit(save_worker, rgb_data, depth_data, meta, self.enable_depth, ctx.flip_image)
                ctx.metadata_buffer.append(meta)

rep.WriterRegistry.register(FastBatchWriter)

# ---------------------------------------------------------------------------
# 轨迹分组与预计算
# ---------------------------------------------------------------------------
class TrajectoryGroup:
    """轨迹组 - 包含一个轨迹的所有信息"""
    def __init__(self, csv_path: Path, target_dir: Path):
        self.csv_path = csv_path
        self.target_dir = target_dir
        self.traj_name = csv_path.parent.name
        self.poses = []
        self.positions = []
        self.quaternions = []
        self.metadata = []
        
    @property
    def source_traj_dir(self) -> Path:
        """原始轨迹目录 (包含 data.csv / 原始 JSON 等)."""
        return self.csv_path.parent

    @property
    def output_traj_dir(self) -> Path:
        """
        采集输出轨迹目录 (offline_images 的上一级).

        结构示例 (存在 --output-base 时):
            <output_base>/<traj_name>/
                offline_images/
                data.csv               # 从源目录拷贝
                *_raw.json / *.json    # 从源目录拷贝的原始 JSON
                <traj_name>.json       # 训练兼容格式 JSON (convert_v6 内联)
        """
        return self.target_dir.parent


def precompute_trajectory_groups(csv_files, camera_offset, camera_rotation,
                                 preset='original', negate_pos_y=None,
                                 negate_quat_y=None, undo_yaw_180=None):
    """
    预计算所有轨迹组的位姿数据
    
    Returns:
        list[TrajectoryGroup]: 轨迹组列表
    """
    groups = []
    
    for csv_path in csv_files:
        csv_path = Path(csv_path)
        log_dir = csv_path.parent
        
        if ARGS.output_base:
            target_dir = Path(ARGS.output_base).resolve() / log_dir.name / "offline_images"
        else:
            target_dir = log_dir / "offline_images"
            
        if (target_dir / "collection_info.json").exists():
            log("[Data]", f"跳过已完成: {log_dir.name}")
            continue
            
        poses = load_poses_from_csv(str(csv_path))
        if not poses:
            continue
            
        group = TrajectoryGroup(csv_path, target_dir)
        group.poses = poses
        
        log("[Data]", f"解析: {log_dir.name} ({len(poses)} 帧)")
        
        for pose in poses:
            body_position = [pose['pos_x'], pose['pos_y'], pose['pos_z']]
            body_attitude = [pose['att_w'], pose['att_x'], pose['att_y'], pose['att_z']]
            
            cam_pos, cam_quat = compute_camera_pose(
                body_position, body_attitude, camera_offset, camera_rotation,
                preset=preset, negate_pos_y=negate_pos_y,
                negate_quat_y=negate_quat_y, undo_yaw_180=undo_yaw_180,
            )
            
            group.positions.append(tuple(cam_pos.tolist()))
            group.quaternions.append(tuple(cam_quat.tolist()))
            
            meta = {
                "source_csv": str(csv_path),
                "target_dir": str(target_dir),
                "filename": f"{pose['index']:06d}.png",
                "index": pose['index'],
                "step_idx": pose['step_idx'],
                "timestamp": pose['timestamp'],
                "cam_pos": cam_pos.tolist(),
                "cam_quat": cam_quat.tolist(),
            }
            group.metadata.append(meta)
            
        groups.append(group)
        
    return groups


# ---------------------------------------------------------------------------
# 训练兼容 JSON 生成 & 源 CSV / 原始 JSON 拷贝
# ---------------------------------------------------------------------------
def _generate_training_json_for_trajectory(group: TrajectoryGroup):
    """
    为单个轨迹生成训练兼容格式的 JSON (等价于 convert_v6_data.py 的输出).

    输出路径:
        <output_traj_dir>/<traj_name>.json
    其中 traj_name 等于原始目录名 (如 2025-03-14_21-46-22_log)，
    内容结构与 convert_v6_data.py 完全一致:
        - first_frame
        - trajectory
        - delta
    """
    traj_name = group.source_traj_dir.name
    out_dir = group.output_traj_dir
    ensure_dir(out_dir)

    out_json = out_dir / f"{traj_name}.json"
    if out_json.exists():
        # 已经生成过训练 JSON，避免重复工作
        return

    csv_file = group.csv_path
    if not csv_file.exists():
        log("[TrainJSON]", f"源 CSV 不存在, 跳过: {csv_file}", "WARN")
        return

    try:
        with open(csv_file, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
    except Exception as e:
        log("[TrainJSON]", f"读取 CSV 失败 {csv_file}: {e}", "ERROR")
        return

    if not rows:
        log("[TrainJSON]", f"CSV 为空, 跳过: {csv_file}", "WARN")
        return

    # --- 以下逻辑直接内联自 datacollect0204/convert_v6_data.py, 保持完全一致 ---
    first_row = rows[0]
    first_frame = {
        "time": float(first_row.get("sim_time", 0.0)),
        "pos": [
            float(first_row["obs_pos_x"]),
            float(first_row["obs_pos_y"]),
            float(first_row["obs_pos_z"]),
        ],
        "att": [
            float(first_row["obs_att_w"]),
            float(first_row["obs_att_x"]),
            float(first_row["obs_att_y"]),
            float(first_row["obs_att_z"]),
        ],
        # euler: [roll, yaw, pitch] — 与训练 / V2 dataloader 约定保持一致
        "euler": [
            float(first_row["obs_roll"]),
            float(first_row["obs_yaw"]),
            float(first_row["obs_pitch"]),
        ],
        "linvel": [
            float(first_row["obs_linvel_x"]),
            float(first_row["obs_linvel_y"]),
            float(first_row["obs_linvel_z"]),
        ],
        "angvel": [
            float(first_row["obs_angvel_x"]),
            float(first_row["obs_angvel_y"]),
            float(first_row["obs_angvel_z"]),
        ],
        "linacc": [
            float(first_row["obs_linacc_x"]),
            float(first_row["obs_linacc_y"]),
            float(first_row["obs_linacc_z"]),
        ],
    }

    timestamps = []
    obs_pos = []
    obs_att = []
    obs_euler = []
    obs_linvel = []
    obs_angvel = []
    obs_linacc = []
    cmd_pos = []
    cmd_euler = []
    cmd_linvel = []
    cmd_linacc = []

    for row in rows:
        timestamps.append(float(row["sim_time"]))
        obs_pos.append([
            float(row["obs_pos_x"]),
            float(row["obs_pos_y"]),
            float(row["obs_pos_z"]),
        ])
        obs_att.append([
            float(row["obs_att_w"]),
            float(row["obs_att_x"]),
            float(row["obs_att_y"]),
            float(row["obs_att_z"]),
        ])
        # 注意顺序 [roll, yaw, pitch]
        obs_euler.append([
            float(row["obs_roll"]),
            float(row["obs_yaw"]),
            float(row["obs_pitch"]),
        ])
        obs_linvel.append([
            float(row["obs_linvel_x"]),
            float(row["obs_linvel_y"]),
            float(row["obs_linvel_z"]),
        ])
        obs_angvel.append([
            float(row["obs_angvel_x"]),
            float(row["obs_angvel_y"]),
            float(row["obs_angvel_z"]),
        ])
        obs_linacc.append([
            float(row["obs_linacc_x"]),
            float(row["obs_linacc_y"]),
            float(row["obs_linacc_z"]),
        ])
        cmd_pos.append([
            float(row["cmd_x"]),
            float(row["cmd_y"]),
            float(row["cmd_z"]),
        ])
        cmd_euler.append([
            float(row["cmd_roll"]),
            float(row["cmd_yaw"]),
            float(row["cmd_pitch"]),
        ])
        cmd_linvel.append([
            float(row["cmd_vx"]),
            float(row["cmd_vy"]),
            float(row["cmd_vz"]),
        ])
        cmd_linacc.append([
            float(row["cmd_ax"]),
            float(row["cmd_ay"]),
            float(row["cmd_az"]),
        ])

    motion = transform_motion_series(
        obs_euler_ryp=obs_euler,
        obs_linvel=obs_linvel,
        obs_angvel=obs_angvel,
        obs_linacc=obs_linacc,
        motion_frame=ARGS.delta_frame,
    )

    trajectory = {
        "timestamps": timestamps,
        "obs_pos": obs_pos,
        "obs_att": obs_att,
        "obs_euler": obs_euler,
        "obs_linvel": motion["linvel"],
        "obs_angvel": motion["angvel"],
        "obs_linacc": motion["linacc"],
        "cmd_pos": cmd_pos,
        "cmd_euler": cmd_euler,
        "cmd_linvel": cmd_linvel,
        "cmd_linacc": cmd_linacc,
    }

    delta = compute_obs_deltas(
        obs_pos=obs_pos,
        obs_att_wxyz=obs_att,
        obs_euler_ryp=obs_euler,
        obs_linvel=motion["linvel"],
        obs_angvel=motion["angvel"],
        obs_linacc=motion["linacc"],
        delta_frame=ARGS.delta_frame,
    )

    json_data = {
        "first_frame": first_frame,
        "trajectory": trajectory,
        "delta": delta,
        # 文本类字段暂留空, 之后可由 instruction_loader 填充 unified 指令
        "instruction": "",
        "instruction_unified": "",
        "target_description": "",
        "delta_config": {
            "position_frame": ARGS.delta_frame,
            "motion_frame": ARGS.delta_frame,
            "euler_order": "[roll, yaw, pitch]",
        },
    }

    try:
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(json_data, f, indent=2, ensure_ascii=False)
        log("[TrainJSON]", f"已生成训练 JSON: {out_json}")
    except Exception as e:
        log("[TrainJSON]", f"写入训练 JSON 失败 {out_json}: {e}", "ERROR")


def prepare_training_files_for_trajectory(group: TrajectoryGroup):
    """
    为单个轨迹准备训练所需的辅助文件:
      1) 拷贝源 data.csv 到输出轨迹目录
      2) 拷贝原始 JSON 文件 (重命名为 *_raw.json 避免与训练 JSON 冲突)
      3) 生成训练兼容 JSON (<traj_name>.json)
    """
    src_traj_dir = group.source_traj_dir
    out_traj_dir = group.output_traj_dir
    ensure_dir(out_traj_dir)

    # 1) 拷贝 CSV
    src_csv = group.csv_path
    dst_csv = out_traj_dir / "data.csv"
    try:
        if src_csv.exists() and not dst_csv.exists():
            shutil.copy2(src_csv, dst_csv)
            log("[TrainFiles]", f"已拷贝 CSV → {dst_csv}")
    except Exception as e:
        log("[TrainFiles]", f"拷贝 CSV 失败 {src_csv} → {dst_csv}: {e}", "ERROR")

    # 2) 拷贝原始 JSON
    traj_name = src_traj_dir.name
    for json_path in src_traj_dir.glob("*.json"):
        # 训练 JSON 将使用 <traj_name>.json，因此原始 JSON 如同名需改名为 *_raw.json
        if json_path.name == f"{traj_name}.json":
            dst_name = f"{traj_name}_raw.json"
        else:
            dst_name = json_path.name
        dst_json = out_traj_dir / dst_name
        try:
            if json_path.exists() and not dst_json.exists():
                shutil.copy2(json_path, dst_json)
                log("[TrainFiles]", f"已拷贝原始 JSON → {dst_json}")
        except Exception as e:
            log("[TrainFiles]", f"拷贝 JSON 失败 {json_path} → {dst_json}: {e}", "ERROR")

    # 3) 生成训练兼容 JSON
    _generate_training_json_for_trajectory(group)

# ---------------------------------------------------------------------------
# 元数据与输出处理（保留自V5）
# ---------------------------------------------------------------------------
def flush_metadata(metadata_buffer):
    from collections import defaultdict
    grouped = defaultdict(list)
    
    for meta in metadata_buffer:
        grouped[meta['target_dir']].append(meta)
        
    for tgt_dir_str, metas in grouped.items():
        if not metas:
            continue
        tgt_dir = Path(tgt_dir_str)
        ensure_dir(tgt_dir)
        
        keys = ["index", "step_idx", "image_path", "depth_path",
                "cam_pos_x", "cam_pos_y", "cam_pos_z",
                "cam_quat_w", "cam_quat_x", "cam_quat_y", "cam_quat_z", "timestamp"]
        
        rows = []
        mapping_rows = []
        
        for m in metas:
            row = {
                "index": m['index'],
                "step_idx": m['step_idx'],
                "image_path": f"images/{m['filename']}",
                "depth_path": f"depths/{m['filename']}" if ARGS.depth else "",
                "cam_pos_x": m['cam_pos'][0], "cam_pos_y": m['cam_pos'][1], "cam_pos_z": m['cam_pos'][2],
                "cam_quat_w": m['cam_quat'][0], "cam_quat_x": m['cam_quat'][1], 
                "cam_quat_y": m['cam_quat'][2], "cam_quat_z": m['cam_quat'][3],
                "timestamp": m['timestamp']
            }
            rows.append(row)
            mapping_rows.append({
                "step_idx": m['step_idx'],
                "image_path": row['image_path'],
                "depth_path": row['depth_path']
            })

        csv_file = tgt_dir / "collection_metadata.csv"
        file_exists = csv_file.exists()
        mode = 'a' if file_exists else 'w'
        try:
            with open(csv_file, mode, newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=keys)
                if not file_exists: w.writeheader()
                w.writerows(rows)
        except Exception as e:
            print(f"[Error] 写入 metadata 失败: {e}")

        map_file = tgt_dir / "image_path_mapping.csv"
        map_exists = map_file.exists()
        mode_map = 'a' if map_exists else 'w'
        try:
            with open(map_file, mode_map, newline='', encoding='utf-8') as f:
                w_map = csv.DictWriter(f, fieldnames=["step_idx", "image_path", "depth_path"])
                if not map_exists: w_map.writeheader()
                w_map.writerows(mapping_rows)
        except Exception: pass

def finalize_trajectory(group: TrajectoryGroup, usd_path: str):
    """为单个轨迹写入完成标记"""
    tgt_dir = group.target_dir
    if not tgt_dir.exists():
        return
        
    preset_name = ARGS.data_preset or ('0205_fix' if ARGS.no_flip_y else 'original')
    info = {
        "collection_date": datetime.now().isoformat(),
        "csv_path": str(group.csv_path),
        "usd_path": str(usd_path),
        "resolution": ARGS.resolution,
        "image_count": len(group.metadata),
        "config": {
            "data_preset": preset_name,
            "camera_rotation": [0.0, 0.0, 180.0],
            "camera_offset": [0.3, 0.0, 0.0],
            "focal_length_mm": 1.0,
            "clipping_range": [0.05, 20000.0],
        },
        "version": "v6.1_fixed_camera_pose"
    }
    with open(tgt_dir / "collection_info.json", 'w', encoding='utf-8') as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

# ---------------------------------------------------------------------------
# 单轨迹渲染函数
# ---------------------------------------------------------------------------
def render_trajectory_group(group: TrajectoryGroup, cameras, batch_size: int):
    """
    渲染单个轨迹组的所有帧
    
    Args:
        group: 轨迹组
        cameras: 相机列表
        batch_size: 批处理大小
    """
    total_frames = len(group.positions)
    num_steps = math.ceil(total_frames / batch_size)
    
    # 准备位姿数据（填充到batch_size的整数倍）
    positions = list(group.positions)
    quats = list(group.quaternions)
    
    padded_len = num_steps * batch_size
    if total_frames < padded_len:
        positions.extend([positions[-1]] * (padded_len - total_frames))
        quats.extend([quats[-1]] * (padded_len - total_frames))
    
    # 更新共享上下文
    ctx.all_metadata = group.metadata
    ctx.total_frames = total_frames
    ctx.metadata_buffer = []
    
    log("[Render]", f"开始渲染轨迹: {group.traj_name} ({total_frames} 帧, {num_steps} 步)")
    start_time = time.time()
    
    for step in range(num_steps):
        ctx.current_step = step
        
        # 设置相机位姿
        for cam_idx in range(batch_size):
            global_idx = step * batch_size + cam_idx
            pos = positions[global_idx]
            quat = quats[global_idx]
            quat_xyzw = np.array([quat[1], quat[2], quat[3], quat[0]])
            cameras[cam_idx].set_world_pose(np.array(pos), quat_xyzw)
        
        # 渲染
        rep.orchestrator.step(delta_time=0.0, rt_subframes=1)
        
        # 进度显示
        current_step = step + 1
        if current_step % 10 == 0 or current_step == num_steps:
            elapsed = time.time() - start_time
            fps = (current_step * batch_size) / elapsed if elapsed > 0 else 0
            print(f"\r[Render] {group.traj_name}: {current_step}/{num_steps} | FPS: {fps:.1f}", end="", flush=True)
        
        # 定期刷盘
        if len(ctx.metadata_buffer) >= (ARGS.save_interval * batch_size) or current_step == num_steps:
            flush_metadata(ctx.metadata_buffer)
            ctx.metadata_buffer = []
    
    print("")
    
    # 等待写入完成并刷盘
    if ctx.metadata_buffer:
        flush_metadata(ctx.metadata_buffer)
        ctx.metadata_buffer = []
    
    elapsed = time.time() - start_time
    log("[Render]", f"轨迹 {group.traj_name} 完成: {total_frames} 帧, {elapsed:.1f}s")

# ---------------------------------------------------------------------------
# 主程序
# ---------------------------------------------------------------------------
def main():
    log("[Batch]", "=" * 60)
    log("[Batch]", "批量图像采集器 V6 - 动态Asset加载版")
    log("[Batch]", "=" * 60)

    collected_dir = Path(ARGS.collected_dir).resolve()
    usd_path = Path(ARGS.usd).resolve()
    object_info_path = Path(ARGS.object_info).resolve()
    asset_root = Path(ARGS.asset_root).resolve()

    # 验证路径
    if not collected_dir.exists():
        log("[Batch]", f"collected目录不存在: {collected_dir}", "ERROR")
        return 1
        
    if not usd_path.exists():
        log("[Batch]", f"USD场景文件不存在: {usd_path}", "ERROR")
        return 1

    # 加载object_info.json
    object_info = {}
    if object_info_path.exists():
        with open(object_info_path, 'r', encoding='utf-8') as f:
            object_info = json.load(f)
        log("[Batch]", f"已加载对象信息: {len(object_info)} 条记录")
    else:
        log("[Batch]", f"对象信息文件不存在: {object_info_path}", "WARN")

    # 查找CSV文件
    csv_pattern = str(collected_dir / "*_log" / "data.csv")
    csv_files = sorted(glob.glob(csv_pattern))
    log("[Batch]", f"找到 {len(csv_files)} 个CSV文件")

    if ARGS.filter:
        filter_names = [name.strip() for name in ARGS.filter.split(',')]
        csv_files = [f for f in csv_files if any(name in f for name in filter_names)]

    # --no-asset模式：只采集不在object_info中的轨迹
    if ARGS.no_asset and object_info:
        original_count = len(csv_files)
        filtered_csv_files = []
        for f in csv_files:
            traj_name = Path(f).parent.name  # 如 "2025-03-14_21-21-57_log"
            traj_key = traj_name.replace("_log", "")
            if traj_key not in object_info:
                filtered_csv_files.append(f)
        csv_files = filtered_csv_files
        log("[Batch]", f"--no-asset模式: 过滤后 {len(csv_files)}/{original_count} 个轨迹（不在object_info中）")

    if ARGS.skip_csv > 0: csv_files = csv_files[ARGS.skip_csv:]
    if ARGS.max_csv > 0: csv_files = csv_files[:ARGS.max_csv]

    if not csv_files:
        log("[Batch]", "没有CSV文件需要处理", "ERROR")
        return 1

    # 预计算轨迹组
    camera_offset = np.array([0.3, 0.0, 0.0])
    camera_rotation = np.array([0.0, 0.0, 180.0])

    # 解析数据坐标系预设
    if ARGS.data_preset:
        data_preset = ARGS.data_preset
    elif ARGS.no_flip_y:
        data_preset = '0205_fix'
    else:
        data_preset = 'original'

    override_npy = bool(ARGS.negate_pos_y) if ARGS.negate_pos_y is not None else None
    override_nqy = bool(ARGS.negate_quat_y) if ARGS.negate_quat_y is not None else None
    override_uy  = bool(ARGS.undo_yaw_180) if ARGS.undo_yaw_180 is not None else None

    ctx.flip_image = False

    resolved = DATA_PRESETS.get(data_preset, DATA_PRESETS['original']).copy()
    if override_npy is not None: resolved['negate_pos_y'] = override_npy
    if override_nqy is not None: resolved['negate_quat_y'] = override_nqy
    if override_uy  is not None: resolved['undo_yaw_180'] = override_uy
    log("[Calc]", f"数据预设: {data_preset} → {resolved}")

    trajectory_groups = precompute_trajectory_groups(
        csv_files, camera_offset, camera_rotation,
        preset=data_preset,
        negate_pos_y=override_npy, negate_quat_y=override_nqy, undo_yaw_180=override_uy,
    )
    
    if not trajectory_groups:
        log("[Batch]", "没有需要渲染的轨迹", "WARN")
        return 0
        
    total_frames = sum(len(g.positions) for g in trajectory_groups)
    log("[Calc]", f"总轨迹数: {len(trajectory_groups)}, 总帧数: {total_frames}")

    # 渲染设置
    # batch_size = ARGS.num_cameras
    # settings = carb.settings.get_settings()
    # settings.set_int("/rtx/pathtracing/spp", 1)
    # settings.set_int("/rtx/pathtracing/totalSpp", 1)
    # settings.set_int("/rtx/post/aa/op", 0)
    # settings.set_float("/rtx/post/tonemap/exposure", ARGS.exposure)
    # settings.set_int("/rtx/pathtracing/maxBounces", 1)
    # settings.set_bool("/rtx/directLighting/sampledLighting/enabled", True)
    # settings.set_bool("/rtx/indirectDiffuse/enabled", True)
    # settings.set_bool("/rtx/reflections/enabled", True)
    # settings.set_bool("/rtx/translucency/enabled", False)
    # settings.set_int("/rtx/hydra/subdivision/refinementLevel", 0)

    batch_size = ARGS.num_cameras
    settings = carb.settings.get_settings()
    settings.set_int("/rtx/pathtracing/spp", 1)
    settings.set_int("/rtx/pathtracing/totalSpp", 1)
    settings.set_int("/rtx/post/aa/op", 0)
    settings.set_float("/rtx/post/tonemap/exposure", ARGS.exposure)
    settings.set_int("/rtx/pathtracing/maxBounces", 0)
    settings.set_bool("/rtx/directLighting/sampledLighting/enabled", False)
    settings.set_bool("/rtx/indirectDiffuse/enabled", False)
    settings.set_bool("/rtx/reflections/enabled", False)
    settings.set_bool("/rtx/translucency/enabled", False)
    settings.set_int("/rtx/hydra/subdivision/refinementLevel", 0)

    # 加载基础场景
    log("[Batch]", f"正在加载USD基础场景: {usd_path}")
    omni.usd.get_context().open_stage(str(usd_path))
    for _ in range(5): simulation_app.update()

    # 初始化Asset管理器
    asset_manager = DynamicAssetManager(str(asset_root))

    # 创建相机
    from isaacsim.sensors.camera.camera import Camera
    cameras = []
    render_products = []

    log("[Batch]", f"正在创建 {batch_size} 个并行相机...")
    for i in range(batch_size):
        camera_prim_path = f"/World/BatchCamera_{i:02d}"
        camera = Camera(
            prim_path=camera_prim_path,
            frequency=30,
            resolution=tuple(ARGS.resolution)
        )
        camera.initialize()
        camera.set_clipping_range(0.05, 20000.0)
        camera.set_focal_length(1.0)
        if ARGS.depth:
            camera.add_distance_to_image_plane_to_frame()
        cameras.append(camera)

        rp = rep.create.render_product(camera_prim_path, tuple(ARGS.resolution), name=f"RP_{i:02d}")
        render_products.append(rp)

    # 初始化Writer
    log("[Batch]", "正在初始化 Custom Writer...")
    writer = FastBatchWriter(enable_depth=ARGS.depth)
    writer.attach(render_products)

    # 线程池
    max_workers = os.cpu_count()
    log("[Batch]", f"启动后台写入线程池 (Workers: {max_workers})")
    ctx.executor = ThreadPoolExecutor(max_workers=max_workers)
    ctx.batch_size = batch_size

    # 预热 - 增加预热时间避免前几帧模糊
    log("[Batch]", "正在预热渲染管线...")
    for _ in range(10):
        simulation_app.update()
    for _ in range(5):
        rep.orchestrator.step(delta_time=0.0, rt_subframes=4)
    
    global_start_time = time.time()

    # ---------------------------------------------------------------------------
    # V6核心循环：按轨迹分组处理，动态加载/删除Asset
    # ---------------------------------------------------------------------------
    log("[Batch]", "=" * 60)
    log("[Batch]", "开始按轨迹分组采集（动态Asset模式）")
    log("[Batch]", "=" * 60)
    
    for group_idx, group in enumerate(trajectory_groups, 1):
        log("[Group]", f"[{group_idx}/{len(trajectory_groups)}] 处理轨迹: {group.traj_name}")
        
        # Step 1: 清除上一轨迹的临时Asset
        if asset_manager.loaded_assets:
            log("[Asset]", "清除上一轨迹的临时资产...")
            asset_manager.clear_all_assets()
            # 等待场景更新
            for _ in range(3): simulation_app.update()
        
        # Step 2: 加载当前轨迹对应的临时Asset
        if object_info:
            log("[Asset]", f"加载轨迹 {group.traj_name} 的临时资产...")
            asset_manager.load_asset_for_trajectory(group.traj_name, object_info)
            # 等待场景更新
            for _ in range(5): simulation_app.update()
        
        # Step 3: 渲染当前轨迹
        render_trajectory_group(group, cameras, batch_size)

        # Step 4: 为训练准备辅助文件 (CSV / 原始 JSON / 训练 JSON)
        try:
            prepare_training_files_for_trajectory(group)
        except Exception as e:
            log("[TrainFiles]", f"准备训练文件失败 {group.traj_name}: {e}", "ERROR")
        
        # Step 5: 写入轨迹完成标记
        finalize_trajectory(group, str(usd_path))
        
        log("[Group]", f"轨迹 {group.traj_name} 采集完成")
        log("[Group]", "-" * 40)

    # ---------------------------------------------------------------------------
    # 清理与统计
    # ---------------------------------------------------------------------------
    log("[Batch]", "所有轨迹渲染完成，正在清理...")
    
    # 清除最后的临时Asset
    asset_manager.clear_all_assets()
    
    # 关闭线程池
    ctx.executor.shutdown(wait=True)
    
    # 统计
    global_elapsed = time.time() - global_start_time
    log("[Batch]", "=" * 60)
    log("[Batch]", "采集完成统计")
    log("[Batch]", "=" * 60)
    log("[Batch]", f"总轨迹数: {len(trajectory_groups)}")
    log("[Batch]", f"总帧数: {total_frames}")
    log("[Batch]", f"总耗时: {global_elapsed/60:.1f} 分钟")
    if global_elapsed > 0:
        log("[Batch]", f"平均速率: {total_frames/global_elapsed:.1f} img/s")
    log("[Batch]", "=" * 60)

    return 0


if __name__ == "__main__":
    exit_code = 1
    try:
        exit_code = main()
    except KeyboardInterrupt:
        log("[Batch]", "用户中断", "WARN")
        exit_code = 130
    except Exception as e:
        log("[Batch]", f"致命错误: {e}", "ERROR")
        import traceback
        traceback.print_exc()
        exit_code = 1
    finally:
        log("[Batch]", "正在关闭Isaac Sim...")
        simulation_app.close()

    sys.exit(exit_code)

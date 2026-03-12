#!/usr/bin/env python3
"""
Isaac Sim 高并发批量渲染服务器 (支持动态 Preset)
"""

import sys, os, time, json, base64, threading, traceback, queue, argparse, asyncio
import numpy as np
from io import BytesIO
from pathlib import Path
import glob, random
from PIL import Image
from typing import List, Optional

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel
    import uvicorn
    from scipy.spatial.transform import Rotation
    from scipy.spatial.distance import euclidean
    try:
        from fastdtw import fastdtw
    except ImportError:
        fastdtw = None
except ImportError as e:
    print(f"[Error] 缺少依赖库: {e}")
    sys.exit(1)

parser = argparse.ArgumentParser(description='Isaac Sim FastAPI Server')
parser.add_argument('--port', type=int, default=8082, help='HTTP 端口')
parser.add_argument('--num-slots', type=int, default=4, help='并行渲染槽位数')
parser.add_argument('--exposure', type=float, default=1.00, help='相机曝光')
parser.add_argument('--startup-self-check-frames', type=int, default=3, help='启动后自检渲染帧数')
parser.add_argument('--startup-min-nonblack-ratio', type=float, default=0.001, help='启动自检最小非黑像素比例')
parser.add_argument(
    '--startup-fail-on-black',
    action='store_true',
    default=False,
    help='启动自检失败时拒绝渲染请求(不直接崩溃退出)',
)
parser.add_argument('--startup-dump-dir', type=str, default='', help='启动自检帧与统计信息输出目录')
parser.add_argument('--startup-sanity-preset', type=str, default='0205_fix', help='启动自检使用的 preset')
parser.add_argument('--black-pixel-threshold', type=int, default=5, help='像素大于该阈值视为非黑')
parser.add_argument('--capture-mode', type=str, default='auto', choices=['auto', 'annotator', 'camera'], help='渲染取图来源')
parser.add_argument('--pre-capture-updates', type=int, default=1, help='每次取图前调用 simulation_app.update() 次数')
parser.add_argument('--debug-log-poses', action='store_true', default=False, help='打印 batch_render 输入位姿')
parser.add_argument('--attach-rgb-metrics', action='store_true', default=True, help='在返回 metrics 中附带 RGB 统计')
parser.add_argument('--no-attach-rgb-metrics', action='store_true', help='不在返回 metrics 中附带 RGB 统计')
cli_args, unknown = parser.parse_known_args()

print(f"[Server] 正在启动 Isaac Sim (Slots={cli_args.num_slots})...", flush=True)
from isaacsim import SimulationApp
simulation_app = SimulationApp({
    "headless": True,
    "renderer": "RayTracedLighting",
    "width": 1920,
    "height": 1080
})

import omni.timeline
import omni.usd
import carb.settings
import omni.replicator.core as rep
from pxr import UsdGeom, Gf
from omni.isaac.core.utils.prims import define_prim, delete_prim, get_current_stage
from isaacsim.sensors.camera.camera import Camera

USD_SCENE = "/home/user/export/Demo_Environment1.usda"
ASSET_ROOT = "/home/user/vla/starVLA/eval_system/new_asset"
RESOLUTION = (600, 600) 
CAMERA_OFFSET = np.array([0.3, 0.0, 0.0])

class TrajectoryMetrics:
    @staticmethod
    def compute_ate(gt_traj, est_traj):
        if len(gt_traj) != len(est_traj) or len(gt_traj) == 0: return 0.0
        gt = np.array(gt_traj)
        est = np.array(est_traj)
        offset = gt[0] - est[0]
        est_aligned = est + offset
        errors = np.linalg.norm(gt - est_aligned, axis=1)
        return float(np.sqrt(np.mean(errors**2)))

    @staticmethod
    def compute_ndtw(gt_traj, est_traj):
        if not fastdtw or len(gt_traj) == 0 or len(est_traj) == 0: return 0.0
        distance, path = fastdtw(gt_traj, est_traj, dist=euclidean)
        return float(distance / len(path))

def transform_pose(pos, euler_rad, order='xyz', mount_rotation=[0.0, 0.0, 180.0], preset='0205_fix'):
    try:
        from camera_pose import compute_camera_pose_from_euler
    except ImportError:
        import sys as _sys
        _sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from camera_pose import compute_camera_pose_from_euler

    camera_position, cam_quat_wxyz = compute_camera_pose_from_euler(
        pos, euler_rad,
        euler_order=order,
        camera_offset=CAMERA_OFFSET,
        camera_rotation_deg=mount_rotation,
        preset=preset,
    )
    return camera_position, cam_quat_wxyz

cmd_queue = queue.Queue()

class Command:
    def __init__(self, func, args=(), kwargs=None):
        self.func = func
        self.args = args
        self.kwargs = kwargs or {}
        self.result = None
        self.error = None
        self.done = threading.Event()

    def execute(self):
        try:
            self.result = self.func(*self.args, **self.kwargs)
        except Exception as e:
            self.error = e
            traceback.print_exc()
        finally:
            self.done.set()

async def run_on_main_async(func, *args, timeout=30.0, **kwargs):
    cmd = Command(func, args, kwargs)
    cmd_queue.put(cmd)
    loop = asyncio.get_running_loop()
    try:
        await loop.run_in_executor(None, cmd.done.wait, timeout)
    except Exception: pass
    if not cmd.done.is_set():
        raise HTTPException(status_code=504, detail="Server busy: Render timeout")
    if cmd.error:
        raise HTTPException(status_code=500, detail=f"Sim Error: {str(cmd.error)}")
    return cmd.result

class SimServer:
    def __init__(self, num_slots):
        self.num_slots = num_slots
        self.cameras = []
        self.rgb_annotators = []
        self.slot_assets = {i: [] for i in range(num_slots)}
        self.asset_root = Path(ASSET_ROOT)
        self.is_ready = False
        self.render_count = 0
        self.black_frame_count = 0
        self.capture_source_counter = {"annotator": 0, "camera": 0, "none": 0}
        self.startup_sanity_ok = False
        self.startup_sanity_msg = "not_run"
        self.block_on_sanity_fail = False
        self.stage_root_identifier = ""
        self.trajectory_history = {i: {'gt': [], 'est': []} for i in range(num_slots)}
        self.asset_counter = 0

    def initialize(self):
        print("[Server] 加载 USD 场景...", flush=True)
        if not Path(USD_SCENE).exists():
            raise FileNotFoundError(f"USD 场景不存在: {USD_SCENE}")
        omni.timeline.get_timeline_interface().stop()
        omni.usd.get_context().open_stage(USD_SCENE)
        for _ in range(20):
            simulation_app.update()
        stage = omni.usd.get_context().get_stage()
        if stage is None:
            raise RuntimeError(f"open_stage 失败: {USD_SCENE}")
        root_layer = stage.GetRootLayer()
        root_id = root_layer.identifier if root_layer is not None else "<none>"
        self.stage_root_identifier = str(root_id)
        print(f"[Server] Stage 已加载: {root_id}", flush=True)

        settings = carb.settings.get_settings()
        settings.set_int("/rtx/pathtracing/spp", 1)
        settings.set_int("/rtx/pathtracing/totalSpp", 1)
        settings.set_int("/rtx/post/aa/op", 0)
        settings.set_float("/rtx/post/tonemap/exposure", cli_args.exposure)
        settings.set_int("/rtx/pathtracing/maxBounces", 0)
        settings.set_bool("/rtx/directLighting/sampledLighting/enabled", False)
        settings.set_bool("/rtx/indirectDiffuse/enabled", False)
        settings.set_bool("/rtx/reflections/enabled", False)
        settings.set_bool("/rtx/translucency/enabled", False)
        settings.set_int("/rtx/hydra/subdivision/refinementLevel", 0)
        
        print(f"[Server] 创建 {self.num_slots} 个相机...", flush=True)
        for i in range(self.num_slots):
            camera_path = f"/World/EvalCam_{i:02d}"
            cam = Camera(prim_path=camera_path, frequency=30, resolution=RESOLUTION)
            cam.initialize()
            cam.set_clipping_range(0.05, 20000.0)
            cam.set_focal_length(1.0)
            
            rp = rep.create.render_product(camera_path, RESOLUTION, name=f"RP_{i:02d}")
            ann = rep.AnnotatorRegistry.get_annotator("rgb")
            ann.attach([rp])
            
            self.cameras.append(cam)
            self.rgb_annotators.append(ann)

        print("[Server] 预热渲染管线...", flush=True)
        for _ in range(5): simulation_app.update()
        for _ in range(3): rep.orchestrator.step(delta_time=0.0, rt_subframes=4)
        self._startup_render_sanity_check()
        self.is_ready = True
        print("[Server] 初始化完成。", flush=True)

    def _set_camera_direct(self, slot_id, pos, quat):
        self.cameras[slot_id].set_world_pose(pos, quat)

    @staticmethod
    def _prepare_rgb_array(rgb):
        if rgb is None:
            return None
        arr = np.asarray(rgb)
        if arr.size == 0:
            return None
        if arr.ndim == 3 and arr.shape[2] >= 3:
            arr = arr[:, :, :3]
        elif arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        else:
            return None

        if np.issubdtype(arr.dtype, np.floating):
            arr = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
            vmax = float(arr.max()) if arr.size else 0.0
            vmin = float(arr.min()) if arr.size else 0.0
            # 兼容不同 Isaac/Replicator 版本：有的返回 [0,1] 浮点图像。
            if vmin >= 0.0 and vmax <= 1.0:
                arr = arr * 255.0
            arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return arr

    def _rgb_stats(self, rgb_arr):
        if rgb_arr is None or rgb_arr.size == 0:
            return {
                "rgb_min": 0,
                "rgb_max": 0,
                "rgb_mean": 0.0,
                "rgb_std": 0.0,
                "nonblack_ratio": 0.0,
                "width": 0,
                "height": 0,
            }
        nonblack_ratio = float(((rgb_arr > int(cli_args.black_pixel_threshold)).any(axis=2)).mean())
        return {
            "rgb_min": int(rgb_arr.min()),
            "rgb_max": int(rgb_arr.max()),
            "rgb_mean": float(rgb_arr.mean()),
            "rgb_std": float(rgb_arr.std()),
            "nonblack_ratio": nonblack_ratio,
            "width": int(rgb_arr.shape[1]),
            "height": int(rgb_arr.shape[0]),
        }

    def _startup_render_sanity_check(self):
        if self.num_slots <= 0:
            self.startup_sanity_ok = False
            self.startup_sanity_msg = "num_slots<=0"
            return
        sid = 0
        probe_pos = [0.0, 0.0, 10.0]
        probe_euler = [0.0, 0.0, 0.0]
        cam_pos, cam_quat = transform_pose(
            probe_pos,
            probe_euler,
            order="xyz",
            mount_rotation=[0.0, 0.0, 180.0],
            preset=str(cli_args.startup_sanity_preset),
        )
        self._set_camera_direct(sid, cam_pos, cam_quat)

        frames = max(1, int(cli_args.startup_self_check_frames))
        best_nonblack = 0.0
        best_max = 0
        frame_stats = []
        dump_dir = None
        if str(cli_args.startup_dump_dir):
            dump_dir = Path(str(cli_args.startup_dump_dir)).resolve()
            dump_dir.mkdir(parents=True, exist_ok=True)
        for _ in range(frames):
            arr, source = self._capture_rgb_with_fallback(sid)
            stats = self._rgb_stats(arr)
            stats["source"] = source
            stats["frame_idx"] = len(frame_stats)
            frame_stats.append(stats)
            best_nonblack = max(best_nonblack, stats["nonblack_ratio"])
            best_max = max(best_max, stats["rgb_max"])
            if dump_dir is not None and arr is not None and arr.size > 0:
                Image.fromarray(arr).save(dump_dir / f"startup_sanity_{len(frame_stats)-1:02d}.png")

        print(
            "[Sanity] startup render stats: "
            f"best_nonblack_ratio={best_nonblack:.6f}, best_max={best_max}, "
            f"threshold={cli_args.startup_min_nonblack_ratio}",
            flush=True,
        )
        if dump_dir is not None:
            payload = {
                "preset": str(cli_args.startup_sanity_preset),
                "frames": frame_stats,
                "best_nonblack_ratio": best_nonblack,
                "best_max": best_max,
                "threshold": float(cli_args.startup_min_nonblack_ratio),
                "black_pixel_threshold": int(cli_args.black_pixel_threshold),
                "stage_root_identifier": self.stage_root_identifier,
                "capture_mode": str(cli_args.capture_mode),
                "pre_capture_updates": int(cli_args.pre_capture_updates),
            }
            with open(dump_dir / "startup_sanity_stats.json", "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            print(f"[Sanity] 启动自检数据已写入: {dump_dir}", flush=True)

        if (best_nonblack < float(cli_args.startup_min_nonblack_ratio) or best_max <= 0):
            msg = (
                "启动渲染自检未通过：检测到黑帧/空帧。"
                f" best_nonblack_ratio={best_nonblack:.6f}, best_max={best_max}"
            )
            self.startup_sanity_ok = False
            self.startup_sanity_msg = msg
            self.block_on_sanity_fail = bool(cli_args.startup_fail_on_black)
            if self.block_on_sanity_fail:
                print(f"[Sanity][ERR] {msg} 已启用 startup-fail-on-black，将拒绝渲染请求。", flush=True)
            else:
                print(f"[Sanity][WARN] {msg}", flush=True)
            return

        self.startup_sanity_ok = True
        self.startup_sanity_msg = "ok"
        self.block_on_sanity_fail = False

    def _encode_rgb(self, rgb):
        arr = self._prepare_rgb_array(rgb)
        if arr is None:
            return {'rgb': "", 'width': 0, 'height': 0}
        img = Image.fromarray(arr)
        buf = BytesIO()
        img.save(buf, format='PNG', optimize=False)
        return {'rgb': base64.b64encode(buf.getvalue()).decode(), 'width': img.width, 'height': img.height}

    def _capture_rgb_from_annotator(self, slot_id):
        try:
            rgb = self.rgb_annotators[slot_id].get_data()
            return self._prepare_rgb_array(rgb)
        except Exception as e:
            print(f"[Capture][WARN] annotator get_data failed slot={slot_id}: {e}", flush=True)
            return None

    def _capture_rgb_from_camera(self, slot_id):
        cam = self.cameras[slot_id]
        # Isaac Sim API versions differ; try multiple read APIs.
        try:
            if hasattr(cam, "get_rgba"):
                rgba = cam.get_rgba()
                arr = self._prepare_rgb_array(rgba)
                if arr is not None:
                    return arr
        except Exception as e:
            print(f"[Capture][WARN] camera.get_rgba failed slot={slot_id}: {e}", flush=True)
        try:
            if hasattr(cam, "get_rgb"):
                rgb = cam.get_rgb()
                arr = self._prepare_rgb_array(rgb)
                if arr is not None:
                    return arr
        except Exception as e:
            print(f"[Capture][WARN] camera.get_rgb failed slot={slot_id}: {e}", flush=True)
        try:
            if hasattr(cam, "get_current_frame"):
                frame = cam.get_current_frame()
                if isinstance(frame, dict):
                    if "rgba" in frame:
                        arr = self._prepare_rgb_array(frame["rgba"])
                        if arr is not None:
                            return arr
                    if "rgb" in frame:
                        arr = self._prepare_rgb_array(frame["rgb"])
                        if arr is not None:
                            return arr
        except Exception as e:
            print(f"[Capture][WARN] camera.get_current_frame failed slot={slot_id}: {e}", flush=True)
        return None

    def _capture_rgb_with_fallback(self, slot_id):
        updates = max(0, int(cli_args.pre_capture_updates))
        for _ in range(updates):
            simulation_app.update()
        rep.orchestrator.step(delta_time=0.0, rt_subframes=1)

        mode = str(cli_args.capture_mode).lower()
        if mode == "annotator":
            arr = self._capture_rgb_from_annotator(slot_id)
            src = "annotator" if arr is not None else "none"
            self.capture_source_counter[src] = self.capture_source_counter.get(src, 0) + 1
            return arr, src
        if mode == "camera":
            arr = self._capture_rgb_from_camera(slot_id)
            src = "camera" if arr is not None else "none"
            self.capture_source_counter[src] = self.capture_source_counter.get(src, 0) + 1
            return arr, src

        # auto: annotator first, fallback to camera API when black/empty.
        arr = self._capture_rgb_from_annotator(slot_id)
        st = self._rgb_stats(arr)
        if arr is not None and st["rgb_max"] > 0 and st["nonblack_ratio"] > 0.0:
            self.capture_source_counter["annotator"] += 1
            return arr, "annotator"
        arr2 = self._capture_rgb_from_camera(slot_id)
        st2 = self._rgb_stats(arr2)
        if arr2 is not None and st2["rgb_max"] > 0 and st2["nonblack_ratio"] > 0.0:
            self.capture_source_counter["camera"] += 1
            return arr2, "camera"
        self.capture_source_counter["none"] += 1
        return arr if arr is not None else arr2, "none"

    def do_batch_render(self, poses_data):
        for p in poses_data:
            sid = p['slot_id']
            if sid < 0 or sid >= self.num_slots:
                raise ValueError(f"slot_id 越界: {sid}, num_slots={self.num_slots}")
            mount_rot = p.get('mount_rotation', [0.0, 0.0, 180.0])
            e_order = p.get('euler_order', 'xyz')
            # 默认与训练/评估数据一致：0205_fix
            preset = p.get('preset', '0205_fix')
            if cli_args.debug_log_poses:
                print(
                    f"[Render] slot={sid} pos={p.get('position')} euler={p.get('euler_rad')} "
                    f"order={e_order} preset={preset}",
                    flush=True,
                )
            cam_pos, cam_quat = transform_pose(p['position'], p['euler_rad'], order=e_order, mount_rotation=mount_rot, preset=preset)
            self._set_camera_direct(sid, cam_pos, cam_quat)

            self.trajectory_history[sid]['est'].append(cam_pos)
            if 'gt_position' in p and p['gt_position']:
                self.trajectory_history[sid]['gt'].append(np.array(p['gt_position']))

        results = []
        for p in poses_data:
            sid = p['slot_id']
            rgb_arr, rgb_source = self._capture_rgb_with_fallback(sid)
            rgb_stats = self._rgb_stats(rgb_arr)
            res = self._encode_rgb(rgb_arr)
            res['slot_id'] = sid
            res['metrics'] = {}
            use_rgb_metrics = bool(cli_args.attach_rgb_metrics and not cli_args.no_attach_rgb_metrics)
            if use_rgb_metrics:
                res['metrics'].update(rgb_stats)
                res['metrics']['rgb_source'] = rgb_source
            if rgb_stats["rgb_max"] <= 0:
                self.black_frame_count += 1
                if self.black_frame_count <= 10 or self.black_frame_count % 100 == 0:
                    print(
                        f"[Render][WARN] 黑帧: count={self.black_frame_count} slot={sid} "
                        f"preset={p.get('preset', '0205_fix')} pos={p.get('position')} "
                        f"euler={p.get('euler_rad')}",
                        flush=True,
                    )
            gt = self.trajectory_history[sid]['gt']
            est = self.trajectory_history[sid]['est']
            if len(gt) > 0 and len(gt) == len(est):
                res['metrics']['ate_rmse'] = TrajectoryMetrics.compute_ate(gt, est)
            results.append(res)
        self.render_count += len(poses_data)
        return results

    def do_batch_reset(self, slot_configs):
        for cfg in slot_configs:
            sid = cfg['slot_id']
            if sid < 0 or sid >= self.num_slots:
                raise ValueError(f"slot_id 越界: {sid}, num_slots={self.num_slots}")
            self._clear_slot_assets(sid)
            self.trajectory_history[sid] = {'gt': [], 'est': []}
        simulation_app.update()
        for cfg in slot_configs:
            if cfg.get('instruction') and cfg.get('target_position'):
                ok = self._load_asset_for_slot(cfg['slot_id'], cfg['instruction'], cfg['target_position'])
                if not ok:
                    print(
                        f"[Reset][WARN] 资产未加载: slot={cfg['slot_id']} "
                        f"instruction={cfg.get('instruction')} target={cfg.get('target_position')}",
                        flush=True,
                    )
        simulation_app.update()
        for cfg in slot_configs:
            mount_rot = cfg.get('mount_rotation', [0.0, 0.0, 180.0])
            e_order = cfg.get('euler_order', 'xyz')
            # 默认与训练/评估数据一致：0205_fix
            preset = cfg.get('preset', '0205_fix')
            cam_pos, cam_quat = transform_pose(cfg['position'], cfg['euler_rad'], order=e_order, mount_rotation=mount_rot, preset=preset)
            self._set_camera_direct(cfg['slot_id'], cam_pos, cam_quat)
        for _ in range(2): rep.orchestrator.step(delta_time=0.0, rt_subframes=2)
        return {'status': 'ok'}

    def _parse_asset_type(self, instruction):
        s = instruction.lower()
        mapping = {"dog": "dog", "car": "car", "vehicle": "car", "person": "man", "man": "man", "tree": "tree"}
        for k, v in mapping.items():
            if k in s: return v
        return None

    def _load_asset_for_slot(self, slot_id, instruction, position):
        atype = self._parse_asset_type(instruction)
        if not atype:
            return False
        fs = glob.glob(str(self.asset_root / f"{atype}*.usd"))
        if not fs:
            print(f"[Asset][WARN] 未找到资产: type={atype}, root={self.asset_root}", flush=True)
            return False
        usd = str(random.choice(fs))
        self.asset_counter += 1
        pp = f"/World/SlotAsset_S{slot_id:02d}_{self.asset_counter:04d}"
        try:
            define_prim(pp, "Xform")
            stage = get_current_stage()
            prim = stage.GetPrimAtPath(pp)
            prim.GetReferences().AddReference(usd)
            xf = UsdGeom.Xformable(prim)
            xf.ClearXformOpOrder()
            xf.AddTranslateOp().Set(Gf.Vec3f(float(position[0]), float(position[1]), 0.0))
            self.slot_assets[slot_id].append(pp)
            return True
        except Exception as e:
            print(f"[Asset][ERR] 加载失败: usd={usd} slot={slot_id} err={e}", flush=True)
            return False

    def _clear_slot_assets(self, slot_id):
        for p in self.slot_assets.get(slot_id, []):
            try: delete_prim(p)
            except: pass
        self.slot_assets[slot_id] = []

    def do_health(self):
        return {
            "status": "ok" if self.is_ready else "loading",
            "render_count": self.render_count,
            "black_frame_count": self.black_frame_count,
            "capture_mode": str(cli_args.capture_mode),
            "capture_source_counter": self.capture_source_counter,
            "startup_sanity_ok": self.startup_sanity_ok,
            "startup_sanity_msg": self.startup_sanity_msg,
            "block_on_sanity_fail": self.block_on_sanity_fail,
            "stage_root_identifier": self.stage_root_identifier,
            "queue_depth": cmd_queue.qsize(),
            "num_slots": self.num_slots,
        }

    def shutdown(self):
        print("[Server] 清理场景资产...", flush=True)
        for i in range(self.num_slots):
            self._clear_slot_assets(i)
        omni.timeline.get_timeline_interface().stop()
        simulation_app.update()

sim = SimServer(cli_args.num_slots)

app = FastAPI(title="Isaac Sim Batch Renderer Final")

class PoseModel(BaseModel):
    slot_id: int
    position: List[float]
    euler_rad: List[float]
    mount_rotation: Optional[List[float]] = [0.0, 0.0, 180.0]
    euler_order: Optional[str] = "xyz"
    preset: Optional[str] = "0205_fix"
    gt_position: Optional[List[float]] = None

class RenderReq(BaseModel):
    poses: List[PoseModel]

class ResetSlot(BaseModel):
    slot_id: int
    position: List[float]
    euler_rad: List[float]
    mount_rotation: Optional[List[float]] = [0.0, 0.0, 180.0]
    euler_order: Optional[str] = "xyz"
    preset: Optional[str] = "0205_fix"
    instruction: Optional[str] = None
    target_position: Optional[List[float]] = None

class ResetReq(BaseModel):
    slots: List[ResetSlot]

@app.get("/health")
async def api_health():
    return sim.do_health()

@app.post("/batch_render")
async def api_batch_render(req: RenderReq):
    if sim.block_on_sanity_fail:
        raise HTTPException(status_code=503, detail=f"Render blocked: {sim.startup_sanity_msg}")
    data = [p.model_dump() for p in req.poses]
    return await run_on_main_async(sim.do_batch_render, data, timeout=30.0)

@app.post("/batch_reset")
async def api_batch_reset(req: ResetReq):
    if sim.block_on_sanity_fail:
        raise HTTPException(status_code=503, detail=f"Reset blocked: {sim.startup_sanity_msg}")
    data = [s.model_dump() for s in req.slots]
    return await run_on_main_async(sim.do_batch_reset, data, timeout=45.0)

def start_uvicorn():
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    config = uvicorn.Config(app, host="0.0.0.0", port=cli_args.port, log_level="warning")
    server = uvicorn.Server(config)
    try:
        loop.run_until_complete(server.serve())
    except Exception as e:
        print(f"[Server] HTTP 线程异常: {e}")
    finally:
        loop.close()

def main():
    sim.initialize()

    t_server = threading.Thread(target=start_uvicorn, daemon=True)
    t_server.start()
    print(f"[Server] FastAPI 已在端口 {cli_args.port} 启动。", flush=True)

    try:
        while simulation_app.is_running():
            while not cmd_queue.empty():
                try:
                    cmd = cmd_queue.get_nowait()
                    cmd.execute()
                except queue.Empty: break
            
            simulation_app.update()
            time.sleep(0.001) 

    except KeyboardInterrupt:
        print("\n[Server] 接收到退出信号，正在安全关闭...", flush=True)
    finally:
        try: sim.shutdown()
        except: pass
        simulation_app.close()

if __name__ == "__main__":
    main()

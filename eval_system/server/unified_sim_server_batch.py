#!/usr/bin/env python3
"""
批量渲染 Isaac Sim 评估服务器
==============================
在原有服务器基础上支持 N 个相机并行渲染，用于加速闭环评估。

核心改进：
  1. 启动时创建 N 个独立 Camera + RenderProduct + Annotator
  2. /batch_render: 一次 orchestrator.step() 同时渲染 N 个视角
  3. /batch_reset: 按 slot 管理资产和相机位姿
  4. 保留原有 /render, /reset, /health 端点向后兼容

用法：
  /home/user/isaacsim-5.1.0/python.sh unified_sim_server_batch.py --port 8082 --num-slots 4
"""

import sys, os, time, json, base64, threading, traceback, queue, argparse
import numpy as np
from io import BytesIO
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
import glob, random
from PIL import Image

# =====================================================================
# 命令行参数（必须在 Isaac Sim 启动前解析）
# =====================================================================
parser = argparse.ArgumentParser(description='批量渲染 Isaac Sim 服务器')
parser.add_argument('--port', type=int, default=8082, help='HTTP 端口')
parser.add_argument('--num-slots', type=int, default=4, help='并行渲染槽位数')
cli_args, _ = parser.parse_known_args()

# =====================================================================
# Isaac Sim 引擎启动
# =====================================================================
print(f"[Server] 正在启动 Isaac Sim（无头模式，{cli_args.num_slots} 个渲染槽位）...", flush=True)
from isaacsim import SimulationApp
simulation_app = SimulationApp({
    "headless": True,
    "renderer": "RayTracedLighting",
    "width": 1920,
    "height": 1080
})
print("[Server] Isaac Sim 已启动。", flush=True)

import omni.timeline
import omni.usd
import carb.settings
import omni.replicator.core as rep
from pxr import UsdGeom, Gf
from omni.isaac.core.utils.prims import define_prim, delete_prim, get_current_stage
from scipy.spatial.transform import Rotation
from isaacsim.sensors.camera.camera import Camera

# =====================================================================
# 全局配置
# =====================================================================
USD_SCENE = "/home/user/export/Demo_Environment1.usda"
ASSET_ROOT = "/home/user/vla/starVLA/eval_system/new_asset"
RESOLUTION = (224, 224)
CAMERA_OFFSET = np.array([0.3, 0.0, 0.0])
CAMERA_ROTATION_DEG = np.array([0.0, 0.0, 180.0])

# =====================================================================
# 命令队列
# =====================================================================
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
        self.done.set()

    def wait(self, timeout=120):
        self.done.wait(timeout=timeout)
        if self.error:
            raise self.error
        return self.result

def run_on_main(func, *args, timeout=120, **kwargs):
    cmd = Command(func, args, kwargs)
    cmd_queue.put(cmd)
    return cmd.wait(timeout=timeout)

# =====================================================================
# 坐标变换（与原服务器相同）
# =====================================================================
def data_to_sim_camera_pose(body_pos_data, body_euler_data, euler_order='xyz',
                            mount_rotation=None, preset='0205_fix'):
    """修正版: 使用 camera_pose 统一模块替代旧的 buggy 变换"""
    try:
        from camera_pose import compute_camera_pose_from_euler, wxyz_to_xyzw
    except ImportError:
        import sys as _sys
        _sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from camera_pose import compute_camera_pose_from_euler, wxyz_to_xyzw

    cam_rot = mount_rotation if mount_rotation is not None else CAMERA_ROTATION_DEG.tolist()
    camera_position, cam_quat_wxyz = compute_camera_pose_from_euler(
        body_pos_data, body_euler_data,
        euler_order=euler_order,
        camera_offset=CAMERA_OFFSET,
        camera_rotation_deg=cam_rot,
        preset=preset,
    )
    camera_quat_xyzw = wxyz_to_xyzw(cam_quat_wxyz)
    return camera_position, camera_quat_xyzw

# =====================================================================
# 批量渲染服务器
# =====================================================================
class SimServer:
    def __init__(self, num_slots):
        self.num_slots = num_slots
        self.cameras = []
        self.rgb_annotators = []
        self.render_products = []
        # 按 slot 追踪已加载的资产
        self.slot_assets = {i: [] for i in range(num_slots)}
        self.asset_counter = 0
        self.asset_root = Path(ASSET_ROOT)
        self.is_ready = False
        self.render_count = 0

    def initialize(self):
        print("[Server] 正在加载 USD 场景...", flush=True)
        omni.timeline.get_timeline_interface().stop()
        omni.usd.get_context().open_stage(USD_SCENE)
        for _ in range(10):
            simulation_app.update()

        settings = carb.settings.get_settings()
        settings.set_int("/rtx/pathtracing/spp", 1)
        settings.set_int("/rtx/pathtracing/totalSpp", 1)
        settings.set_int("/rtx/post/aa/op", 0)
        settings.set_float("/rtx/post/tonemap/exposure", 1.0)
        settings.set_int("/rtx/pathtracing/maxBounces", 0)
        settings.set_bool("/rtx/directLighting/sampledLighting/enabled", False)
        settings.set_bool("/rtx/indirectDiffuse/enabled", False)
        settings.set_bool("/rtx/reflections/enabled", False)
        settings.set_bool("/rtx/translucency/enabled", False)
        settings.set_int("/rtx/hydra/subdivision/refinementLevel", 0)

        # 创建 N 个相机 + 渲染管线
        print(f"[Server] 正在创建 {self.num_slots} 个相机...", flush=True)
        for i in range(self.num_slots):
            camera_path = f"/World/EvalCam_{i:02d}"
            cam = Camera(
                prim_path=camera_path,
                frequency=10,
                resolution=RESOLUTION
            )
            cam.initialize()
            cam.set_clipping_range(0.05, 20000.0)
            cam.set_focal_length(1.0)

            rp = rep.create.render_product(camera_path, RESOLUTION, name=f"RP_Eval_{i:02d}")
            ann = rep.AnnotatorRegistry.get_annotator("rgb")
            ann.attach([rp])

            self.cameras.append(cam)
            self.render_products.append(rp)
            self.rgb_annotators.append(ann)

        print("[Server] 正在预热渲染器...", flush=True)
        for _ in range(10):
            simulation_app.update()
        for _ in range(5):
            rep.orchestrator.step(delta_time=0.0, rt_subframes=4)

        self.is_ready = True
        print(f"[Server] 就绪。{self.num_slots} 个渲染槽位可用。", flush=True)

    # ----- 相机操作 -----
    def _set_camera_n(self, slot_id, body_pos, body_euler):
        cam_pos, cam_quat = data_to_sim_camera_pose(body_pos, body_euler)
        self.cameras[slot_id].set_world_pose(
            np.array(cam_pos, dtype=np.float64),
            np.array(cam_quat, dtype=np.float64)
        )

    def _encode_rgb(self, rgb):
        if rgb is not None and rgb.size > 0:
            if rgb.ndim == 3 and rgb.shape[2] == 4:
                rgb = rgb[:, :, :3]
            img = Image.fromarray(rgb.astype(np.uint8))
            mn, mx, mean = int(rgb.min()), int(rgb.max()), float(rgb.mean())
        else:
            img = Image.new('RGB', RESOLUTION, (0, 0, 0))
            mn, mx, mean = 0, 0, 0.0
        buf = BytesIO()
        img.save(buf, format='PNG')
        return {
            'rgb': base64.b64encode(buf.getvalue()).decode(),
            'width': img.width, 'height': img.height,
            'stats': {'min': mn, 'max': mx, 'mean': round(mean, 2)}
        }

    # ----- 资产管理（按 slot）-----
    def _parse_asset_type(self, instruction):
        s = instruction.lower()
        for k, v in [("dog", "dog"), ("car", "car"), ("vehicle", "car"),
                      ("person", "man"), ("people", "man"), ("man", "man"),
                      ("woman", "man"), ("human", "man")]:
            if k in s:
                return v
        return None

    def _load_asset_for_slot(self, slot_id, instruction, position):
        atype = self._parse_asset_type(instruction)
        if not atype:
            return False
        fs = glob.glob(str(self.asset_root / f"{atype}*.usd"))
        if not fs:
            return False
        usd = Path(random.choice(fs))
        self.asset_counter += 1
        pp = f"/World/SlotAsset_S{slot_id:02d}_{self.asset_counter:04d}"
        pos = (float(position[0]), -float(position[1]), 0.0)
        try:
            define_prim(pp, "Xform")
            stage = get_current_stage()
            prim = stage.GetPrimAtPath(pp)
            prim.GetReferences().AddReference(str(usd))
            xf = UsdGeom.Xformable(prim)
            xf.ClearXformOpOrder()
            xf.AddTranslateOp().Set(Gf.Vec3f(*pos))
            xf.AddScaleOp().Set(Gf.Vec3f(1, 1, 1))
            self.slot_assets[slot_id].append(pp)
            return True
        except Exception as e:
            print(f"[资产] slot {slot_id} 加载错误: {e}", flush=True)
            return False

    def _clear_slot_assets(self, slot_id):
        for p in self.slot_assets.get(slot_id, []):
            try:
                delete_prim(p)
            except:
                pass
        self.slot_assets[slot_id] = []

    # ----- 批量渲染 -----
    def do_batch_render(self, poses):
        """
        一次 step 渲染多个相机。
        Args: poses = [{"slot_id": int, "position": [x,y,z], "euler_rad": [r,p,y]}, ...]
        Returns: 对应的图像列表
        """
        for p in poses:
            self._set_camera_n(p['slot_id'], np.array(p['position']), np.array(p['euler_rad']))

        rep.orchestrator.step(delta_time=0.0, rt_subframes=1)

        results = []
        need_retry = False
        for p in poses:
            rgb = self.rgb_annotators[p['slot_id']].get_data()
            if rgb is None or rgb.size == 0 or rgb.max() == 0:
                need_retry = True
                break
            results.append(self._encode_rgb(rgb))

        if need_retry:
            rep.orchestrator.step(delta_time=0.0, rt_subframes=4)
            results = []
            for p in poses:
                rgb = self.rgb_annotators[p['slot_id']].get_data()
                results.append(self._encode_rgb(rgb))

        self.render_count += len(poses)
        return results

    # ----- 批量重置 -----
    def do_batch_reset(self, slot_configs):
        """
        按 slot 重置资产并预热相机。
        Args: slot_configs = [{"slot_id": int, "position": [...], "euler_rad": [...],
                               "instruction": str|None, "target_position": [...]|None}, ...]
        """
        for cfg in slot_configs:
            sid = cfg['slot_id']
            self._clear_slot_assets(sid)
        for _ in range(2):
            simulation_app.update()

        for cfg in slot_configs:
            sid = cfg['slot_id']
            inst = cfg.get('instruction')
            tpos = cfg.get('target_position')
            if inst and tpos is not None:
                self._load_asset_for_slot(sid, inst, np.array(tpos))
        for _ in range(2):
            simulation_app.update()

        for cfg in slot_configs:
            self._set_camera_n(cfg['slot_id'], np.array(cfg['position']), np.array(cfg['euler_rad']))
        for _ in range(2):
            rep.orchestrator.step(delta_time=0.0, rt_subframes=2)

        return {'status': 'ok', 'reset_slots': [c['slot_id'] for c in slot_configs]}

    # ----- 兼容旧接口 -----
    def do_render(self, body_pos, body_euler):
        self._set_camera_n(0, body_pos, body_euler)
        rep.orchestrator.step(delta_time=0.0, rt_subframes=1)
        rgb = self.rgb_annotators[0].get_data()
        if rgb is None or rgb.size == 0:
            rep.orchestrator.step(delta_time=0.0, rt_subframes=4)
            rgb = self.rgb_annotators[0].get_data()
        self.render_count += 1
        return self._encode_rgb(rgb)

    def do_reset(self, body_pos, body_euler, instruction=None, target_pos=None):
        self._clear_slot_assets(0)
        for _ in range(2):
            simulation_app.update()
        if instruction and target_pos is not None:
            self._load_asset_for_slot(0, instruction, target_pos)
            for _ in range(3):
                simulation_app.update()
        self._set_camera_n(0, body_pos, body_euler)
        for _ in range(3):
            rep.orchestrator.step(delta_time=0.0, rt_subframes=2)
        return {'status': 'ok'}

    def do_health(self):
        return {
            'status': 'ok' if self.is_ready else 'not_ready',
            'render_count': self.render_count,
            'num_slots': self.num_slots
        }

sim = SimServer(cli_args.num_slots)

# =====================================================================
# HTTP Handler
# =====================================================================
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/health':
            self._json(sim.do_health())
        else:
            self.send_error(404)

    def do_POST(self):
        data = self._read()
        try:
            if self.path == '/batch_render':
                self._json(run_on_main(sim.do_batch_render, data['poses'], timeout=30))
            elif self.path == '/batch_reset':
                self._json(run_on_main(sim.do_batch_reset, data['slots'], timeout=30))
            elif self.path == '/render':
                self._json(run_on_main(
                    sim.do_render, np.array(data['position']), np.array(data['euler_rad']), timeout=30))
            elif self.path == '/reset':
                tp = np.array(data['target_position']) if data.get('target_position') else None
                self._json(run_on_main(
                    sim.do_reset, np.array(data['position']), np.array(data['euler_rad']),
                    data.get('instruction'), tp, timeout=30))
            else:
                self.send_error(404)
        except Exception as e:
            traceback.print_exc()
            self._json({'error': str(e)}, 500)

    def _read(self):
        n = int(self.headers.get('Content-Length', 0))
        return json.loads(self.rfile.read(n).decode()) if n > 0 else {}

    def _json(self, data, code=200):
        b = json.dumps(data).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def log_message(self, *a):
        pass

# =====================================================================
# 主循环
# =====================================================================
def main():
    sim.initialize()
    httpd = HTTPServer(('0.0.0.0', cli_args.port), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    print(f"[Server] HTTP 服务已启动，端口 {cli_args.port}，{cli_args.num_slots} 槽位", flush=True)

    try:
        while True:
            while True:
                try:
                    cmd_queue.get_nowait().execute()
                except queue.Empty:
                    break
            simulation_app.update()
            time.sleep(0.01)
    except KeyboardInterrupt:
        print("\n[Server] 正在关闭...", flush=True)
        httpd.shutdown()
        simulation_app.close()

if __name__ == "__main__":
    main()

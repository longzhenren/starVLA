#!/usr/bin/env python3
"""
Isaac Sim 高并发批量渲染服务器 (FastAPI 版)
=========================================
解决原版 HTTP Server 卡死问题，支持异步请求排队与并发处理。

依赖:
  pip install fastapi uvicorn pydantic scipy

用法:
  /home/user/isaacsim-5.1.0/python.sh unified_sim_server_fastapi.py --port 8082 --num-slots 4
"""

import sys, os, time, json, base64, threading, traceback, queue, argparse, asyncio
import numpy as np
from io import BytesIO
from pathlib import Path
import glob, random
from PIL import Image
from typing import List, Optional, Dict, Any

# =====================================================================
# 0. 依赖检查与参数解析
# =====================================================================
try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel
    import uvicorn
except ImportError:
    print("[Error] 请先安装 fastapi 和 uvicorn: pip install fastapi uvicorn")
    sys.exit(1)

parser = argparse.ArgumentParser(description='Isaac Sim FastAPI Server')
parser.add_argument('--port', type=int, default=8082, help='HTTP 端口')
parser.add_argument('--num-slots', type=int, default=4, help='并行渲染槽位数')
# 解析参数时忽略 Isaac Sim 自身的参数干扰
cli_args, unknown = parser.parse_known_args()

# =====================================================================
# 1. 启动 Isaac Sim (必须在其他 omni 库导入前)
# =====================================================================
print(f"[Server] 正在启动 Isaac Sim (FastAPI Mode, Slots={cli_args.num_slots})...", flush=True)
from isaacsim import SimulationApp
simulation_app = SimulationApp({
    "headless": True,
    "renderer": "RayTracedLighting",
    "width": 1920,
    "height": 1080
})

# Isaac Sim 启动后才能导入这些库
import omni.timeline
import omni.usd
import carb.settings
import omni.replicator.core as rep
from pxr import UsdGeom, Gf
from omni.isaac.core.utils.prims import define_prim, delete_prim, get_current_stage
from scipy.spatial.transform import Rotation
from isaacsim.sensors.camera.camera import Camera

# =====================================================================
# 2. 全局配置
# =====================================================================
USD_SCENE = "/home/user/export/Demo_Environment1.usda"
ASSET_ROOT = "/home/user/vla/starVLA/eval_system/new_asset"
RESOLUTION = (224, 224)
CAMERA_OFFSET = np.array([0.3, 0.0, 0.0])
CAMERA_ROTATION_DEG = np.array([0.0, 0.0, 180.0])

# =====================================================================
# 3. 线程安全的命令队列系统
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
        finally:
            self.done.set()

async def run_on_main_async(func, *args, timeout=30.0, **kwargs):
    """将任务放入队列，并异步等待主线程执行完毕"""
    cmd = Command(func, args, kwargs)
    cmd_queue.put(cmd)
    
    # 使用 asyncio 在不阻塞 Uvicorn 的情况下等待 Event
    loop = asyncio.get_running_loop()
    try:
        # run_in_executor 让 threading.Event.wait 在线程池中运行，不阻塞 async loop
        await loop.run_in_executor(None, cmd.done.wait, timeout)
    except Exception:
        pass # 超时处理在下面

    if not cmd.done.is_set():
        raise HTTPException(status_code=504, detail="Server busy: Render timeout")
    
    if cmd.error:
        raise HTTPException(status_code=500, detail=f"Sim Error: {str(cmd.error)}")
    
    return cmd.result

# =====================================================================
# 4. 核心逻辑 (SimServer)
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

class SimServer:
    def __init__(self, num_slots):
        self.num_slots = num_slots
        self.cameras = []
        self.rgb_annotators = []
        self.render_products = []
        self.slot_assets = {i: [] for i in range(num_slots)}
        self.asset_counter = 0
        self.asset_root = Path(ASSET_ROOT)
        self.is_ready = False
        self.render_count = 0

    def initialize(self):
        print("[Server] 加载 USD 场景...", flush=True)
        omni.timeline.get_timeline_interface().stop()
        omni.usd.get_context().open_stage(USD_SCENE)
        for _ in range(10): simulation_app.update()

        # 渲染设置优化
        settings = carb.settings.get_settings()
        settings.set_int("/rtx/pathtracing/spp", 1)
        settings.set_int("/rtx/pathtracing/totalSpp", 1)
        settings.set_int("/rtx/post/aa/op", 0)
        
        # 初始化 N 个相机
        print(f"[Server] 创建 {self.num_slots} 个相机...", flush=True)
        for i in range(self.num_slots):
            camera_path = f"/World/EvalCam_{i:02d}"
            cam = Camera(prim_path=camera_path, frequency=10, resolution=RESOLUTION)
            cam.initialize()
            cam.set_clipping_range(0.05, 20000.0)
            
            rp = rep.create.render_product(camera_path, RESOLUTION, name=f"RP_Eval_{i:02d}")
            ann = rep.AnnotatorRegistry.get_annotator("rgb")
            ann.attach([rp])
            
            self.cameras.append(cam)
            self.render_products.append(rp)
            self.rgb_annotators.append(ann)

        print("[Server] 预热渲染管线...", flush=True)
        for _ in range(5): simulation_app.update()
        for _ in range(3): rep.orchestrator.step(delta_time=0.0, rt_subframes=4)
        self.is_ready = True
        print("[Server] 初始化完成。", flush=True)

    def _set_camera_n(self, slot_id, body_pos, body_euler):
        cam_pos, cam_quat = data_to_sim_camera_pose(body_pos, body_euler)
        self.cameras[slot_id].set_world_pose(cam_pos, cam_quat)

    def _encode_rgb(self, rgb):
        # 优化：处理空数据
        if rgb is None or rgb.size == 0:
            return {'rgb': "", 'width': 0, 'height': 0, 'stats': {}}
            
        if rgb.ndim == 3 and rgb.shape[2] == 4:
            rgb = rgb[:, :, :3]
            
        # 转换为 PIL Image
        img = Image.fromarray(rgb.astype(np.uint8))
        buf = BytesIO()
        img.save(buf, format='PNG', optimize=False) # optimize=False 提升编码速度
        
        return {
            'rgb': base64.b64encode(buf.getvalue()).decode(),
            'width': img.width, 'height': img.height,
            'stats': {'mean': round(float(rgb.mean()), 2)}
        }

    # ----- 核心业务逻辑 -----
    
    def do_batch_render(self, poses_data):
        # 1. 设置位姿
        for p in poses_data:
            self._set_camera_n(p['slot_id'], p['position'], p['euler_rad'])

        # 2. 触发渲染 (关键步骤)
        rep.orchestrator.step(delta_time=0.0, rt_subframes=1)

        # 3. 获取数据 & 简单的重试机制
        results = []
        retry = False
        
        # 第一次尝试获取
        temp_data = []
        for p in poses_data:
            rgb = self.rgb_annotators[p['slot_id']].get_data()
            if rgb is None or rgb.size == 0 or rgb.max() == 0:
                retry = True
            temp_data.append(rgb)

        if retry:
            rep.orchestrator.step(delta_time=0.0, rt_subframes=4)
            temp_data = []
            for p in poses_data:
                temp_data.append(self.rgb_annotators[p['slot_id']].get_data())

        # 4. 编码 (依然在主线程做，避免传递大数组的开销，但为了性能可考虑移出)
        for rgb in temp_data:
            results.append(self._encode_rgb(rgb))

        self.render_count += len(poses_data)
        return results

    def do_batch_reset(self, slot_configs):
        # 清理资产
        for cfg in slot_configs:
            self._clear_slot_assets(cfg['slot_id'])
        simulation_app.update()

        # 加载新资产
        for cfg in slot_configs:
            if cfg.get('instruction') and cfg.get('target_position'):
                self._load_asset_for_slot(cfg['slot_id'], cfg['instruction'], cfg['target_position'])
        simulation_app.update()

        # 设置相机
        for cfg in slot_configs:
            self._set_camera_n(cfg['slot_id'], cfg['position'], cfg['euler_rad'])
        
        # 刷新物理和渲染
        for _ in range(2): rep.orchestrator.step(delta_time=0.0, rt_subframes=2)
        return {'status': 'ok'}

    # 辅助函数
    def _parse_asset_type(self, instruction):
        s = instruction.lower()
        mapping = {"dog": "dog", "car": "car", "vehicle": "car", "person": "man", "man": "man"}
        for k, v in mapping.items():
            if k in s: return v
        return None

    def _load_asset_for_slot(self, slot_id, instruction, position):
        atype = self._parse_asset_type(instruction)
        if not atype: return False
        fs = glob.glob(str(self.asset_root / f"{atype}*.usd"))
        if not fs: return False
        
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
            xf.AddTranslateOp().Set(Gf.Vec3f(float(position[0]), -float(position[1]), 0.0))
            self.slot_assets[slot_id].append(pp)
            return True
        except: return False

    def _clear_slot_assets(self, slot_id):
        for p in self.slot_assets.get(slot_id, []):
            try: delete_prim(p)
            except: pass
        self.slot_assets[slot_id] = []

    def do_health(self):
        return {
            "status": "ok" if self.is_ready else "loading",
            "render_count": self.render_count,
            "queue_depth": cmd_queue.qsize()
        }

sim = SimServer(cli_args.num_slots)

# =====================================================================
# 5. FastAPI 应用定义 (Pydantic Models)
# =====================================================================
app = FastAPI(title="Isaac Sim Batch Renderer")

class PoseModel(BaseModel):
    slot_id: int
    position: List[float]
    euler_rad: List[float]

class RenderReq(BaseModel):
    poses: List[PoseModel]

class ResetSlot(BaseModel):
    slot_id: int
    position: List[float]
    euler_rad: List[float]
    instruction: Optional[str] = None
    target_position: Optional[List[float]] = None

class ResetReq(BaseModel):
    slots: List[ResetSlot]

# ----- 路由 -----

@app.get("/health")
async def api_health():
    # 简单的直接返回，不需要排队
    return sim.do_health()

@app.post("/batch_render")
async def api_batch_render(req: RenderReq):
    # 使用 model_dump() 替代 dict()
    data = [p.model_dump() for p in req.poses]
    return await run_on_main_async(sim.do_batch_render, data, timeout=30.0)

@app.post("/batch_reset")
async def api_batch_reset(req: ResetReq):
    # 使用 model_dump() 替代 dict()
    data = [s.model_dump() for s in req.slots]
    return await run_on_main_async(sim.do_batch_reset, data, timeout=45.0)

# ----- 兼容旧接口 -----
class LegacyRender(BaseModel):
    position: List[float]
    euler_rad: List[float]

@app.post("/render")
async def api_render_legacy(req: LegacyRender):
    # 包装成 batch 格式调用，减少代码重复
    pose = {"slot_id": 0, "position": req.position, "euler_rad": req.euler_rad}
    results = await run_on_main_async(sim.do_batch_render, [pose], timeout=30.0)
    return results[0] if results else {}

class LegacyReset(BaseModel):
    position: List[float]
    euler_rad: List[float]
    instruction: Optional[str] = None
    target_position: Optional[List[float]] = None

@app.post("/reset")
async def api_reset_legacy(req: LegacyReset):
    slot_cfg = {
        "slot_id": 0,
        "position": req.position,
        "euler_rad": req.euler_rad,
        "instruction": req.instruction,
        "target_position": req.target_position
    }
    return await run_on_main_async(sim.do_batch_reset, [slot_cfg], timeout=30.0)

# =====================================================================
# 6. 主程序入口
# =====================================================================
def start_uvicorn():
    # 手动创建专属于该线程的事件循环
    # 绕过 Uvicorn 的 loop_factory 自动加载机制
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    config = uvicorn.Config(
        app, 
        host="0.0.0.0", 
        port=cli_args.port, 
        log_level="warning"
        # 这里不需要设 loop 参数了，因为我们下面直接跑 serve()
    )
    server = uvicorn.Server(config)

    # 关键修改：直接运行 serve() 协程，而不是调用 server.run()
    # 这样避免了 uvicorn 去尝试导入不存在的 asyncio_loop_factory
    try:
        loop.run_until_complete(server.serve())
    except Exception as e:
        print(f"[Server] HTTP 线程异常: {e}")
    finally:
        loop.close()

def main():
    # 1. 初始化仿真环境
    sim.initialize()

    # 2. 在子线程启动 FastAPI
    t_server = threading.Thread(target=start_uvicorn, daemon=True)
    t_server.start()
    print(f"[Server] FastAPI 已在端口 {cli_args.port} 启动。", flush=True)

    # 3. 主循环 (专心处理渲染和物理)
    try:
        while simulation_app.is_running():
            # 这里的逻辑是：每一帧先处理完所有积压的命令，再推演一步仿真
            # 这样可以保证渲染请求来了立即响应
            while not cmd_queue.empty():
                try:
                    cmd = cmd_queue.get_nowait()
                    cmd.execute()
                except queue.Empty:
                    break
            
            # 推进仿真
            simulation_app.update()
            
            # 极短的 sleep 让出 CPU 给 HTTP 线程解析 JSON
            # 如果渲染负载很高，这个 sleep 可以去掉
            time.sleep(0.001) 

    except KeyboardInterrupt:
        print("[Server] Stopping...", flush=True)
        simulation_app.close()

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
统一 Isaac Sim 评估服务器 v4
=============================
本脚本启动一个无头（headless）的 Isaac Sim 实例，通过 HTTP 接口对外提供
无人机视角的渲染服务，用于闭环评估。

核心功能：
  1. 加载 USD 场景并初始化相机
  2. 接受 /render 请求：设置相机位姿 → 渲染 → 返回 PNG 图像（Base64）
  3. 接受 /reset 请求：清除临时资产 → 可选加载目标物体 → 预热渲染
  4. 接受 /health 请求：返回服务器就绪状态和已渲染帧数

坐标变换说明：
  评估数据采集时 y_sign_flipped=True（即 y 坐标被翻转），因此从数据坐标
  转换到 Isaac Sim 渲染坐标需要做 flip_y=False 变换：
    - 位置: [x, -y, z]（取消 y 翻转）
    - 四元数: [w, -qx, qy, -qz]（与 batch_collector_v6.py 的变换一致）

使用方式：
  在 isaacsim conda 环境下运行：
    python unified_sim_server.py [端口号，默认 8082]
"""

import sys, os, time, json, base64, threading, traceback, queue
import numpy as np
from io import BytesIO
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
import glob, random
from PIL import Image

# =====================================================================
# Isaac Sim 引擎启动
# =====================================================================
# 必须在导入其他 Omniverse 模块之前启动 SimulationApp
# headless=True: 不创建 GUI 窗口，适合服务器环境
# renderer=RayTracedLighting: 使用光线追踪渲染器以获得更真实的光照效果
print("[Server] 正在启动 Isaac Sim（无头模式）...", flush=True)
from isaacsim import SimulationApp
simulation_app = SimulationApp({
    "headless": True,             # 无头模式，无 GUI
    "renderer": "RayTracedLighting",  # 光线追踪渲染
    "width": 1920,                # 渲染窗口宽度（内部分辨率）
    "height": 1080                # 渲染窗口高度（内部分辨率）
})
print("[Server] Isaac Sim 已启动。", flush=True)

# ── 导入 Omniverse 子模块（必须在 SimulationApp 启动后） ─────────────
import omni.timeline           # 时间线控制（播放/暂停）
import omni.usd                # USD 场景加载
import carb.settings           # Carbonite 设置系统（渲染参数调节）
import omni.replicator.core as rep  # Replicator：合成数据渲染管线
from pxr import UsdGeom, Gf    # USD 几何操作和数学类型
from omni.isaac.core.utils.prims import define_prim, delete_prim, get_current_stage
from scipy.spatial.transform import Rotation  # 旋转变换工具
from isaacsim.sensors.camera.camera import Camera  # Isaac Sim 相机传感器

# =====================================================================
# 全局配置
# =====================================================================
DEFAULT_PORT = 8082           # HTTP 服务默认端口
USD_SCENE = "/home/user/export/Demo_Environment1.usda"  # 主场景 USD 文件路径
ASSET_ROOT = "/home/user/vla/starVLA/eval_system/new_asset"  # 可加载的目标物体 USD 目录
RESOLUTION = (600, 600)       # 相机渲染分辨率（宽, 高）

# 相机相对于无人机机体的安装偏移和旋转
# 机体坐标系下，相机向前偏移 0.3m
CAMERA_OFFSET = np.array([0.3, 0.0, 0.0])
# 相机本体旋转：绕 Z 轴旋转 180° 使镜头朝向机体前方
CAMERA_ROTATION_DEG = np.array([0.0, 0.0, 180.0])

# =====================================================================
# 命令队列系统（线程安全）
# =====================================================================
# Isaac Sim 的 USD 操作必须在主线程执行，但 HTTP 请求在工作线程。
# 使用命令队列实现：HTTP 线程提交命令 → 主线程执行 → 返回结果。
cmd_queue = queue.Queue()


class Command:
    """
    线程安全命令封装。

    将一个函数及其参数打包为 Command 对象，通过 queue 传递给主线程执行。
    调用方使用 wait() 阻塞等待结果。
    """
    def __init__(self, func, args=(), kwargs=None):
        self.func = func       # 要在主线程执行的函数
        self.args = args       # 位置参数
        self.kwargs = kwargs or {}  # 关键字参数
        self.result = None     # 执行结果（成功时）
        self.error = None      # 异常对象（失败时）
        self.done = threading.Event()  # 完成信号

    def execute(self):
        """在主线程中执行命令并设置完成信号。"""
        try:
            self.result = self.func(*self.args, **self.kwargs)
        except Exception as e:
            self.error = e
            traceback.print_exc()
        self.done.set()  # 通知等待方：执行完毕

    def wait(self, timeout=120):
        """
        阻塞等待命令执行完成。

        Args:
            timeout: 最大等待时间（秒），超时不会抛异常但结果为 None

        Returns:
            函数执行结果

        Raises:
            原始异常（如果执行中出错）
        """
        self.done.wait(timeout=timeout)
        if self.error:
            raise self.error
        return self.result


def run_on_main(func, *args, timeout=120, **kwargs):
    """
    将函数提交到主线程执行并等待返回。

    这是 Command 的便捷封装，供 HTTP handler 调用。
    所有涉及 Isaac Sim / USD 操作的函数都必须通过此方式在主线程执行。

    Args:
        func: 目标函数
        *args: 位置参数
        timeout: 最大等待秒数
        **kwargs: 关键字参数

    Returns:
        函数执行结果
    """
    cmd = Command(func, args, kwargs)
    cmd_queue.put(cmd)
    return cmd.wait(timeout=timeout)


# =====================================================================
# 资产管理器
# =====================================================================
class AssetManager:
    """
    动态资产管理器。

    根据任务指令中的关键词在场景中加载/清除目标物体（如 dog、car、man）。
    加载的 USD 资产路径会被记录，用于在下一个任务开始前清除。
    """

    def __init__(self, root):
        """
        Args:
            root: 资产 USD 文件所在的根目录
        """
        self.root = Path(root)
        self.loaded = []     # 已加载的场景路径列表（用于后续清除）
        self.counter = 0     # 递增计数器，确保每个资产有唯一路径

    def load_from_instruction(self, instruction, position):
        """
        根据指令文本尝试加载目标物体到场景中。

        流程：
          1. 解析指令中的物体类型关键词（dog/car/man 等）
          2. 在资产目录中随机选择一个匹配的 USD 文件
          3. 在 USD 场景中创建 Xform prim 并引用该 USD
          4. 设置位置（注意 y 坐标翻转）

        Args:
            instruction: 任务指令字符串
            position: 目标位置 [x, y, z]（数据坐标系，y 已翻转）

        Returns:
            是否成功加载
        """
        atype = self._parse(instruction)
        if not atype:
            return False  # 指令中没有可识别的物体类型
        usd = self._find(atype)
        if not usd:
            return False  # 资产目录中没有匹配的 USD 文件

        self.counter += 1
        pp = f"/World/TempAsset_{self.counter:04d}"  # 唯一的 prim 路径

        # 资产位置同样需要做 y 轴翻转（数据坐标 → Isaac Sim 坐标）
        pos = (float(position[0]), -float(position[1]), 0.0)

        try:
            # 在场景中创建 Xform 节点并引用 USD 文件
            define_prim(pp, "Xform")
            stage = get_current_stage()
            prim = stage.GetPrimAtPath(pp)
            prim.GetReferences().AddReference(str(usd))

            # 设置变换：位置 + 缩放（默认 1:1:1）
            xf = UsdGeom.Xformable(prim)
            xf.ClearXformOpOrder()
            xf.AddTranslateOp().Set(Gf.Vec3f(*pos))
            xf.AddScaleOp().Set(Gf.Vec3f(1, 1, 1))

            self.loaded.append(pp)
            print(f"[资产] 已加载 {pp} @ {pos}", flush=True)
            return True
        except Exception as e:
            print(f"[资产] 加载错误: {e}", flush=True)
            return False

    def clear(self):
        """清除所有已加载的临时资产。在每个新任务开始前调用。"""
        for p in list(self.loaded):
            try:
                delete_prim(p)
            except:
                pass
        self.loaded.clear()

    def _parse(self, s):
        """
        从指令文本中解析物体类型关键词。

        支持的映射：dog→dog, car/vehicle→car, person/people/man/woman/human→man

        Args:
            s: 指令字符串

        Returns:
            匹配的资产类型名，或 None
        """
        s = s.lower()
        for k, v in [("dog", "dog"), ("car", "car"), ("vehicle", "car"),
                      ("person", "man"), ("people", "man"), ("man", "man"),
                      ("woman", "man"), ("human", "man")]:
            if k in s:
                return v
        return None

    def _find(self, t):
        """
        在资产目录中查找匹配类型的 USD 文件并随机返回一个。

        Args:
            t: 资产类型名（如 "dog"、"car"、"man"）

        Returns:
            USD 文件路径 (Path)，或 None
        """
        fs = glob.glob(str(self.root / f"{t}*.usd"))
        return Path(random.choice(fs)) if fs else None


# =====================================================================
# 坐标变换：数据坐标 → Isaac Sim 相机位姿
# =====================================================================
def data_to_sim_camera_pose(body_pos_data, body_euler_data, euler_order='xyz',
                            mount_rotation=None, preset='0205_fix'):
    """
    将数据坐标系下的机体位姿转换为 Isaac Sim 中的相机位姿。

    使用 camera_pose 模块的统一变换逻辑，修正了旧版 flip_y=False 的
    四元数错误和 Y 坐标双重取反问题。

    Args:
        body_pos_data: [x, y, z] 数据坐标系下的机体位置
        body_euler_data: euler 角度 (弧度)
        euler_order: euler 角解析顺序 (默认 'xyz' = [roll, pitch, yaw])
        mount_rotation: 相机安装旋转 (degrees), None 使用默认值
        preset: 数据坐标系预设 ('original', '0205_fix', 'isaacsim_native')

    Returns:
        camera_position: [x, y, z] Isaac Sim 中的相机位置
        camera_quat_xyzw: [x, y, z, w] 相机朝向四元数（scipy 格式）
    """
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
    camera_quat_xyzw = camera_rot.as_quat()  # [x, y, z, w]

    return camera_position, camera_quat_xyzw


# =====================================================================
# 仿真服务器核心类
# =====================================================================
class SimServer:
    """
    Isaac Sim 渲染服务器。

    管理场景加载、相机创建、渲染管线初始化以及实际的渲染/重置操作。
    所有公开方法（do_render / do_reset / do_health）都在主线程中调用。
    """

    def __init__(self):
        self.camera = None          # Isaac Sim 相机对象
        self.rgb_annotator = None   # Replicator RGB 数据标注器
        self.assets = AssetManager(ASSET_ROOT)  # 动态资产管理器
        self.is_ready = False       # 是否已完成初始化
        self.render_count = 0       # 已渲染帧计数器

    def initialize(self):
        """
        初始化仿真环境。

        流程：
          1. 加载 USD 场景
          2. 调整渲染参数（关闭累积采样和抗锯齿，降低延迟）
          3. 创建虚拟相机
          4. 创建 Replicator 渲染管线（render_product + RGB 标注器）
          5. 预热渲染器（消除首帧黑屏）
        """
        print("[Server] 正在加载 USD 场景...", flush=True)
        omni.timeline.get_timeline_interface().stop()
        omni.usd.get_context().open_stage(USD_SCENE)
        # 等待场景加载完成
        for _ in range(10):
            simulation_app.update()

        # 渲染参数调优：减少每帧采样数以降低延迟
        s = carb.settings.get_settings()
        s.set_int("/rtx/pathtracing/spp", 1)       # 每帧采样 1 次
        s.set_int("/rtx/pathtracing/totalSpp", 1)   # 总采样次数 1
        s.set_int("/rtx/post/aa/op", 0)             # 关闭后处理抗锯齿

        # 创建评估用相机
        print("[Server] 正在创建相机...", flush=True)
        camera_path = "/World/EvalCam_00"
        self.camera = Camera(
            prim_path=camera_path,
            frequency=30,              # 相机帧率
            resolution=RESOLUTION      # 输出分辨率
        )
        self.camera.initialize()
        self.camera.set_clipping_range(0.05, 20000.0)  # 近/远裁剪面
        self.camera.set_focal_length(1.0)               # 焦距（广角）

        # 创建 Replicator 渲染管线
        # 注意：不使用 camera.get_rgba()，因为无头模式下会返回全零
        # 改用 Replicator 的 render_product + annotator 方式获取渲染图像
        print("[Server] 正在设置 Replicator 渲染管线...", flush=True)
        self.render_product = rep.create.render_product(
            camera_path, RESOLUTION, name="RP_Eval_00"
        )
        self.rgb_annotator = rep.AnnotatorRegistry.get_annotator("rgb")
        self.rgb_annotator.attach([self.render_product])

        # 预热渲染器：前几帧可能是黑色或不稳定的
        print("[Server] 正在预热渲染器...", flush=True)
        for _ in range(10):
            simulation_app.update()
        for _ in range(5):
            rep.orchestrator.step(delta_time=0.0, rt_subframes=4)

        self.is_ready = True
        print("[Server] 就绪。", flush=True)

    def _set_camera(self, body_pos_data, body_euler_data):
        """
        根据机体位姿设置相机世界坐标。

        内部调用 data_to_sim_camera_pose 做坐标变换。

        Args:
            body_pos_data: 数据坐标系下的机体位置 [x, y, z]
            body_euler_data: 数据坐标系下的机体欧拉角 [roll, pitch, yaw]（弧度）
        """
        cam_pos, cam_quat_xyzw = data_to_sim_camera_pose(body_pos_data, body_euler_data)
        self.camera.set_world_pose(
            np.array(cam_pos, dtype=np.float64),
            np.array(cam_quat_xyzw, dtype=np.float64)
        )

    def do_render(self, body_pos, body_euler):
        """
        执行一次渲染并返回图像数据。

        流程：
          1. 设置相机位姿
          2. 执行 Replicator 渲染步骤
          3. 获取 RGB 数据
          4. 如果首次获取失败（全零），重试一次（增加子帧数）
          5. 编码为 PNG Base64 字符串返回

        Args:
            body_pos: 机体位置 [x, y, z]（数据坐标系）
            body_euler: 机体欧拉角 [roll, pitch, yaw]（弧度，数据坐标系）

        Returns:
            字典：{rgb: base64编码的PNG, width, height, stats: {min, max, mean}}
        """
        self._set_camera(body_pos, body_euler)

        # 渲染一帧（rt_subframes=1 表示 1 个子帧，低延迟）
        rep.orchestrator.step(delta_time=0.0, rt_subframes=1)
        rgb = self.rgb_annotator.get_data()

        # 黑屏检测与重试：如果渲染结果为空或全零，增加子帧数重试
        if rgb is None or rgb.size == 0:
            rep.orchestrator.step(delta_time=0.0, rt_subframes=4)
            rgb = self.rgb_annotator.get_data()

        self.render_count += 1

        if rgb is not None and rgb.size > 0:
            # Replicator 可能返回 RGBA（4 通道），截取前 3 通道
            if rgb.ndim == 3 and rgb.shape[2] == 4:
                rgb = rgb[:, :, :3]
            img = Image.fromarray(rgb.astype(np.uint8))
            mn, mx, mean = int(rgb.min()), int(rgb.max()), float(rgb.mean())
        else:
            # 渲染失败时返回全黑图像
            img = Image.new('RGB', RESOLUTION, (0, 0, 0))
            mn, mx, mean = 0, 0, 0.0

        # 编码为 PNG → Base64 用于 HTTP 传输
        buf = BytesIO()
        img.save(buf, format='PNG')
        return {
            'rgb': base64.b64encode(buf.getvalue()).decode(),
            'width': img.width,
            'height': img.height,
            'stats': {'min': mn, 'max': mx, 'mean': round(mean, 2)}
        }

    def do_reset(self, body_pos, body_euler, instruction=None, target_pos=None):
        """
        重置场景，为新任务做准备。

        流程：
          1. 清除上一个任务加载的临时资产
          2. 如有指令和目标位置，加载对应的目标物体
          3. 将相机移动到新任务的起始位置
          4. 预渲染几帧使画面稳定

        Args:
            body_pos: 新任务起始位置 [x, y, z]（数据坐标系）
            body_euler: 新任务起始姿态 [roll, pitch, yaw]（弧度）
            instruction: 任务指令（可选，用于加载目标物体）
            target_pos: 目标物体位置（可选）

        Returns:
            {'status': 'ok'}
        """
        # 清除旧资产
        self.assets.clear()
        for _ in range(2):
            simulation_app.update()

        # 按需加载目标物体
        if instruction and target_pos is not None:
            self.assets.load_from_instruction(instruction, target_pos)
            for _ in range(3):
                simulation_app.update()

        # 设置相机到起始位置并预渲染
        self._set_camera(body_pos, body_euler)
        for _ in range(3):
            rep.orchestrator.step(delta_time=0.0, rt_subframes=2)

        return {'status': 'ok'}

    def do_health(self):
        """
        返回服务器健康状态。

        Returns:
            {'status': 'ok'/'not_ready', 'render_count': 已渲染帧数}
        """
        return {
            'status': 'ok' if self.is_ready else 'not_ready',
            'render_count': self.render_count
        }


# 全局唯一的服务器实例
sim = SimServer()


# =====================================================================
# HTTP 请求处理器
# =====================================================================
class Handler(BaseHTTPRequestHandler):
    """
    HTTP 请求处理器，将 REST API 请求映射到 SimServer 方法。

    API 端点：
      GET  /health           → 健康检查
      POST /render           → 渲染一帧（参数：position, euler_rad）
      POST /reset            → 重置场景（参数：position, euler_rad, instruction?, target_position?）
    """

    def do_GET(self):
        """处理 GET 请求：仅支持 /health 端点。"""
        if self.path == '/health':
            self._json(sim.do_health())
        else:
            self.send_error(404)

    def do_POST(self):
        """
        处理 POST 请求：/render 和 /reset 端点。

        请求体为 JSON 格式。所有 Isaac Sim 操作通过 run_on_main()
        提交到主线程执行，确保线程安全。
        """
        data = self._read()
        try:
            if self.path == '/render':
                # 渲染请求：需要位置和欧拉角
                self._json(run_on_main(
                    sim.do_render,
                    np.array(data['position']),
                    np.array(data['euler_rad']),
                    timeout=60
                ))
            elif self.path == '/reset':
                # 重置请求：位置、欧拉角为必选；指令和目标位置为可选
                tp = np.array(data['target_position']) if data.get('target_position') else None
                self._json(run_on_main(
                    sim.do_reset,
                    np.array(data['position']),
                    np.array(data['euler_rad']),
                    data.get('instruction'),
                    tp,
                    timeout=60
                ))
            else:
                self.send_error(404)
        except Exception as e:
            traceback.print_exc()
            self._json({'error': str(e)}, 500)

    def _read(self):
        """读取并解析请求体 JSON 数据。"""
        n = int(self.headers.get('Content-Length', 0))
        return json.loads(self.rfile.read(n).decode()) if n > 0 else {}

    def _json(self, data, code=200):
        """
        发送 JSON 响应。

        Args:
            data: 要序列化的 Python 对象
            code: HTTP 状态码（默认 200）
        """
        b = json.dumps(data).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def log_message(self, *a):
        """禁用默认的请求日志输出，减少控制台噪音。"""
        pass


# =====================================================================
# 主循环
# =====================================================================
def main():
    """
    服务器主入口。

    流程：
      1. 初始化仿真环境（加载场景、创建相机、预热渲染器）
      2. 在后台线程启动 HTTP 服务
      3. 主线程循环：处理命令队列 + 更新仿真应用

    主线程循环的作用：
      - 不断从 cmd_queue 取出命令并执行（确保 USD 操作在主线程）
      - 调用 simulation_app.update() 维持渲染管线活跃
      - sleep(0.005) 降低空转时 CPU 占用
    """
    # 从命令行参数读取端口号
    port = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PORT

    # 初始化仿真（加载 USD、创建相机、预热）
    sim.initialize()

    # 在后台线程启动 HTTP 服务器
    httpd = HTTPServer(('0.0.0.0', port), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    print(f"[Server] HTTP 服务已启动，端口 {port}", flush=True)

    try:
        while True:
            # 处理命令队列中的所有待执行命令
            while True:
                try:
                    cmd_queue.get_nowait().execute()
                except queue.Empty:
                    break  # 队列为空，退出内层循环
            # 更新仿真应用（维持渲染管线和事件循环）
            simulation_app.update()
            # 短暂休眠避免空转占满 CPU
            time.sleep(0.005)
    except KeyboardInterrupt:
        print("\n[Server] 正在关闭...", flush=True)
        httpd.shutdown()
        simulation_app.close()


if __name__ == "__main__":
    main()

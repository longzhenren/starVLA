#!/usr/bin/env python3
"""
Isaac Sim HTTP Proxy Server
代理服务器，转发请求到Isaac Sim并提供stub端点
避免修改eval_mavlink_vehicle.py导致崩溃
"""

import json
import logging
from flask import Flask, request, jsonify
import requests
from typing import Dict, Any

# 配置
ISAAC_SIM_URL = "http://127.0.0.1:8081"
PROXY_PORT = 18081

# 日志配置
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# ============================================================================
# 转发端点 - 直接转发到Isaac Sim
# ============================================================================

@app.route('/health', methods=['GET'])
def health():
    """Stub: 返回健康状态（不转发到Isaac Sim）"""
    logger.info("Health check requested (stub response)")
    return jsonify({"status": "healthy", "type": "mavlink_sim"})

@app.route('/uav/<int:uav_id>/command', methods=['POST'])
def uav_command(uav_id: int):
    """转发UAV控制命令到Isaac Sim"""
    try:
        data = request.get_json()
        resp = requests.post(
            f"{ISAAC_SIM_URL}/uav/{uav_id}/command",
            json=data,
            timeout=5.0
        )
        return jsonify(resp.json()), resp.status_code
    except Exception as e:
        logger.error(f"UAV command failed: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/uav/<int:uav_id>/state', methods=['GET'])
def uav_state(uav_id: int):
    """转发UAV状态查询到Isaac Sim"""
    try:
        resp = requests.get(f"{ISAAC_SIM_URL}/uav/{uav_id}/state", timeout=5.0)
        return jsonify(resp.json()), resp.status_code
    except Exception as e:
        logger.error(f"UAV state query failed: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/camera/<int:uav_id>/rgb', methods=['GET'])
def camera_rgb(uav_id: int):
    """转发相机图像请求到Isaac Sim"""
    try:
        resp = requests.get(f"{ISAAC_SIM_URL}/camera/{uav_id}/rgb", timeout=5.0)
        return resp.content, resp.status_code, {'Content-Type': resp.headers.get('Content-Type', 'image/jpeg')}
    except Exception as e:
        logger.error(f"Camera RGB request failed: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/uav/<int:uav_id>/px4/recover', methods=['POST'])
def px4_recover(uav_id: int):
    """Stub: PX4恢复命令（不转发到Isaac Sim）"""
    logger.info(f"PX4 recover requested for UAV {uav_id} (stub response)")
    return jsonify({
        "status": "success",
        "message": f"PX4 recovered for UAV {uav_id} (stub)",
        "uav_id": uav_id
    })

@app.route('/uav/<int:uav_id>/px4/ready', methods=['GET'])
def px4_ready(uav_id: int):
    """Stub: PX4就绪状态查询（不转发到Isaac Sim）"""
    logger.info(f"PX4 ready check for UAV {uav_id} (stub response)")
    return jsonify({
        "ready": True,
        "uav_id": uav_id,
        "mode": "OFFBOARD",
        "armed": True
    })

@app.route('/uav/<int:uav_id>/px4/kill', methods=['POST'])
def px4_kill(uav_id: int):
    """Stub: PX4终止命令（不转发到Isaac Sim）"""
    logger.info(f"PX4 kill requested for UAV {uav_id} (stub response)")
    return jsonify({
        "status": "success",
        "message": f"PX4 killed for UAV {uav_id} (stub)",
        "uav_id": uav_id
    })

@app.route('/uav/<int:uav_id>/reset', methods=['POST'])
def uav_reset(uav_id: int):
    """Stub: UAV重置命令（不转发到Isaac Sim）"""
    logger.info(f"UAV reset requested for UAV {uav_id} (stub response)")
    return jsonify({
        "status": "success",
        "message": f"UAV {uav_id} reset (stub)",
        "uav_id": uav_id
    })

@app.route('/uav/<int:uav_id>/pose', methods=['GET'])
def uav_pose(uav_id: int):
    """Stub: UAV位姿查询（不转发到Isaac Sim）"""
    logger.info(f"UAV pose requested for UAV {uav_id} (stub response)")
    return jsonify({
        "position": [0.0, 0.0, 0.0],
        "orientation": [1.0, 0.0, 0.0, 0.0],
        "uav_id": uav_id
    })

@app.route('/uav/<int:uav_id>/px4/rebuild_temp', methods=['POST'])
def px4_rebuild_temp(uav_id: int):
    """Stub: PX4重建临时文件（不转发到Isaac Sim）"""
    logger.info(f"PX4 rebuild_temp requested for UAV {uav_id} (stub response)")
    return jsonify({
        "status": "success",
        "message": f"PX4 temp files rebuilt for UAV {uav_id} (stub)",
        "uav_id": uav_id
    })

@app.route('/uav/<int:uav_id>/px4/start', methods=['POST'])
def px4_start(uav_id: int):
    """Stub: PX4启动命令（不转发到Isaac Sim）"""
    logger.info(f"PX4 start requested for UAV {uav_id} (stub response)")
    return jsonify({
        "status": "success",
        "message": f"PX4 started for UAV {uav_id} (stub)",
        "uav_id": uav_id,
        "ready": True
    })

@app.route('/uav/<int:uav_id>/px4/set_ekf_origin', methods=['POST'])
def px4_set_ekf_origin(uav_id: int):
    """Stub: PX4设置EKF原点（不转发到Isaac Sim）"""
    logger.info(f"PX4 set_ekf_origin requested for UAV {uav_id} (stub response)")
    return jsonify({
        "status": "success",
        "message": f"EKF origin set for UAV {uav_id} (stub)",
        "uav_id": uav_id
    })

# ============================================================================
# Stub端点 - 提供模拟响应（不转发到Isaac Sim）
# ============================================================================

@app.route('/simulation/pause', methods=['POST'])
def simulation_pause():
    """Stub: 模拟暂停仿真"""
    logger.info("Simulation pause requested (stub response)")
    try:
        data = request.get_json(force=True, silent=True) or {}
        timestamp = data.get("timestamp")
    except:
        timestamp = None
    return jsonify({
        "status": "success",
        "message": "Simulation paused (stub)",
        "timestamp": timestamp
    })

@app.route('/simulation/resume', methods=['POST'])
def simulation_resume():
    """Stub: 模拟恢复仿真"""
    logger.info("Simulation resume requested (stub response)")
    try:
        data = request.get_json(force=True, silent=True) or {}
        timestamp = data.get("timestamp")
    except:
        timestamp = None
    return jsonify({
        "status": "success",
        "message": "Simulation resumed (stub)",
        "timestamp": timestamp
    })

@app.route('/simulation/step', methods=['POST'])
def simulation_step():
    """Stub: 模拟单步仿真"""
    data = request.get_json() or {}
    steps = data.get("steps", 1)
    logger.info(f"Simulation step requested: {steps} steps (stub response)")
    return jsonify({
        "status": "success",
        "message": f"Simulation stepped {steps} steps (stub)",
        "steps": steps
    })

@app.route('/asset/add', methods=['POST'])
def asset_add():
    """Stub: 模拟添加资产"""
    data = request.get_json() or {}
    asset_type = data.get("type", "unknown")
    logger.info(f"Asset add requested: {asset_type} (stub response)")
    return jsonify({
        "status": "success",
        "message": f"Asset added (stub)",
        "prim_path": f"/World/Assets/stub_{asset_type}",
        "asset_type": asset_type
    })

@app.route('/asset/delete', methods=['POST'])
def asset_delete():
    """Stub: 模拟删除资产"""
    data = request.get_json() or {}
    prim_path = data.get("prim_path", "unknown")
    logger.info(f"Asset delete requested: {prim_path} (stub response)")
    return jsonify({
        "status": "success",
        "message": f"Asset deleted (stub)",
        "prim_path": prim_path
    })

# ============================================================================
# 主程序
# ============================================================================

if __name__ == '__main__':
    logger.info(f"Starting Isaac Sim Proxy Server on port {PROXY_PORT}")
    logger.info(f"Forwarding to Isaac Sim at {ISAAC_SIM_URL}")
    logger.info("Stub endpoints: /simulation/pause, /simulation/resume, /simulation/step, /asset/add, /asset/delete")

    app.run(
        host='0.0.0.0',
        port=PROXY_PORT,
        debug=False,
        threaded=True
    )

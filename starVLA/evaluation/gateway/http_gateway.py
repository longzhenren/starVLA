"""
HTTP网关 - 统一环境管理接口
HTTP Gateway - Unified Environment Management Interface

提供统一的HTTP API用于管理多个仿真环境
支持模式A和模式B的环境
"""

from flask import Flask, request, jsonify
import threading
import time
from typing import Dict, List, Optional
import numpy as np
from PIL import Image
import base64
from io import BytesIO

from starVLA.evaluation.interfaces.base_interface import BaseEnvironmentInterface
from starVLA.evaluation.interfaces.camera_direct import CameraDirectInterface
from starVLA.evaluation.interfaces.camera_direct_dynamics import CameraDirectDynamicsInterface
from starVLA.evaluation.interfaces.pymavlink_control import PymavlinkControlInterface


class EnvironmentManager:
    """环境管理器"""

    def __init__(self):
        self.environments: Dict[int, BaseEnvironmentInterface] = {}
        self.lock = threading.Lock()

    def create_environment(self, env_id: int, mode: str, config: Dict) -> bool:
        """
        创建环境

        Args:
            env_id: 环境ID
            mode: "camera_direct" or "pymavlink_control"
            config: 环境配置

        Returns:
            是否成功创建
        """
        with self.lock:
            if env_id in self.environments:
                print(f"[EnvManager] Environment {env_id} already exists")
                return False

            # 创建环境实例
            if mode == "camera_direct":
                env = CameraDirectInterface(env_id, config)
            elif mode == "camera_direct_dynamics":
                env = CameraDirectDynamicsInterface(env_id, config)
            elif mode == "pymavlink_control":
                env = PymavlinkControlInterface(env_id, config)
            else:
                print(f"[EnvManager] Unknown mode: {mode}")
                return False

            # 初始化环境
            if not env.initialize():
                print(f"[EnvManager] Failed to initialize environment {env_id}")
                return False

            self.environments[env_id] = env
            print(f"[EnvManager] Created environment {env_id} with mode {mode}")
            return True

    def get_environment(self, env_id: int) -> Optional[BaseEnvironmentInterface]:
        """获取环境实例"""
        with self.lock:
            return self.environments.get(env_id)

    def close_environment(self, env_id: int) -> bool:
        """关闭环境"""
        with self.lock:
            env = self.environments.pop(env_id, None)
            if env:
                env.close()
                print(f"[EnvManager] Closed environment {env_id}")
                return True
            return False

    def list_environments(self) -> List[int]:
        """列出所有环境ID"""
        with self.lock:
            return list(self.environments.keys())


class HTTPGateway:
    """HTTP网关"""

    def __init__(self, host: str = "0.0.0.0", port: int = 8081):
        self.host = host
        self.port = port
        self.app = Flask(__name__)
        self.env_manager = EnvironmentManager()

        # 注册路由
        self._register_routes()

    def _register_routes(self):
        """注册HTTP路由"""

        @self.app.route('/health', methods=['GET'])
        def health():
            """健康检查"""
            return jsonify({"status": "ok", "timestamp": time.time()})

        @self.app.route('/environments', methods=['GET'])
        def list_environments():
            """列出所有环境"""
            env_ids = self.env_manager.list_environments()
            return jsonify({"environments": env_ids})

        @self.app.route('/environment/<int:env_id>', methods=['POST'])
        def create_environment(env_id):
            """创建环境"""
            data = request.json
            mode = data.get("mode", "camera_direct")
            config = data.get("config", {})

            success = self.env_manager.create_environment(env_id, mode, config)
            return jsonify({"success": success, "env_id": env_id})

        @self.app.route('/environment/<int:env_id>', methods=['DELETE'])
        def close_environment(env_id):
            """关闭环境"""
            success = self.env_manager.close_environment(env_id)
            return jsonify({"success": success})

        @self.app.route('/environment/<int:env_id>/reset', methods=['POST'])
        def reset_environment(env_id):
            """重置环境"""
            env = self.env_manager.get_environment(env_id)
            if not env:
                return jsonify({"error": "Environment not found"}), 404

            task_config = request.json
            observation = env.reset(task_config)

            # 序列化观测
            obs_serialized = self._serialize_observation(observation)
            return jsonify(obs_serialized)

        @self.app.route('/environment/<int:env_id>/step', methods=['POST'])
        def step_environment(env_id):
            """执行一步动作"""
            env = self.env_manager.get_environment(env_id)
            if not env:
                return jsonify({"error": "Environment not found"}), 404

            data = request.json
            action = np.array(data.get("action", []))

            observation, reward, done, info = env.step(action)

            # 序列化结果
            result = {
                "observation": self._serialize_observation(observation),
                "reward": float(reward),
                "done": bool(done),
                "info": info
            }
            return jsonify(result)

        @self.app.route('/environment/<int:env_id>/state', methods=['GET'])
        def get_state(env_id):
            """获取当前状态"""
            env = self.env_manager.get_environment(env_id)
            if not env:
                return jsonify({"error": "Environment not found"}), 404

            state = env.get_state()
            return jsonify(state)

        @self.app.route('/uav/<int:uav_id>/pose', methods=['GET'])
        def get_uav_pose(uav_id):
            """获取UAV位姿（兼容PegasusSimulator API）"""
            env = self.env_manager.get_environment(uav_id)
            if not env:
                return jsonify({"error": "UAV not found"}), 404

            state = env.get_state()
            return jsonify(state)

        @self.app.route('/uav/<int:uav_id>/image', methods=['GET'])
        def get_uav_image(uav_id):
            """获取UAV图像（兼容PegasusSimulator API）"""
            env = self.env_manager.get_environment(uav_id)
            if not env:
                return jsonify({"error": "UAV not found"}), 404

            # 对于Camera Direct模式，需要先采集图像
            if hasattr(env, '_capture_at_position'):
                observation = env._capture_at_position(
                    env.current_position,
                    env.current_attitude
                )

                # 序列化图像数据
                result = {}
                if 'image' in observation and observation['image'] is not None:
                    # RGB图像转base64
                    if isinstance(observation['image'], np.ndarray):
                        img = Image.fromarray(observation['image'][:, :, :3].astype(np.uint8))
                        buffered = BytesIO()
                        img.save(buffered, format="PNG")
                        result['rgb'] = base64.b64encode(buffered.getvalue()).decode()

                if 'depth' in observation and observation['depth'] is not None:
                    # 深度图转base64
                    if isinstance(observation['depth'], np.ndarray):
                        depth_normalized = (observation['depth'] * 255).astype(np.uint8)
                        img = Image.fromarray(depth_normalized)
                        buffered = BytesIO()
                        img.save(buffered, format="PNG")
                        result['depth'] = base64.b64encode(buffered.getvalue()).decode()

                return jsonify(result)
            else:
                # 其他模式暂不支持图像获取
                return jsonify({"error": "Image capture not supported for this environment mode"}), 400

    def _serialize_observation(self, observation: Dict) -> Dict:
        """序列化观测数据"""
        result = {}

        for key, value in observation.items():
            if isinstance(value, Image.Image):
                # 图像转base64
                buffered = BytesIO()
                value.save(buffered, format="PNG")
                img_str = base64.b64encode(buffered.getvalue()).decode()
                result[key] = img_str
            elif isinstance(value, np.ndarray):
                # numpy数组转列表
                result[key] = value.tolist()
            else:
                result[key] = value

        return result

    def run(self):
        """启动HTTP服务器"""
        print(f"[HTTPGateway] Starting server on {self.host}:{self.port}")
        self.app.run(host=self.host, port=self.port, threaded=True)


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description="UAV-VLA HTTP Gateway")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host address")
    parser.add_argument("--port", type=int, default=8081, help="Port number")
    args = parser.parse_args()

    gateway = HTTPGateway(host=args.host, port=args.port)
    gateway.run()


if __name__ == "__main__":
    main()

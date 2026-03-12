"""
SSH隧道管理器
SSH Tunnel Manager

用于建立SSH隧道连接模型机器和环境机器
"""

import subprocess
import time
import socket
import threading
from typing import Optional, Dict, List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SSHTunnel:
    """SSH隧道管理器"""

    def __init__(self, config: Dict):
        """
        初始化SSH隧道

        Args:
            config: {
                "ssh_host": "model_machine_host",
                "ssh_port": 22,
                "ssh_user": "username",
                "ssh_key": "/path/to/private_key",
                "local_port": 8081,  # 本地监听端口
                "remote_port": 8082,  # 远程转发端口
                "reverse": True  # 是否反向隧道
            }
        """
        self.config = config
        self.process: Optional[subprocess.Popen] = None
        self.is_connected = False
        self.monitor_thread: Optional[threading.Thread] = None

    def start(self) -> bool:
        """启动SSH隧道"""
        try:
            # 构建SSH命令
            ssh_cmd = self._build_ssh_command()

            logger.info(f"Starting SSH tunnel: {' '.join(ssh_cmd)}")

            # 启动SSH进程
            self.process = subprocess.Popen(
                ssh_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                stdin=subprocess.PIPE
            )

            # 等待连接建立
            time.sleep(2)

            # 检查连接状态
            if self.process.poll() is None:
                self.is_connected = True
                logger.info("SSH tunnel established")

                # 启动监控线程
                self.monitor_thread = threading.Thread(target=self._monitor_connection, daemon=True)
                self.monitor_thread.start()

                return True
            else:
                stderr = self.process.stderr.read().decode()
                logger.error(f"SSH tunnel failed: {stderr}")
                return False

        except Exception as e:
            logger.error(f"Failed to start SSH tunnel: {e}")
            return False

    def _build_ssh_command(self) -> List[str]:
        """构建SSH命令"""
        cmd = ["ssh"]

        # SSH选项
        cmd.extend([
            "-N",  # 不执行远程命令
            "-T",  # 禁用伪终端
            "-o", "ServerAliveInterval=60",  # 保活
            "-o", "ServerAliveCountMax=3",
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
        ])

        # SSH密钥
        if self.config.get("ssh_key"):
            cmd.extend(["-i", self.config["ssh_key"]])

        # 端口转发
        local_port = self.config["local_port"]
        remote_port = self.config["remote_port"]

        if self.config.get("reverse", False):
            # 反向隧道：远程端口 -> 本地端口
            # 模型机器可以通过remote_port访问环境机器的local_port
            cmd.extend(["-R", f"{remote_port}:localhost:{local_port}"])
        else:
            # 正向隧道：本地端口 -> 远程端口
            cmd.extend(["-L", f"{local_port}:localhost:{remote_port}"])

        # SSH连接
        ssh_host = self.config["ssh_host"]
        ssh_port = self.config.get("ssh_port", 22)
        ssh_user = self.config.get("ssh_user", "root")

        cmd.extend(["-p", str(ssh_port), f"{ssh_user}@{ssh_host}"])

        return cmd

    def _monitor_connection(self):
        """监控SSH连接状态"""
        while self.is_connected:
            if self.process and self.process.poll() is not None:
                logger.warning("SSH tunnel disconnected, attempting to reconnect...")
                self.is_connected = False
                time.sleep(5)
                self.start()
                break
            time.sleep(10)

    def stop(self):
        """停止SSH隧道"""
        self.is_connected = False

        if self.process:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()

            logger.info("SSH tunnel stopped")

    def is_alive(self) -> bool:
        """检查隧道是否存活"""
        return self.is_connected and self.process and self.process.poll() is None


class SSHTunnelManager:
    """SSH隧道管理器（支持多个隧道）"""

    def __init__(self):
        self.tunnels: Dict[str, SSHTunnel] = {}

    def create_tunnel(self, name: str, config: Dict) -> bool:
        """创建SSH隧道"""
        if name in self.tunnels:
            logger.warning(f"Tunnel {name} already exists")
            return False

        tunnel = SSHTunnel(config)
        if tunnel.start():
            self.tunnels[name] = tunnel
            return True
        return False

    def stop_tunnel(self, name: str):
        """停止SSH隧道"""
        tunnel = self.tunnels.pop(name, None)
        if tunnel:
            tunnel.stop()

    def stop_all(self):
        """停止所有隧道"""
        for tunnel in list(self.tunnels.values()):
            tunnel.stop()
        self.tunnels.clear()

    def get_status(self) -> Dict[str, bool]:
        """获取所有隧道状态"""
        return {name: tunnel.is_alive() for name, tunnel in self.tunnels.items()}


def main():
    """测试SSH隧道"""
    import argparse

    parser = argparse.ArgumentParser(description="SSH Tunnel Manager")
    parser.add_argument("--host", type=str, required=True, help="SSH host")
    parser.add_argument("--user", type=str, default="root", help="SSH user")
    parser.add_argument("--key", type=str, help="SSH private key path")
    parser.add_argument("--local-port", type=int, default=8081, help="Local port")
    parser.add_argument("--remote-port", type=int, default=8082, help="Remote port")
    parser.add_argument("--reverse", action="store_true", help="Reverse tunnel")
    args = parser.parse_args()

    config = {
        "ssh_host": args.host,
        "ssh_user": args.user,
        "ssh_key": args.key,
        "local_port": args.local_port,
        "remote_port": args.remote_port,
        "reverse": args.reverse
    }

    manager = SSHTunnelManager()
    if manager.create_tunnel("main", config):
        print(f"SSH tunnel established: {args.local_port} <-> {args.remote_port}")
        print("Press Ctrl+C to stop")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\nStopping tunnel...")
            manager.stop_all()
    else:
        print("Failed to establish SSH tunnel")


if __name__ == "__main__":
    main()

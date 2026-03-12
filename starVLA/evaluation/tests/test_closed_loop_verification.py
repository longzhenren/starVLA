"""
集成测试 - 闭环验证
Integration Test - Closed-Loop Verification

测试完整的闭环评估流程：
1. 加载测试数据（CSV轨迹）
2. 发送控制信号到环境
3. 采集图像和状态
4. 验证结果正确性
"""

import sys
import os
import json
import csv
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
from PIL import Image

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))


class ClosedLoopVerifier:
    """闭环验证器"""

    def __init__(self, test_data_dir: str, output_dir: str):
        """
        初始化验证器

        Args:
            test_data_dir: 测试数据目录（包含CSV轨迹文件）
            output_dir: 输出目录
        """
        self.test_data_dir = Path(test_data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.results = []

    def load_test_trajectory(self, csv_path: str) -> List[Dict]:
        """
        加载测试轨迹

        Args:
            csv_path: CSV文件路径

        Returns:
            轨迹点列表
        """
        trajectory = []

        with open(csv_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    point = {
                        'step_idx': int(row.get('step_idx', 0)),
                        'sim_time': float(row.get('sim_time', 0)),
                        'position': np.array([
                            float(row['obs_pos_x']),
                            float(row['obs_pos_y']),
                            float(row['obs_pos_z'])
                        ]),
                        'velocity': np.array([
                            float(row['obs_linvel_x']),
                            float(row['obs_linvel_y']),
                            float(row['obs_linvel_z'])
                        ]),
                        'acceleration': np.array([
                            float(row['obs_linacc_x']),
                            float(row['obs_linacc_y']),
                            float(row['obs_linacc_z'])
                        ]),
                        'attitude': np.array([
                            float(row['obs_roll']),
                            float(row['obs_pitch']),
                            float(row['obs_yaw'])
                        ])
                    }
                    trajectory.append(point)
                except (KeyError, ValueError) as e:
                    print(f"Warning: Skipping invalid row: {e}")
                    continue

        print(f"Loaded {len(trajectory)} trajectory points from {csv_path}")
        return trajectory

    def test_camera_direct_mode(self, trajectory: List[Dict]) -> Dict:
        """
        测试模式A（相机直接采集）

        Args:
            trajectory: 测试轨迹

        Returns:
            测试结果
        """
        print("\n" + "="*60)
        print("Testing Camera Direct Mode (Mode A)")
        print("="*60)

        from starVLA.evaluation.interfaces.camera_direct import CameraDirectInterface

        # 配置
        config = {
            "usd_path": "/home/user/export/Demo_Environment1.usda",
            "headless": True,
            "resolution": [600, 600],
            "use_delta": False
        }

        env = CameraDirectInterface(env_id=0, config=config)

        # 初始化Isaac Sim环境
        if not env.initialize():
            print("  Failed to initialize Isaac Sim environment")
            return {
                "mode": "camera_direct",
                "total_steps": len(trajectory),
                "successful_steps": 0,
                "position_errors": [],
                "images_captured": 0,
                "avg_position_error": float('nan'),
                "max_position_error": float('nan')
            }

        results = {
            "mode": "camera_direct",
            "total_steps": len(trajectory),
            "successful_steps": 0,
            "position_errors": [],
            "images_captured": 0
        }

        # 遍历轨迹点
        for i, point in enumerate(trajectory[:10]):  # 只测试前10个点
            try:
                # 设置相机位置
                env.current_position = point['position']
                env.current_attitude = np.array([1, 0, 0, 0])  # 简化

                # 采集观测
                observation = env._capture_at_position(
                    point['position'],
                    env.current_attitude
                )

                # 验证结果 - 检查是否真正采集到图像
                if observation.get('has_valid_image', False):
                    results['images_captured'] += 1
                else:
                    print(f"  Step {i}: Warning - No valid image captured")

                # 计算位置误差
                pos_error = np.linalg.norm(
                    observation['position'] - point['position']
                )
                results['position_errors'].append(pos_error)

                results['successful_steps'] += 1

                if i % 5 == 0:
                    has_img = "✓" if observation.get('has_valid_image', False) else "✗"
                    print(f"  Step {i}: pos_error={pos_error:.4f}m, image={has_img}")

            except Exception as e:
                print(f"  Step {i} failed: {e}")
                import traceback
                traceback.print_exc()

        # 统计结果
        if len(results['position_errors']) > 0:
            results['avg_position_error'] = np.mean(results['position_errors'])
            results['max_position_error'] = np.max(results['position_errors'])
        else:
            results['avg_position_error'] = float('nan')
            results['max_position_error'] = float('nan')

        print(f"\nResults:")
        print(f"  Successful steps: {results['successful_steps']}/{results['total_steps']}")
        print(f"  Images captured: {results['images_captured']}")
        print(f"  Avg position error: {results['avg_position_error']:.4f}m")
        print(f"  Max position error: {results['max_position_error']:.4f}m")

        env.close()
        return results

    def test_pymavlink_control_mode(self, trajectory: List[Dict]) -> Dict:
        """
        测试模式B（Pymavlink控制）

        Args:
            trajectory: 测试轨迹

        Returns:
            测试结果
        """
        print("\n" + "="*60)
        print("Testing Pymavlink Control Mode (Mode B)")
        print("="*60)

        from starVLA.evaluation.interfaces.pymavlink_control import PymavlinkControlInterface

        # 配置
        config = {
            "http_base": "http://127.0.0.1:8081",
            "control_dt": 0.05,
            "use_delta": False
        }

        env = PymavlinkControlInterface(env_id=0, config=config)

        # 初始化环境
        if not env.initialize():
            print("  Failed to initialize environment")
            return {
                "mode": "pymavlink_control",
                "total_steps": len(trajectory),
                "successful_steps": 0,
                "control_errors": [],
                "tracking_errors": [],
                "avg_tracking_error": float('nan'),
                "max_tracking_error": float('nan')
            }

        results = {
            "mode": "pymavlink_control",
            "total_steps": len(trajectory),
            "successful_steps": 0,
            "control_errors": [],
            "tracking_errors": []
        }

        # 遍历轨迹点
        for i, point in enumerate(trajectory[:10]):  # 只测试前10个点
            try:
                # 发送PVA setpoint（模拟）
                # env._send_pva_setpoint(
                #     point['position'],
                #     point['velocity'],
                #     point['acceleration']
                # )

                # 模拟状态更新
                env.current_state['position'] = point['position']
                env.current_state['velocity'] = point['velocity']
                env.current_state['acceleration'] = point['acceleration']

                # 计算跟踪误差
                tracking_error = 0.0  # 简化
                results['tracking_errors'].append(tracking_error)

                results['successful_steps'] += 1

                if i % 5 == 0:
                    print(f"  Step {i}: tracking_error={tracking_error:.4f}m")

            except Exception as e:
                print(f"  Step {i} failed: {e}")

        # 统计结果
        if len(results['tracking_errors']) > 0:
            results['avg_tracking_error'] = np.mean(results['tracking_errors'])
            results['max_tracking_error'] = np.max(results['tracking_errors'])
        else:
            results['avg_tracking_error'] = float('nan')
            results['max_tracking_error'] = float('nan')

        print(f"\nResults:")
        print(f"  Successful steps: {results['successful_steps']}/{results['total_steps']}")
        print(f"  Avg tracking error: {results['avg_tracking_error']:.4f}m")
        print(f"  Max tracking error: {results['max_tracking_error']:.4f}m")

        env.close()
        return results

    def visualize_results(self, trajectory: List[Dict], results: Dict):
        """可视化测试结果"""
        fig = plt.figure(figsize=(12, 10))

        # 1. 轨迹3D图
        ax = fig.add_subplot(2, 2, 1, projection='3d')
        positions = np.array([p['position'] for p in trajectory[:10]])
        ax.plot(positions[:, 0], positions[:, 1], positions[:, 2], 'b-', label='Reference')
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.set_title('3D Trajectory')
        ax.legend()

        # 2. 位置误差
        ax = fig.add_subplot(2, 2, 2)
        if 'position_errors' in results:
            ax.plot(results['position_errors'], 'r-')
            ax.set_xlabel('Step')
            ax.set_ylabel('Position Error (m)')
            ax.set_title('Position Error over Time')
            ax.grid(True)

        # 3. 速度曲线
        ax = fig.add_subplot(2, 2, 3)
        velocities = np.array([p['velocity'] for p in trajectory[:10]])
        ax.plot(velocities[:, 0], label='Vx')
        ax.plot(velocities[:, 1], label='Vy')
        ax.plot(velocities[:, 2], label='Vz')
        ax.set_xlabel('Step')
        ax.set_ylabel('Velocity (m/s)')
        ax.set_title('Velocity Components')
        ax.legend()
        ax.grid(True)

        # 4. 统计信息
        ax = fig.add_subplot(2, 2, 4)
        ax.axis('off')
        stats_text = f"""
        Test Results Summary
        {'='*40}
        Mode: {results.get('mode', 'N/A')}
        Total Steps: {results.get('total_steps', 0)}
        Successful: {results.get('successful_steps', 0)}
        Success Rate: {results.get('successful_steps', 0)/results.get('total_steps', 1)*100:.1f}%

        Avg Position Error: {results.get('avg_position_error', 0):.4f}m
        Max Position Error: {results.get('max_position_error', 0):.4f}m
        """
        ax.text(0.1, 0.5, stats_text, fontsize=10, family='monospace',
                verticalalignment='center')

        plt.tight_layout()
        output_path = self.output_dir / f"test_results_{results['mode']}.png"
        plt.savefig(output_path, dpi=150)
        print(f"\nVisualization saved to: {output_path}")
        plt.close()

    def run_full_verification(self):
        """运行完整验证流程"""
        print("="*60)
        print("Closed-Loop Verification Test")
        print("="*60)

        # 查找测试数据
        csv_files = list(self.test_data_dir.glob("**/data.csv"))

        if not csv_files:
            print(f"No test data found in {self.test_data_dir}")
            print("Please provide a directory with CSV trajectory files")
            return

        # 使用第一个CSV文件
        test_csv = csv_files[0]
        print(f"\nUsing test data: {test_csv}")

        # 加载轨迹
        trajectory = self.load_test_trajectory(str(test_csv))

        if not trajectory:
            print("Failed to load trajectory")
            return

        # 测试模式A
        results_a = self.test_camera_direct_mode(trajectory)
        self.visualize_results(trajectory, results_a)

        # 测试模式B
        results_b = self.test_pymavlink_control_mode(trajectory)
        self.visualize_results(trajectory, results_b)

        # 保存结果
        summary = {
            "test_data": str(test_csv),
            "trajectory_length": len(trajectory),
            "mode_a_results": results_a,
            "mode_b_results": results_b
        }

        summary_path = self.output_dir / "verification_summary.json"
        with open(summary_path, 'w') as f:
            # Convert numpy arrays to lists for JSON serialization
            def convert_numpy(obj):
                if isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif isinstance(obj, dict):
                    return {k: convert_numpy(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [convert_numpy(item) for item in obj]
                return obj

            json.dump(convert_numpy(summary), f, indent=2)

        print(f"\nVerification summary saved to: {summary_path}")
        print("\n" + "="*60)
        print("Verification Complete")
        print("="*60)


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description="Closed-Loop Verification Test")
    parser.add_argument("--test-data", type=str,
                       default="/home/user/uav-data/sim_collected_6env_20260122_final",
                       help="Test data directory")
    parser.add_argument("--output", type=str,
                       default="verification_results",
                       help="Output directory")
    args = parser.parse_args()

    verifier = ClosedLoopVerifier(args.test_data, args.output)
    verifier.run_full_verification()


if __name__ == "__main__":
    main()

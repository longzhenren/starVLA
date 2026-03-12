"""
Mode B验证测试套件
Pymavlink Control Verification Test Suite

多轮验证测试，确保：
1. 稳定获取传感器数据
2. 稳定起飞流程
3. 时序正确性
4. 动态UAV管理
"""

import sys
import os
import time
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
import matplotlib.pyplot as plt
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))


class ModeBVerificationSuite:
    """Mode B验证测试套件"""

    def __init__(self, http_base: str = "http://127.0.0.1:8081", output_dir: str = "mode_b_verification"):
        """
        初始化验证套件

        Args:
            http_base: HTTP网关地址
            output_dir: 输出目录
        """
        self.http_base = http_base
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.test_results = []
        self.timing_data = []

    def test_1_sensor_data_stability(self, num_samples: int = 100) -> Dict:
        """
        测试1：传感器数据稳定性

        验证能否稳定获取传感器数据（位姿、图像）
        """
        print("\n" + "="*60)
        print("[Test 1] Sensor Data Stability")
        print("="*60)

        from starVLA.evaluation.interfaces.pymavlink_control import PymavlinkControlInterface

        config = {
            "http_base": self.http_base,
            "control_dt": 0.05,
            "use_delta": False
        }

        env = PymavlinkControlInterface(env_id=0, config=config)

        results = {
            "test_name": "sensor_data_stability",
            "num_samples": num_samples,
            "successful_samples": 0,
            "failed_samples": 0,
            "pose_data_count": 0,
            "image_data_count": 0,
            "timing_stats": {
                "pose_query_times": [],
                "image_query_times": []
            }
        }

        try:
            # 初始化环境
            if not env.initialize():
                print("  ✗ Failed to initialize environment")
                return results

            print(f"  Testing {num_samples} sensor data samples...")

            for i in range(num_samples):
                try:
                    # 测试位姿查询
                    start_time = time.time()
                    pose_data = env._http_get_pose()
                    pose_time = time.time() - start_time

                    if pose_data:
                        results["pose_data_count"] += 1
                        results["timing_stats"]["pose_query_times"].append(pose_time)

                    # 测试图像查询
                    start_time = time.time()
                    image_data = env._http_get_image()
                    image_time = time.time() - start_time

                    if image_data and image_data.get("rgb"):
                        results["image_data_count"] += 1
                        results["timing_stats"]["image_query_times"].append(image_time)

                    results["successful_samples"] += 1

                    if i % 20 == 0:
                        print(f"    Sample {i}: pose={pose_data is not None}, "
                              f"image={image_data.get('rgb') is not None if image_data else False}")

                except Exception as e:
                    results["failed_samples"] += 1
                    print(f"    Sample {i} failed: {e}")

                # 控制采样频率
                time.sleep(0.05)

        finally:
            env.close()

        # 计算统计数据
        if results["timing_stats"]["pose_query_times"]:
            results["timing_stats"]["pose_avg_time"] = np.mean(results["timing_stats"]["pose_query_times"])
            results["timing_stats"]["pose_max_time"] = np.max(results["timing_stats"]["pose_query_times"])

        if results["timing_stats"]["image_query_times"]:
            results["timing_stats"]["image_avg_time"] = np.mean(results["timing_stats"]["image_query_times"])
            results["timing_stats"]["image_max_time"] = np.max(results["timing_stats"]["image_query_times"])

        # 打印结果
        print(f"\n  Results:")
        print(f"    Successful samples: {results['successful_samples']}/{num_samples}")
        print(f"    Pose data success rate: {results['pose_data_count']/num_samples*100:.1f}%")
        print(f"    Image data success rate: {results['image_data_count']/num_samples*100:.1f}%")
        if results["timing_stats"].get("pose_avg_time"):
            print(f"    Pose query avg time: {results['timing_stats']['pose_avg_time']*1000:.1f}ms")
        if results["timing_stats"].get("image_avg_time"):
            print(f"    Image query avg time: {results['timing_stats']['image_avg_time']*1000:.1f}ms")

        return results

    def test_2_takeoff_stability(self, num_trials: int = 10) -> Dict:
        """
        测试2：起飞稳定性

        验证能否稳定起飞到指定位置
        """
        print("\n" + "="*60)
        print("[Test 2] Takeoff Stability")
        print("="*60)

        from starVLA.evaluation.interfaces.pymavlink_control import PymavlinkControlInterface

        config = {
            "http_base": self.http_base,
            "control_dt": 0.05,
            "use_delta": False
        }

        results = {
            "test_name": "takeoff_stability",
            "num_trials": num_trials,
            "successful_takeoffs": 0,
            "failed_takeoffs": 0,
            "takeoff_times": [],
            "final_positions": [],
            "position_errors": []
        }

        target_positions = [
            [0, 0, 1.0],
            [1, 0, 1.5],
            [0, 1, 1.5],
            [1, 1, 2.0],
            [2, 0, 1.0],
        ]

        for trial in range(num_trials):
            target_pos = target_positions[trial % len(target_positions)]
            print(f"\n  Trial {trial+1}/{num_trials}: Target position {target_pos}")

            env = PymavlinkControlInterface(env_id=0, config=config)

            try:
                # 初始化
                if not env.initialize():
                    print(f"    ✗ Initialization failed")
                    results["failed_takeoffs"] += 1
                    continue

                # 重置环境（包含起飞）
                task_config = {
                    "initial_position": target_pos,
                    "target_position": [5, 5, 2],
                    "instruction": "Test takeoff"
                }

                start_time = time.time()
                observation = env.reset(task_config)
                takeoff_time = time.time() - start_time

                # 检查最终位置
                final_pos = observation.get("position", np.zeros(3))
                position_error = np.linalg.norm(final_pos - np.array(target_pos))

                results["takeoff_times"].append(takeoff_time)
                results["final_positions"].append(final_pos.tolist())
                results["position_errors"].append(position_error)

                if position_error < 0.5:  # 50cm误差容忍
                    results["successful_takeoffs"] += 1
                    print(f"    ✓ Takeoff successful: error={position_error:.3f}m, time={takeoff_time:.1f}s")
                else:
                    results["failed_takeoffs"] += 1
                    print(f"    ✗ Takeoff failed: error={position_error:.3f}m")

            except Exception as e:
                results["failed_takeoffs"] += 1
                print(f"    ✗ Exception: {e}")

            finally:
                env.close()
                time.sleep(2)  # 等待环境完全关闭

        # 计算统计数据
        if results["takeoff_times"]:
            results["avg_takeoff_time"] = np.mean(results["takeoff_times"])
            results["max_takeoff_time"] = np.max(results["takeoff_times"])

        if results["position_errors"]:
            results["avg_position_error"] = np.mean(results["position_errors"])
            results["max_position_error"] = np.max(results["position_errors"])

        # 打印结果
        print(f"\n  Results:")
        print(f"    Successful takeoffs: {results['successful_takeoffs']}/{num_trials}")
        print(f"    Success rate: {results['successful_takeoffs']/num_trials*100:.1f}%")
        if results.get("avg_takeoff_time"):
            print(f"    Avg takeoff time: {results['avg_takeoff_time']:.1f}s")
        if results.get("avg_position_error"):
            print(f"    Avg position error: {results['avg_position_error']:.3f}m")

        return results

    def test_3_timing_analysis(self, duration: float = 10.0) -> Dict:
        """
        测试3：时序分析

        分析控制循环的时序特性
        """
        print("\n" + "="*60)
        print("[Test 3] Timing Analysis")
        print("="*60)

        from starVLA.evaluation.interfaces.pymavlink_control import PymavlinkControlInterface

        config = {
            "http_base": self.http_base,
            "control_dt": 0.05,  # 20Hz
            "use_delta": False
        }

        env = PymavlinkControlInterface(env_id=0, config=config)

        results = {
            "test_name": "timing_analysis",
            "duration": duration,
            "control_dt": config["control_dt"],
            "step_times": [],
            "step_intervals": [],
            "jitter": []
        }

        try:
            # 初始化
            if not env.initialize():
                print("  ✗ Failed to initialize environment")
                return results

            # 重置环境
            task_config = {
                "initial_position": [0, 0, 1],
                "target_position": [5, 5, 2],
                "instruction": "Timing test"
            }
            env.reset(task_config)

            print(f"  Running control loop for {duration}s...")

            start_time = time.time()
            last_step_time = start_time
            step_count = 0

            while time.time() - start_time < duration:
                step_start = time.time()

                # 执行一步
                action = np.array([0, 0, 1, 0, 0, 0, 0, 0, 0])  # 保持位置
                env.step(action)

                step_end = time.time()
                step_time = step_end - step_start
                step_interval = step_end - last_step_time

                results["step_times"].append(step_time)
                results["step_intervals"].append(step_interval)

                # 计算jitter（与期望间隔的偏差）
                jitter = abs(step_interval - config["control_dt"])
                results["jitter"].append(jitter)

                last_step_time = step_end
                step_count += 1

                if step_count % 20 == 0:
                    print(f"    Step {step_count}: time={step_time*1000:.1f}ms, "
                          f"interval={step_interval*1000:.1f}ms, jitter={jitter*1000:.1f}ms")

        finally:
            env.close()

        # 计算统计数据
        if results["step_times"]:
            results["avg_step_time"] = np.mean(results["step_times"])
            results["max_step_time"] = np.max(results["step_times"])
            results["min_step_time"] = np.min(results["step_times"])

        if results["step_intervals"]:
            results["avg_step_interval"] = np.mean(results["step_intervals"])
            results["std_step_interval"] = np.std(results["step_intervals"])

        if results["jitter"]:
            results["avg_jitter"] = np.mean(results["jitter"])
            results["max_jitter"] = np.max(results["jitter"])

        results["actual_frequency"] = 1.0 / results["avg_step_interval"] if results.get("avg_step_interval") else 0
        results["total_steps"] = len(results["step_times"])

        # 打印结果
        print(f"\n  Results:")
        print(f"    Total steps: {results['total_steps']}")
        print(f"    Avg step time: {results.get('avg_step_time', 0)*1000:.1f}ms")
        print(f"    Avg step interval: {results.get('avg_step_interval', 0)*1000:.1f}ms")
        print(f"    Target frequency: {1.0/config['control_dt']:.1f}Hz")
        print(f"    Actual frequency: {results.get('actual_frequency', 0):.1f}Hz")
        print(f"    Avg jitter: {results.get('avg_jitter', 0)*1000:.1f}ms")
        print(f"    Max jitter: {results.get('max_jitter', 0)*1000:.1f}ms")

        return results

    def test_4_multi_uav_management(self, num_uavs: int = 3) -> Dict:
        """
        测试4：多UAV动态管理

        测试动态添加/删除UAV的能力
        """
        print("\n" + "="*60)
        print("[Test 4] Multi-UAV Dynamic Management")
        print("="*60)

        import requests

        results = {
            "test_name": "multi_uav_management",
            "num_uavs": num_uavs,
            "created_uavs": [],
            "deleted_uavs": [],
            "active_uavs": []
        }

        try:
            # 创建多个UAV环境
            print(f"\n  Creating {num_uavs} UAV environments...")
            for uav_id in range(num_uavs):
                try:
                    response = requests.post(
                        f"{self.http_base}/environment/{uav_id}",
                        json={
                            "mode": "pymavlink_control",
                            "config": {
                                "http_base": self.http_base,
                                "control_dt": 0.05
                            }
                        },
                        timeout=30
                    )

                    if response.status_code == 200 and response.json().get("success"):
                        results["created_uavs"].append(uav_id)
                        print(f"    ✓ UAV {uav_id} created")
                    else:
                        print(f"    ✗ UAV {uav_id} creation failed")

                except Exception as e:
                    print(f"    ✗ UAV {uav_id} exception: {e}")

            # 查询活跃的UAV
            print(f"\n  Querying active UAVs...")
            try:
                response = requests.get(f"{self.http_base}/environments", timeout=5)
                if response.status_code == 200:
                    results["active_uavs"] = response.json().get("environments", [])
                    print(f"    Active UAVs: {results['active_uavs']}")
            except Exception as e:
                print(f"    ✗ Query failed: {e}")

            # 删除部分UAV
            print(f"\n  Deleting UAVs...")
            for uav_id in results["created_uavs"][:2]:  # 删除前2个
                try:
                    response = requests.delete(
                        f"{self.http_base}/environment/{uav_id}",
                        timeout=10
                    )

                    if response.status_code == 200 and response.json().get("success"):
                        results["deleted_uavs"].append(uav_id)
                        print(f"    ✓ UAV {uav_id} deleted")
                    else:
                        print(f"    ✗ UAV {uav_id} deletion failed")

                except Exception as e:
                    print(f"    ✗ UAV {uav_id} exception: {e}")

            # 再次查询活跃的UAV
            print(f"\n  Querying active UAVs after deletion...")
            try:
                response = requests.get(f"{self.http_base}/environments", timeout=5)
                if response.status_code == 200:
                    active_after_delete = response.json().get("environments", [])
                    print(f"    Active UAVs: {active_after_delete}")
                    results["active_after_delete"] = active_after_delete
            except Exception as e:
                print(f"    ✗ Query failed: {e}")

        except Exception as e:
            print(f"  ✗ Test failed: {e}")

        # 打印结果
        print(f"\n  Results:")
        print(f"    Created UAVs: {len(results['created_uavs'])}/{num_uavs}")
        print(f"    Deleted UAVs: {len(results['deleted_uavs'])}")
        print(f"    Final active UAVs: {results.get('active_after_delete', [])}")

        return results

    def generate_report(self):
        """生成验证报告"""
        print("\n" + "="*60)
        print("Generating Verification Report")
        print("="*60)

        report_path = self.output_dir / f"verification_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

        report = {
            "timestamp": datetime.now().isoformat(),
            "http_base": self.http_base,
            "test_results": self.test_results
        }

        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)

        print(f"  Report saved to: {report_path}")

        # 生成可视化
        self._generate_visualizations()

    def _generate_visualizations(self):
        """生成可视化图表"""
        # 时序分析可视化
        timing_results = [r for r in self.test_results if r.get("test_name") == "timing_analysis"]

        if timing_results:
            result = timing_results[0]

            fig, axes = plt.subplots(2, 2, figsize=(12, 10))

            # 1. Step时间分布
            if result.get("step_times"):
                axes[0, 0].hist(np.array(result["step_times"]) * 1000, bins=50)
                axes[0, 0].set_xlabel('Step Time (ms)')
                axes[0, 0].set_ylabel('Frequency')
                axes[0, 0].set_title('Step Time Distribution')
                axes[0, 0].axvline(result.get("avg_step_time", 0) * 1000, color='r',
                                  linestyle='--', label='Mean')
                axes[0, 0].legend()

            # 2. Step间隔分布
            if result.get("step_intervals"):
                axes[0, 1].hist(np.array(result["step_intervals"]) * 1000, bins=50)
                axes[0, 1].set_xlabel('Step Interval (ms)')
                axes[0, 1].set_ylabel('Frequency')
                axes[0, 1].set_title('Step Interval Distribution')
                axes[0, 1].axvline(result["control_dt"] * 1000, color='g',
                                  linestyle='--', label='Target')
                axes[0, 1].axvline(result.get("avg_step_interval", 0) * 1000, color='r',
                                  linestyle='--', label='Mean')
                axes[0, 1].legend()

            # 3. Jitter时间序列
            if result.get("jitter"):
                axes[1, 0].plot(np.array(result["jitter"]) * 1000)
                axes[1, 0].set_xlabel('Step')
                axes[1, 0].set_ylabel('Jitter (ms)')
                axes[1, 0].set_title('Timing Jitter Over Time')
                axes[1, 0].axhline(result.get("avg_jitter", 0) * 1000, color='r',
                                  linestyle='--', label='Mean')
                axes[1, 0].legend()

            # 4. 统计摘要
            axes[1, 1].axis('off')
            summary_text = f"""
            Timing Analysis Summary
            {'='*40}
            Total Steps: {result.get('total_steps', 0)}
            Duration: {result.get('duration', 0):.1f}s

            Step Time:
              Mean: {result.get('avg_step_time', 0)*1000:.1f}ms
              Min: {result.get('min_step_time', 0)*1000:.1f}ms
              Max: {result.get('max_step_time', 0)*1000:.1f}ms

            Step Interval:
              Target: {result.get('control_dt', 0)*1000:.1f}ms
              Mean: {result.get('avg_step_interval', 0)*1000:.1f}ms
              Std: {result.get('std_step_interval', 0)*1000:.1f}ms

            Frequency:
              Target: {1.0/result.get('control_dt', 1):.1f}Hz
              Actual: {result.get('actual_frequency', 0):.1f}Hz

            Jitter:
              Mean: {result.get('avg_jitter', 0)*1000:.1f}ms
              Max: {result.get('max_jitter', 0)*1000:.1f}ms
            """
            axes[1, 1].text(0.1, 0.5, summary_text, fontsize=10, family='monospace',
                           verticalalignment='center')

            plt.tight_layout()
            viz_path = self.output_dir / "timing_analysis.png"
            plt.savefig(viz_path, dpi=150)
            print(f"  Timing visualization saved to: {viz_path}")
            plt.close()

    def run_all_tests(self):
        """运行所有验证测试"""
        print("="*60)
        print("Mode B Verification Test Suite")
        print("="*60)
        print(f"HTTP Base: {self.http_base}")
        print(f"Output Directory: {self.output_dir}")

        # 测试1：传感器数据稳定性
        result1 = self.test_1_sensor_data_stability(num_samples=100)
        self.test_results.append(result1)

        # 测试2：起飞稳定性
        result2 = self.test_2_takeoff_stability(num_trials=10)
        self.test_results.append(result2)

        # 测试3：时序分析
        result3 = self.test_3_timing_analysis(duration=10.0)
        self.test_results.append(result3)

        # 测试4：多UAV管理
        result4 = self.test_4_multi_uav_management(num_uavs=3)
        self.test_results.append(result4)

        # 生成报告
        self.generate_report()

        print("\n" + "="*60)
        print("Verification Complete")
        print("="*60)


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description="Mode B Verification Test Suite")
    parser.add_argument("--http-base", type=str, default="http://127.0.0.1:8081",
                       help="HTTP Gateway URL")
    parser.add_argument("--output", type=str, default="mode_b_verification",
                       help="Output directory")
    args = parser.parse_args()

    suite = ModeBVerificationSuite(http_base=args.http_base, output_dir=args.output)
    suite.run_all_tests()


if __name__ == "__main__":
    main()

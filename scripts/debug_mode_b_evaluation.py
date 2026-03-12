#!/usr/bin/env python3
"""
Mode B 评估调试脚本 - 详细观测版本
Debug script for Mode B evaluation with detailed logging

功能：
1. 详细记录每一步的执行过程
2. 显示成功率计算逻辑
3. 检查时间步对齐问题
4. 可视化模型输出和实际控制
"""

import sys
import os
import time
import json
import math
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# ============================================================================
# 日志工具
# ============================================================================

class DebugLogger:
    """详细的调试日志记录器"""

    def __init__(self, log_file: str = None):
        self.log_file = log_file
        self.step_count = 0

    def log(self, category: str, message: str, level: str = "INFO"):
        """记录日志"""
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        log_msg = f"[{timestamp}] [{level}] [{category}] {message}"
        print(log_msg, flush=True)

        if self.log_file:
            with open(self.log_file, 'a') as f:
                f.write(log_msg + '\n')

    def log_step(self, step_name: str, details: Dict = None):
        """记录步骤"""
        self.step_count += 1
        self.log("STEP", f"Step {self.step_count}: {step_name}")
        if details:
            for key, value in details.items():
                self.log("STEP", f"  {key}: {value}")

    def log_separator(self, title: str = ""):
        """记录分隔线"""
        separator = "=" * 80
        if title:
            self.log("INFO", separator)
            self.log("INFO", f" {title} ".center(80, "="))
            self.log("INFO", separator)
        else:
            self.log("INFO", separator)


# ============================================================================
# 成功率计算分析
# ============================================================================

class SuccessRateAnalyzer:
    """成功率计算分析器"""

    def __init__(self, logger: DebugLogger):
        self.logger = logger
        self.success_threshold = 1.0  # 默认成功阈值：1米

    def analyze_success_criteria(self, final_pos: np.ndarray, target_pos: np.ndarray) -> Dict:
        """
        分析成功标准

        返回：
        {
            "success": bool,
            "final_distance": float,
            "threshold": float,
            "x_error": float,
            "y_error": float,
            "z_error": float,
            "explanation": str
        }
        """
        # 计算最终距离
        distance = np.linalg.norm(final_pos - target_pos)

        # 计算各轴误差
        error = final_pos - target_pos

        # 判断是否成功
        success = distance < self.success_threshold

        result = {
            "success": success,
            "final_distance": float(distance),
            "threshold": self.success_threshold,
            "x_error": float(error[0]),
            "y_error": float(error[1]),
            "z_error": float(error[2]),
            "explanation": self._generate_explanation(success, distance, error)
        }

        # 记录详细信息
        self.logger.log_separator("成功率计算分析")
        self.logger.log("SUCCESS", f"最终位置: ({final_pos[0]:.3f}, {final_pos[1]:.3f}, {final_pos[2]:.3f})")
        self.logger.log("SUCCESS", f"目标位置: ({target_pos[0]:.3f}, {target_pos[1]:.3f}, {target_pos[2]:.3f})")
        self.logger.log("SUCCESS", f"最终距离: {distance:.3f}m")
        self.logger.log("SUCCESS", f"成功阈值: {self.success_threshold}m")
        self.logger.log("SUCCESS", f"X轴误差: {error[0]:.3f}m")
        self.logger.log("SUCCESS", f"Y轴误差: {error[1]:.3f}m")
        self.logger.log("SUCCESS", f"Z轴误差: {error[2]:.3f}m")
        self.logger.log("SUCCESS", f"判定结果: {'✓ 成功' if success else '✗ 失败'}")
        self.logger.log("SUCCESS", f"说明: {result['explanation']}")

        return result

    def _generate_explanation(self, success: bool, distance: float, error: np.ndarray) -> str:
        """生成解释说明"""
        if success:
            return f"UAV到达目标位置（距离{distance:.3f}m < 阈值{self.success_threshold}m）"
        else:
            # 找出最大误差轴
            abs_error = np.abs(error)
            max_axis = np.argmax(abs_error)
            axis_names = ['X', 'Y', 'Z']

            return (f"UAV未到达目标位置（距离{distance:.3f}m > 阈值{self.success_threshold}m），"
                   f"主要误差在{axis_names[max_axis]}轴（{error[max_axis]:.3f}m）")


# ============================================================================
# 时间步对齐分析
# ============================================================================

class TimestepAlignmentAnalyzer:
    """时间步对齐分析器"""

    def __init__(self, logger: DebugLogger):
        self.logger = logger
        self.control_frequency = 5.0  # Hz，控制频率
        self.model_horizon = 10  # 模型预测horizon
        self.sim_dt = 0.02  # 仿真时间步（50Hz）

    def analyze_alignment(self, step: int, model_output: Dict, sim_state: Dict) -> Dict:
        """
        分析时间步对齐

        参数：
            step: 当前控制步数
            model_output: 模型输出 {
                "predicted_trajectory": np.ndarray,  # [H, action_dim]
                "inference_time": float,  # 推理耗时（秒）
            }
            sim_state: 仿真状态 {
                "position": np.ndarray,
                "velocity": np.ndarray,
                "timestamp": float,
            }
        """
        self.logger.log_separator(f"时间步对齐分析 - Step {step}")

        # 1. 控制周期分析
        control_dt = 1.0 / self.control_frequency
        self.logger.log("TIMING", f"控制频率: {self.control_frequency} Hz")
        self.logger.log("TIMING", f"控制周期: {control_dt:.3f}s ({control_dt*1000:.1f}ms)")

        # 2. 仿真时间步分析
        sim_steps_per_control = int(control_dt / self.sim_dt)
        self.logger.log("TIMING", f"仿真频率: {1.0/self.sim_dt:.1f} Hz")
        self.logger.log("TIMING", f"仿真时间步: {self.sim_dt:.3f}s ({self.sim_dt*1000:.1f}ms)")
        self.logger.log("TIMING", f"每个控制周期的仿真步数: {sim_steps_per_control}")

        # 3. 模型推理时间分析
        inference_time = model_output.get("inference_time", 0.0)
        self.logger.log("TIMING", f"模型推理耗时: {inference_time:.3f}s ({inference_time*1000:.1f}ms)")

        if inference_time > control_dt:
            self.logger.log("TIMING", f"⚠️ 警告: 推理时间({inference_time:.3f}s) > 控制周期({control_dt:.3f}s)", "WARN")
            self.logger.log("TIMING", f"  这会导致控制延迟，实际控制频率降低到 {1.0/inference_time:.2f} Hz", "WARN")
        else:
            remaining_time = control_dt - inference_time
            self.logger.log("TIMING", f"✓ 推理时间在控制周期内，剩余时间: {remaining_time:.3f}s")

        # 4. 模型预测horizon分析
        predicted_traj = model_output.get("predicted_trajectory")
        if predicted_traj is not None:
            horizon_length = len(predicted_traj)
            horizon_time = horizon_length * control_dt

            self.logger.log("HORIZON", f"模型预测horizon: {horizon_length} 步")
            self.logger.log("HORIZON", f"预测时间跨度: {horizon_time:.3f}s")
            self.logger.log("HORIZON", f"预测轨迹形状: {predicted_traj.shape}")

            # 检查是否使用了整个horizon
            if horizon_length != self.model_horizon:
                self.logger.log("HORIZON", f"⚠️ 警告: 实际horizon({horizon_length}) != 配置horizon({self.model_horizon})", "WARN")

        # 5. 状态同步分析
        current_pos = sim_state.get("position")
        current_vel = sim_state.get("velocity")

        if current_pos is not None:
            self.logger.log("STATE", f"当前位置: ({current_pos[0]:.3f}, {current_pos[1]:.3f}, {current_pos[2]:.3f})")

        if current_vel is not None:
            vel_norm = np.linalg.norm(current_vel)
            self.logger.log("STATE", f"当前速度: ({current_vel[0]:.3f}, {current_vel[1]:.3f}, {current_vel[2]:.3f})")
            self.logger.log("STATE", f"速度大小: {vel_norm:.3f} m/s")

        # 6. 对齐问题检测
        alignment_issues = []

        if inference_time > control_dt:
            alignment_issues.append("推理时间超过控制周期")

        if predicted_traj is not None and horizon_length != self.model_horizon:
            alignment_issues.append(f"Horizon不匹配（{horizon_length} vs {self.model_horizon}）")

        if alignment_issues:
            self.logger.log("ALIGNMENT", "⚠️ 检测到对齐问题:", "WARN")
            for issue in alignment_issues:
                self.logger.log("ALIGNMENT", f"  - {issue}", "WARN")
        else:
            self.logger.log("ALIGNMENT", "✓ 未检测到明显的对齐问题")

        return {
            "control_dt": control_dt,
            "sim_dt": self.sim_dt,
            "inference_time": inference_time,
            "horizon_length": horizon_length if predicted_traj is not None else 0,
            "alignment_issues": alignment_issues
        }


# ============================================================================
# 模型输出分析
# ============================================================================

class ModelOutputAnalyzer:
    """模型输出分析器"""

    def __init__(self, logger: DebugLogger):
        self.logger = logger

    def analyze_output(self, step: int, model_output: Dict, current_state: Dict, target_pos: np.ndarray):
        """
        分析模型输出

        参数：
            step: 当前步数
            model_output: 模型输出
            current_state: 当前状态
            target_pos: 目标位置
        """
        self.logger.log_separator(f"模型输出分析 - Step {step}")

        # 1. 提取预测轨迹
        predicted_traj = model_output.get("predicted_trajectory")
        if predicted_traj is None:
            self.logger.log("MODEL", "⚠️ 警告: 模型未输出预测轨迹", "WARN")
            return

        # 2. 分析轨迹形状
        self.logger.log("MODEL", f"预测轨迹形状: {predicted_traj.shape}")

        # 3. 分析第一步预测（即将执行的动作）
        first_action = predicted_traj[0]
        self.logger.log("MODEL", f"第一步动作（即将执行）:")

        # 假设动作格式为 [x, y, z, vx, vy, vz, ax, ay, az]
        if len(first_action) >= 3:
            self.logger.log("MODEL", f"  位置: ({first_action[0]:.3f}, {first_action[1]:.3f}, {first_action[2]:.3f})")

        if len(first_action) >= 6:
            vel = first_action[3:6]
            vel_norm = np.linalg.norm(vel)
            self.logger.log("MODEL", f"  速度: ({vel[0]:.3f}, {vel[1]:.3f}, {vel[2]:.3f}), 大小: {vel_norm:.3f} m/s")

        if len(first_action) >= 9:
            acc = first_action[6:9]
            acc_norm = np.linalg.norm(acc)
            self.logger.log("MODEL", f"  加速度: ({acc[0]:.3f}, {acc[1]:.3f}, {acc[2]:.3f}), 大小: {acc_norm:.3f} m/s²")

        # 4. 分析轨迹趋势
        if len(predicted_traj) > 1:
            # 计算轨迹的平均方向
            positions = predicted_traj[:, :3]  # 假设前3维是位置
            direction = positions[-1] - positions[0]
            direction_norm = np.linalg.norm(direction)

            if direction_norm > 0.01:
                direction_unit = direction / direction_norm
                self.logger.log("MODEL", f"轨迹方向: ({direction_unit[0]:.3f}, {direction_unit[1]:.3f}, {direction_unit[2]:.3f})")
                self.logger.log("MODEL", f"轨迹长度: {direction_norm:.3f}m")

            # 计算与目标的方向
            current_pos = current_state.get("position")
            if current_pos is not None:
                to_target = target_pos - current_pos
                to_target_norm = np.linalg.norm(to_target)

                if to_target_norm > 0.01:
                    to_target_unit = to_target / to_target_norm
                    self.logger.log("MODEL", f"目标方向: ({to_target_unit[0]:.3f}, {to_target_unit[1]:.3f}, {to_target_unit[2]:.3f})")
                    self.logger.log("MODEL", f"目标距离: {to_target_norm:.3f}m")

                    # 计算方向一致性
                    if direction_norm > 0.01:
                        dot_product = np.dot(direction_unit, to_target_unit)
                        self.logger.log("MODEL", f"方向一致性: {dot_product:.3f} (1.0=完全一致, -1.0=完全相反)")

                        if dot_product < 0:
                            self.logger.log("MODEL", "⚠️ 警告: 预测轨迹方向与目标方向相反！", "WARN")
                        elif dot_product < 0.5:
                            self.logger.log("MODEL", "⚠️ 警告: 预测轨迹方向与目标方向偏差较大", "WARN")


# ============================================================================
# 主评估函数
# ============================================================================

def debug_evaluate_single_task(
    checkpoint_path: str,
    task: Dict,
    max_steps: int = 50,
    log_file: str = None
):
    """
    调试评估单个任务

    参数：
        checkpoint_path: 模型检查点路径
        task: 任务定义 {
            "initial_position": [x, y, z],
            "target_position": [x, y, z],
            "instruction": str
        }
        max_steps: 最大步数
        log_file: 日志文件路径
    """
    # 初始化日志
    logger = DebugLogger(log_file)
    logger.log_separator("Mode B 评估调试开始")

    # 初始化分析器
    success_analyzer = SuccessRateAnalyzer(logger)
    timing_analyzer = TimestepAlignmentAnalyzer(logger)
    model_analyzer = ModelOutputAnalyzer(logger)

    # 记录任务信息
    logger.log("TASK", f"指令: {task['instruction']}")
    logger.log("TASK", f"初始位置: {task['initial_position']}")
    logger.log("TASK", f"目标位置: {task['target_position']}")
    logger.log("TASK", f"最大步数: {max_steps}")

    # TODO: 这里需要实际的模型加载和评估逻辑
    # 以下是示例代码，展示如何使用分析器

    logger.log_separator("开始闭环控制")

    # 模拟控制循环
    for step in range(max_steps):
        logger.log_step(f"控制步 {step+1}/{max_steps}")

        # 1. 获取当前状态（示例）
        current_state = {
            "position": np.array([0.0, 0.0, 1.0]),  # 示例位置
            "velocity": np.array([0.1, 0.0, 0.0]),  # 示例速度
            "timestamp": time.time()
        }

        # 2. 模型推理（示例）
        inference_start = time.time()
        # model_output = model.predict(current_state, task['instruction'])
        model_output = {
            "predicted_trajectory": np.random.randn(10, 9),  # 示例输出
            "inference_time": time.time() - inference_start
        }

        # 3. 分析模型输出
        model_analyzer.analyze_output(
            step=step,
            model_output=model_output,
            current_state=current_state,
            target_pos=np.array(task['target_position'])
        )

        # 4. 分析时间步对齐
        timing_analyzer.analyze_alignment(
            step=step,
            model_output=model_output,
            sim_state=current_state
        )

        # 5. 执行控制（示例）
        # send_control_command(model_output['predicted_trajectory'][0])

        # 6. 等待下一个控制周期
        time.sleep(0.2)  # 5Hz控制频率

        # 7. 检查是否到达目标
        distance = np.linalg.norm(current_state["position"] - np.array(task['target_position']))
        if distance < 1.0:
            logger.log("CONTROL", f"✓ 到达目标！距离: {distance:.3f}m")
            break

    # 最终分析
    final_pos = current_state["position"]
    target_pos = np.array(task['target_position'])

    success_result = success_analyzer.analyze_success_criteria(final_pos, target_pos)

    logger.log_separator("评估完成")
    logger.log("RESULT", f"最终结果: {'成功' if success_result['success'] else '失败'}")
    logger.log("RESULT", f"最终距离: {success_result['final_distance']:.3f}m")

    return success_result


# ============================================================================
# 命令行接口
# ============================================================================

def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description="Mode B 评估调试脚本")
    parser.add_argument("--checkpoint", type=str, required=True, help="模型检查点路径")
    parser.add_argument("--instruction", type=str, default="Fly forward 5 meters", help="任务指令")
    parser.add_argument("--target-x", type=float, default=5.0, help="目标X坐标")
    parser.add_argument("--target-y", type=float, default=0.0, help="目标Y坐标")
    parser.add_argument("--target-z", type=float, default=1.0, help="目标Z坐标")
    parser.add_argument("--max-steps", type=int, default=50, help="最大控制步数")
    parser.add_argument("--log-file", type=str, default=None, help="日志文件路径")

    args = parser.parse_args()

    # 构建任务
    task = {
        "initial_position": [0.0, 0.0, 1.0],
        "target_position": [args.target_x, args.target_y, args.target_z],
        "instruction": args.instruction
    }

    # 运行调试评估
    result = debug_evaluate_single_task(
        checkpoint_path=args.checkpoint,
        task=task,
        max_steps=args.max_steps,
        log_file=args.log_file
    )

    print("\n" + "="*80)
    print("评估结果:")
    print(f"  成功: {result['success']}")
    print(f"  最终距离: {result['final_distance']:.3f}m")
    print(f"  成功阈值: {result['threshold']}m")
    print(f"  说明: {result['explanation']}")
    print("="*80)


if __name__ == "__main__":
    main()

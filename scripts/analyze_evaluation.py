#!/usr/bin/env python3
"""
评估结果分析脚本
Analyze evaluation results from training log
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional


def extract_evaluation_results(log_file: Path, step: int) -> Optional[Dict]:
    """从训练日志中提取指定步骤的评估结果"""

    if not log_file.exists():
        print(f"错误: 日志文件不存在: {log_file}")
        return None

    # 读取 JSONL 日志文件
    results = []
    with open(log_file, 'r') as f:
        for line in f:
            try:
                entry = json.loads(line.strip())
                if entry.get('step') == step and 'eval' in entry:
                    results.append(entry)
            except json.JSONDecodeError:
                continue

    if not results:
        print(f"未找到步骤 {step} 的评估结果")
        return None

    # 返回最新的评估结果
    return results[-1]


def analyze_metrics(eval_data: Dict) -> Dict:
    """分析评估指标"""

    eval_metrics = eval_data.get('eval', {})

    analysis = {
        'step': eval_data.get('step'),
        'metrics': {},
        'summary': []
    }

    # 提取关键指标
    ndtw_mean = eval_metrics.get('ndtw_mean')
    ndtw_std = eval_metrics.get('ndtw_std')
    ate_mean = eval_metrics.get('ate_mean')
    ate_std = eval_metrics.get('ate_std')
    fde_mean = eval_metrics.get('fde_mean')
    fde_std = eval_metrics.get('fde_std')

    analysis['metrics'] = {
        'NDTW': {'mean': ndtw_mean, 'std': ndtw_std},
        'ATE': {'mean': ate_mean, 'std': ate_std},
        'FDE': {'mean': fde_mean, 'std': fde_std}
    }

    # 生成分析摘要
    if ndtw_mean is not None:
        analysis['summary'].append(f"NDTW: {ndtw_mean:.4f} (±{ndtw_std:.4f})")

        # 与基线对比
        baseline_ndtw = 0.0018  # 16GB 数据的基线
        if ndtw_mean > baseline_ndtw:
            improvement = (ndtw_mean - baseline_ndtw) / baseline_ndtw * 100
            analysis['summary'].append(f"相比基线 (0.0018) 提升: {improvement:.1f}%")
        else:
            analysis['summary'].append(f"警告: NDTW 低于基线 (0.0018)")

    if ate_mean is not None:
        analysis['summary'].append(f"ATE: {ate_mean:.2f} (±{ate_std:.2f})")

    if fde_mean is not None:
        analysis['summary'].append(f"FDE: {fde_mean:.2f} (±{fde_std:.2f})")

    return analysis


def recommend_next_action(analysis: Dict) -> str:
    """根据评估结果推荐下一步行动"""

    ndtw_mean = analysis['metrics']['NDTW']['mean']

    if ndtw_mean is None:
        return "无法提供建议: 缺少 NDTW 指标"

    # 判断是否需要超参数搜索
    if ndtw_mean < 0.5:
        return "建议: 执行超参数搜索以提升性能"
    elif ndtw_mean < 0.7:
        return "建议: 继续训练，性能有提升空间"
    else:
        return "建议: 性能良好，继续完整训练"


def main():
    if len(sys.argv) < 2:
        print("用法: python analyze_evaluation.py <log_file> [step]")
        print("示例: python analyze_evaluation.py outputs/uav_vla_delta_depth/uav_vla_delta_depth_fulldata/training_log.jsonl 4000")
        sys.exit(1)

    log_file = Path(sys.argv[1])
    step = int(sys.argv[2]) if len(sys.argv) > 2 else 4000

    print(f"=" * 60)
    print(f"评估结果分析 - 步骤 {step}")
    print(f"=" * 60)
    print()

    # 提取评估结果
    eval_data = extract_evaluation_results(log_file, step)
    if not eval_data:
        sys.exit(1)

    # 分析指标
    analysis = analyze_metrics(eval_data)

    # 打印结果
    print("评估指标:")
    print("-" * 60)
    for line in analysis['summary']:
        print(f"  {line}")
    print()

    # 推荐下一步行动
    recommendation = recommend_next_action(analysis)
    print("下一步行动:")
    print("-" * 60)
    print(f"  {recommendation}")
    print()

    # 输出完整指标（JSON 格式）
    print("完整指标 (JSON):")
    print("-" * 60)
    print(json.dumps(analysis['metrics'], indent=2, ensure_ascii=False))
    print()

    return 0


if __name__ == '__main__':
    sys.exit(main())

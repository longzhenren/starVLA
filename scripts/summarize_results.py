#!/usr/bin/env python3
"""
实验结果摘要脚本
Summarize experiment results from training logs
"""

import json
import sys
from pathlib import Path
from typing import Dict, List


def load_jsonl_log(log_file: Path) -> List[Dict]:
    """加载 JSONL 训练日志"""
    entries = []
    with open(log_file, 'r') as f:
        for line in f:
            try:
                entries.append(json.loads(line.strip()))
            except json.JSONDecodeError:
                continue
    return entries


def extract_evaluation_results(entries: List[Dict]) -> Dict[int, Dict]:
    """提取所有评估结果"""
    eval_results = {}
    for entry in entries:
        if 'eval' in entry and entry.get('step'):
            step = entry['step']
            eval_results[step] = {
                'step': step,
                'ndtw_mean': entry['eval'].get('ndtw_mean'),
                'ndtw_std': entry['eval'].get('ndtw_std'),
                'ate_mean': entry['eval'].get('ate_mean'),
                'ate_std': entry['eval'].get('ate_std'),
                'fde_mean': entry['eval'].get('fde_mean'),
                'fde_std': entry['eval'].get('fde_std'),
            }
    return eval_results


def print_summary(log_file: Path):
    """打印实验结果摘要"""

    print("=" * 70)
    print("Delta + Depth 全量数据 LoRA 微调实验结果摘要")
    print("Experiment Results Summary: Delta + Depth Full-Data LoRA Fine-Tuning")
    print("=" * 70)
    print()

    # 加载日志
    entries = load_jsonl_log(log_file)
    print(f"总日志条目: {len(entries)}")

    # 提取评估结果
    eval_results = extract_evaluation_results(entries)
    print(f"评估点数量: {len(eval_results)}")
    print()

    if not eval_results:
        print("未找到评估结果")
        return

    # 打印评估结果
    print("-" * 70)
    print("评估结果 (Evaluation Results)")
    print("-" * 70)
    print()

    for step in sorted(eval_results.keys()):
        result = eval_results[step]
        print(f"步骤 {step}:")
        print(f"  NDTW: {result['ndtw_mean']:.4f} (±{result['ndtw_std']:.4f})")
        print(f"  ATE:  {result['ate_mean']:.2f} (±{result['ate_std']:.2f})")
        print(f"  FDE:  {result['fde_mean']:.2f} (±{result['fde_std']:.2f})")
        print()

    # 性能对比
    if 4000 in eval_results:
        print("-" * 70)
        print("性能对比 (Performance Comparison)")
        print("-" * 70)
        print()

        baseline_ndtw = 0.0018
        baseline_ate = 87.95
        baseline_fde = 87.79

        current = eval_results[4000]

        print("基线 (16GB 数据):")
        print(f"  NDTW: {baseline_ndtw:.4f}")
        print(f"  ATE:  {baseline_ate:.2f}")
        print(f"  FDE:  {baseline_fde:.2f}")
        print()

        print("当前 (345GB 数据):")
        print(f"  NDTW: {current['ndtw_mean']:.4f}")
        print(f"  ATE:  {current['ate_mean']:.2f}")
        print(f"  FDE:  {current['fde_mean']:.2f}")
        print()

        ndtw_improvement = (current['ndtw_mean'] - baseline_ndtw) / baseline_ndtw * 100
        ate_improvement = (baseline_ate - current['ate_mean']) / baseline_ate * 100
        fde_improvement = (baseline_fde - current['fde_mean']) / baseline_fde * 100

        print("改进幅度:")
        print(f"  NDTW 提升: +{ndtw_improvement:.1f}%")
        print(f"  ATE 降低:  -{ate_improvement:.1f}%")
        print(f"  FDE 降低:  -{fde_improvement:.1f}%")
        print()

    # 训练损失趋势
    print("-" * 70)
    print("训练损失趋势 (Training Loss Trend)")
    print("-" * 70)
    print()

    loss_entries = [e for e in entries if 'train' in e and 'total_loss' in e['train']]
    if loss_entries:
        # 取前10个、中间10个、最后10个
        n = len(loss_entries)
        sample_indices = list(range(0, min(10, n))) + \
                        list(range(max(10, n//2 - 5), min(n, n//2 + 5))) + \
                        list(range(max(0, n - 10), n))
        sample_indices = sorted(set(sample_indices))

        print(f"初始损失 (步骤 {loss_entries[0]['step']}): {loss_entries[0]['train']['total_loss']:.4f}")
        if n > 1:
            print(f"当前损失 (步骤 {loss_entries[-1]['step']}): {loss_entries[-1]['train']['total_loss']:.4f}")
        print()

    print("=" * 70)
    print("摘要完成")
    print("=" * 70)


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("用法: python summarize_results.py <log_file>")
        print("示例: python summarize_results.py outputs/uav_vla_delta_depth/uav_vla_delta_depth_fulldata/training_log.jsonl")
        sys.exit(1)

    log_file = Path(sys.argv[1])
    if not log_file.exists():
        print(f"错误: 日志文件不存在: {log_file}")
        sys.exit(1)

    print_summary(log_file)

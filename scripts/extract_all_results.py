#!/usr/bin/env python3
"""
实时提取所有实验结果
Extract all experiment results in real-time
"""

import re
import json
from pathlib import Path
from datetime import datetime

EXPERIMENTS = {
    "Phase 3": [
        "phase3_full_10k",
        "phase3_compare_6k",
        "phase3_compare_8k",
        "phase3_eval_500",
    ],
    "Phase 4": [
        "phase4_depth_no_time",
        "phase4_depth_with_time",
    ],
    "Phase 5": [
        "phase5_pva_gr00t_4k",
        "phase5_va_gr00t_4k",
        "phase5_pva_gr00t_10k",
        "phase5_va_gr00t_10k",
        "phase5_pva_oft_4k",
        "phase5_va_oft_4k",
    ],
}

def extract_metrics_from_log(log_file: Path) -> dict:
    """从日志文件提取指标"""
    if not log_file.exists():
        return {}

    metrics = {}
    with open(log_file, 'r') as f:
        content = f.read()

        # 提取最终NDTW
        ndtw_matches = re.findall(r'eval/ndtw_mean[:\s]+([0-9.]+)', content)
        if ndtw_matches:
            metrics['ndtw'] = float(ndtw_matches[-1])

        # 提取ATE
        ate_matches = re.findall(r'eval/ate_mean[:\s]+([0-9.]+)', content)
        if ate_matches:
            metrics['ate'] = float(ate_matches[-1])

        # 提取FDE
        fde_matches = re.findall(r'eval/fde_mean[:\s]+([0-9.]+)', content)
        if fde_matches:
            metrics['fde'] = float(fde_matches[-1])

        # 检查是否完成
        metrics['completed'] = 'Training complete' in content

        # 提取训练步数
        step_matches = re.findall(r'Step (\d+)/', content)
        if step_matches:
            metrics['last_step'] = int(step_matches[-1])

    return metrics

def main():
    results = {}

    for phase, exp_list in EXPERIMENTS.items():
        results[phase] = {}

        for exp_id in exp_list:
            # 确定日志文件路径
            if "phase3" in exp_id:
                log_file = Path(f"outputs/phase3_logs/{exp_id}_final.log")
            elif "phase4" in exp_id:
                log_file = Path(f"outputs/phase4_logs/{exp_id}_final.log")
            elif "phase5" in exp_id:
                log_file = Path(f"outputs/phase5_logs/{exp_id}_final.log")
            else:
                log_file = Path(f"outputs/phase3_logs/{exp_id}.log")

            metrics = extract_metrics_from_log(log_file)
            results[phase][exp_id] = metrics

    # 保存结果
    output_file = Path("outputs/all_experiments_results.json")
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)

    # 打印摘要
    print("=" * 80)
    print(f"实验结果汇总 - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)

    for phase, exp_dict in results.items():
        print(f"\n{phase}:")
        print("-" * 80)

        for exp_id, metrics in exp_dict.items():
            status = "✓" if metrics.get('completed') else "⚙" if metrics.get('last_step') else "⏳"
            ndtw = f"{metrics.get('ndtw', 0):.5f}" if 'ndtw' in metrics else "-"
            ate = f"{metrics.get('ate', 0):.4f}" if 'ate' in metrics else "-"
            fde = f"{metrics.get('fde', 0):.4f}" if 'fde' in metrics else "-"
            step = metrics.get('last_step', 0)

            print(f"{status} {exp_id:<25} NDTW={ndtw:<8} ATE={ate:<8} FDE={fde:<8} Step={step}")

    print("\n" + "=" * 80)
    print(f"结果已保存到: {output_file}")

if __name__ == "__main__":
    main()

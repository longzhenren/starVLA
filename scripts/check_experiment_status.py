#!/usr/bin/env python3
"""
实验状态检查脚本
Check status of all running experiments
"""

import json
from pathlib import Path
from datetime import datetime

def check_hp_search():
    """检查HP搜索状态"""
    results_file = Path("outputs/hp_search/hp_search_results.json")
    if not results_file.exists():
        print("❌ HP search results not found")
        return

    with open(results_file) as f:
        results = json.load(f)

    completed = [r for r in results if r.get('status') == 'completed']
    timeout = [r for r in results if r.get('status') == 'timeout']

    print(f"\n{'='*60}")
    print("HP SEARCH STATUS")
    print(f"{'='*60}")
    print(f"✓ Completed: {len(completed)}/16")
    print(f"⏱ Timeout: {len(timeout)}/16")

    if completed:
        best = max(completed, key=lambda x: x['best_ndtw'])
        print(f"\n🏆 Best Config: {best['run_id']}")
        print(f"   NDTW: {best['best_ndtw']:.4f} ± {best['ndtw_std']:.4f}")
        print(f"   Step: {best['best_step']}")

def check_loss_search():
    """检查Loss搜索状态"""
    results_file = Path("outputs/loss_search/loss_search_results.json")
    if not results_file.exists():
        print("\n❌ Loss search results not found")
        return

    with open(results_file) as f:
        results = json.load(f)

    completed = [r for r in results if r.get('status') == 'completed']

    print(f"\n{'='*60}")
    print("LOSS SEARCH STATUS")
    print(f"{'='*60}")
    print(f"⏳ Completed: {len(completed)}/24")
    print(f"   Progress: {len(completed)/24*100:.1f}%")

    if completed:
        best = max(completed, key=lambda x: x['best_ndtw'])
        print(f"\n🏆 Best Config (so far): {best['run_id']}")
        print(f"   NDTW: {best['best_ndtw']:.4f}")

def check_ablation_experiments():
    """检查消融实验状态"""
    ablation_dir = Path("outputs/ablation")
    if not ablation_dir.exists():
        print("\n❌ Ablation experiments not started")
        return

    experiments = {
        'B1_no_endpoint': 'Endpoint Loss',
        'B2_no_smoothness': 'Smoothness Loss',
        'B3_no_physics': 'Physics Loss',
        'B4_no_directional': 'Directional Loss',
        'B5_full': 'Full (Baseline)',
        'B6_base_only': 'Base Only'
    }

    print(f"\n{'='*60}")
    print("ABLATION EXPERIMENTS STATUS")
    print(f"{'='*60}")

    for exp_id, exp_name in experiments.items():
        exp_dir = ablation_dir / exp_id
        if exp_dir.exists():
            summary_file = exp_dir / "training_summary.json"
            if summary_file.exists():
                with open(summary_file) as f:
                    summary = json.load(f)
                ndtw = summary.get('best_ndtw', 'N/A')
                print(f"✓ {exp_name:20s}: NDTW={ndtw}")
            else:
                print(f"⏳ {exp_name:20s}: Running...")
        else:
            print(f"❌ {exp_name:20s}: Not started")

def main():
    print("\n" + "="*60)
    print("EXPERIMENT STATUS DASHBOARD")
    print("="*60)
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    check_hp_search()
    check_loss_search()
    check_ablation_experiments()

    print("\n" + "="*60)

if __name__ == "__main__":
    main()

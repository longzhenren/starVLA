#!/usr/bin/env python3
"""
Generate comparison report from VALID E2E test results only.
Filters out reports with incorrect nDTW calculations (values > 1).
"""

import json
import glob
import os
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

def load_test_report(filepath: str) -> Dict:
    """Load a test report JSON file."""
    with open(filepath, 'r') as f:
        return json.load(f)

def is_valid_ndtw(ndtw_mean: float) -> bool:
    """Check if nDTW value is in valid range (0, 1]."""
    return 0 < ndtw_mean <= 1.0

def analyze_valid_reports(reports_dir: str) -> List[Dict]:
    """Analyze only valid test reports (correct nDTW calculation)."""
    report_files = sorted(glob.glob(os.path.join(reports_dir, 'e2e_test_report_*.json')))

    results = []
    invalid_count = 0

    for report_file in report_files:
        report = load_test_report(report_file)
        timestamp = report.get('timestamp', 'unknown')
        summary = report.get('summary', {})
        num_samples = report.get('num_samples', 0)

        # Extract metrics
        ndtw_mean = summary.get('ndtw', {}).get('mean', 0)
        ndtw_std = summary.get('ndtw', {}).get('std', 0)
        ate_mean = summary.get('ate', {}).get('mean', 0)
        ate_std = summary.get('ate', {}).get('std', 0)
        fde_mean = summary.get('fde', {}).get('mean', 0)
        fde_std = summary.get('fde', {}).get('std', 0)
        inference_time_mean = summary.get('inference_time', {}).get('mean', 0)

        # Filter out invalid nDTW values
        if not is_valid_ndtw(ndtw_mean):
            invalid_count += 1
            print(f"⚠️  Skipping {timestamp}: Invalid nDTW = {ndtw_mean:.4f} (outside range (0,1])")
            continue

        results.append({
            'timestamp': timestamp,
            'filepath': report_file,
            'num_samples': num_samples,
            'ndtw_mean': ndtw_mean,
            'ndtw_std': ndtw_std,
            'ate_mean': ate_mean,
            'ate_std': ate_std,
            'fde_mean': fde_mean,
            'fde_std': fde_std,
            'inference_time': inference_time_mean
        })

    # Sort by nDTW (higher is better)
    results.sort(key=lambda x: x['ndtw_mean'], reverse=True)

    print(f"\n✅ Valid reports: {len(results)}")
    print(f"❌ Invalid reports (skipped): {invalid_count}")

    return results

def print_comparison_table(results: List[Dict]):
    """Print a formatted comparison table."""
    print("\n" + "="*120)
    print("COMPREHENSIVE E2E TEST RESULTS COMPARISON (VALID REPORTS ONLY)")
    print("="*120)
    print(f"\nTotal valid test runs: {len(results)}")
    print(f"Metric: nDTW (Normalized Dynamic Time Warping) - Higher is Better (range: 0-1)")
    print(f"        ATE (Absolute Trajectory Error) - Lower is Better (meters)")
    print(f"        FDE (Final Displacement Error) - Lower is Better (meters)")
    print("\n" + "-"*120)
    print(f"{'Rank':<6} {'Timestamp':<18} {'nDTW':<20} {'ATE (m)':<20} {'FDE (m)':<20} {'Samples':<8} {'Inf Time (s)':<12}")
    print("-"*120)

    for i, result in enumerate(results, 1):
        ndtw_str = f"{result['ndtw_mean']:.4f} ± {result['ndtw_std']:.4f}"
        ate_str = f"{result['ate_mean']:.4f} ± {result['ate_std']:.4f}"
        fde_str = f"{result['fde_mean']:.4f} ± {result['fde_std']:.4f}"

        marker = "🏆" if i == 1 else "  "
        print(f"{marker} {i:<4} {result['timestamp']:<18} {ndtw_str:<20} {ate_str:<20} {fde_str:<20} {result['num_samples']:<8} {result['inference_time']:.4f}")

    print("-"*120)

    # Print best model details
    if results:
        best = results[0]
        print(f"\n🏆 BEST MODEL:")
        print(f"   Timestamp: {best['timestamp']}")
        print(f"   nDTW: {best['ndtw_mean']:.4f} ± {best['ndtw_std']:.4f}")
        print(f"   ATE:  {best['ate_mean']:.4f} ± {best['ate_std']:.4f} meters")
        print(f"   FDE:  {best['fde_mean']:.4f} ± {best['fde_std']:.4f} meters")
        print(f"   Inference Time: {best['inference_time']:.4f} seconds")
        print(f"   Samples Tested: {best['num_samples']}")

        # Calculate improvement over worst
        worst = results[-1]
        improvement = ((best['ndtw_mean'] - worst['ndtw_mean']) / worst['ndtw_mean']) * 100
        print(f"\n   Improvement over worst: {improvement:.2f}%")

    print("\n" + "="*120)

def save_detailed_report(results: List[Dict], output_file: str):
    """Save detailed report to JSON file."""
    report = {
        'total_valid_runs': len(results),
        'best_model': results[0] if results else None,
        'all_results': results,
        'summary': {
            'best_ndtw': results[0]['ndtw_mean'] if results else 0,
            'worst_ndtw': results[-1]['ndtw_mean'] if results else 0,
            'mean_ndtw': np.mean([r['ndtw_mean'] for r in results]) if results else 0,
            'std_ndtw': np.std([r['ndtw_mean'] for r in results]) if results else 0
        }
    }

    with open(output_file, 'w') as f:
        json.dump(report, f, indent=2)

    print(f"\nDetailed report saved to: {output_file}")

def main():
    reports_dir = '/home/user/vla/starVLA/outputs/e2e_tests'
    output_file = '/home/user/vla/starVLA/outputs/e2e_tests/valid_comparison.json'

    print("Analyzing E2E test reports (filtering invalid nDTW values)...")
    results = analyze_valid_reports(reports_dir)

    if not results:
        print("❌ No valid test reports found!")
        return

    print_comparison_table(results)
    save_detailed_report(results, output_file)

    print("\n✅ Analysis complete!")

if __name__ == '__main__':
    main()

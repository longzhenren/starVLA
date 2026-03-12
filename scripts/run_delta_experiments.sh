#!/bin/bash
# Run delta experiments to validate attitude impact
# 运行delta实验以验证姿态信息的影响

export HF_ENDPOINT=https://hf-mirror.com
export TOKENIZERS_PARALLELISM=false

# Experiment 1: Baseline (no delta, no attitude)
echo "=== Experiment 1: Baseline (PVA, absolute) ==="
python3 -m starVLA.training.train_uav_vla \
  --config_yaml starVLA/config/training/uav_vla_delta_baseline.yaml \
  run_id=delta_exp1_baseline_pva_abs \
  run_root_dir=outputs/delta_experiments

# Experiment 2: Delta position only
echo "=== Experiment 2: Delta Position (PVA, pos_delta) ==="
python3 -m starVLA.training.train_uav_vla \
  --config_yaml starVLA/config/training/uav_vla_delta_pos.yaml \
  run_id=delta_exp2_pva_pos_delta \
  run_root_dir=outputs/delta_experiments

# Experiment 3: Delta position + attitude
echo "=== Experiment 3: Delta with Attitude (PVA+W, pos_delta+att_delta) ==="
python3 -m starVLA.training.train_uav_vla \
  --config_yaml starVLA/config/training/uav_vla_delta_with_att.yaml \
  run_id=delta_exp3_pvaw_delta \
  run_root_dir=outputs/delta_experiments

echo "✓ All delta experiments completed"

#!/usr/bin/env bash
set -euo pipefail

cd /root/shared-nvme/zhangzhibo/starvla_0310/starVLA
export PYTHONPATH=/root/shared-nvme/zhangzhibo/starvla_0310/starVLA

RUN_ROOT="/tmp/exp001_e2e_norm"
mkdir -p "${RUN_ROOT}"

ts="$(date +%Y%m%d_%H%M%S)"
run_id="exp001_qwen3-4b_depth_gr00t_pwva_promptinj_full_epoch_lora_wandb_${ts}"

exec conda run -p /root/miniconda3/envs/uav-vla-clean --no-capture-output python -m starVLA.training.train_uav_vla \
  --config_yaml starVLA/config/training/experiment_matrix_2026/exp001.yaml \
  run_root_dir="${RUN_ROOT}" \
  run_id="${run_id}" \
  trackers=[jsonl,wandb] \
  wandb_entity=amurbuaa \
  framework.qwenvl.use_depth=false \
  framework.qwenvl.attn_implementation=sdpa \
  datasets.vla_data.data_dir=/root/shared-nvme/zhangzhibo/uav-flow3-3 \
  datasets.vla_data.use_depth=false \
  datasets.vla_data.frequency=10 \
  datasets.vla_data.norm_method=percentile \
  datasets.vla_data.max_val_samples=64 \
  datasets.vla_data.num_workers=2 \
  datasets.vla_data.per_device_batch_size=8 \
  trainer.epochs=1 \
  trainer.eval_interval=100000000 \
  trainer.save_interval=10000 \
  trainer.logging_frequency=10 \
  data.frequency=10 \
  data.data_root_dir=/root/shared-nvme/zhangzhibo/uav-flow3-3 \
  data.norm_method=percentile \
  depth_expert.enabled=false

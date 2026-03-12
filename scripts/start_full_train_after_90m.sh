#!/usr/bin/env bash
set -euo pipefail

sleep 5400
echo "[scheduled_start] $(date +%Y-%m-%dT%H:%M:%S%z)"

exec /home/user/vla/starVLA/scripts/run_exp009_full_epoch_lora_wandb.sh


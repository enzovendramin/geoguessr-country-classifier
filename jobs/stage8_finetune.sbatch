#!/bin/bash
# Stage 8: StreetCLIP partial fine-tuning on P2 (2,000 images per country), three configurations
# (approved 2026-11-21), all with batch size 32, 5 epochs, head started from the linear probe of P2
# (91.4% on validation), best epoch kept:
#   A  last 4 blocks, backbone learning rate 1e-5
#   B  last 6 blocks, backbone learning rate 1e-5   (A vs B: number of unfrozen blocks)
#   C  last 4 blocks, backbone learning rate 3e-5   (A vs C: learning rate)
# Fits a 10 GB RTX 3080 (check run: 5.9 GB with 4 blocks; ~8.3 GB estimated with 6).
# The probe is retrained here from the DCE embeddings of P2, so no file has to be copied to the cluster.
# Submit from the repository root:  sbatch jobs/stage8_finetune.sbatch

#SBATCH --job-name=geo-s8-finetune
#SBATCH --partition=gpu_prod_long,gpu_prod_night
#SBATCH --nodes=1
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/venvs/geoguessr/bin/activate
export HF_HUB_OFFLINE=1   # StreetCLIP weights are already in ~/.cache/huggingface

echo "node: $(hostname) | gpu: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
# Resumable: the probe and the runs already finished (metrics_val.json present) are skipped.
is_done() { compgen -G "outputs/runs/*_$1/metrics_val.json" > /dev/null || compgen -G "outputs/runs/*_$1_[0-9]*/metrics_val.json" > /dev/null; }

if is_done probe_streetclip_p2_for_ft; then
  echo "probe_streetclip_p2_for_ft: already done, skipped"
else
  python scripts/train_linear_probe.py --encoder streetclip --train train_p2 --name probe_streetclip_p2_for_ft
fi
probe=$(ls -d outputs/runs/*_probe_streetclip_p2_for_ft* | tail -1)/probe.joblib

run() {  # run <name> <override>...
  local name=$1; shift
  if is_done "$name"; then echo "$name: already done, skipped"; return; fi
  local sets=()
  for s in "$@"; do sets+=(--set "$s"); done
  python scripts/finetune_streetclip.py --train train_p2 --name "$name" --probe "$probe" --workers 6 "${sets[@]}" \
      || echo "FAILED: $name"
}

run ft_p2_b4_lr1e-5  model.unfreeze_blocks=4 training.lr_backbone=1.0e-5
run ft_p2_b6_lr1e-5  model.unfreeze_blocks=6 training.lr_backbone=1.0e-5
run ft_p2_b4_lr3e-5  model.unfreeze_blocks=4 training.lr_backbone=3.0e-5

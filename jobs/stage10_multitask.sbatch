#!/bin/bash
# Stage 10b: multi-task training (protocol approved 2026-11-22, PROJECT.md §2 and §6.3).
# Auxiliary targets: climate zone and land cover class of the photo's location (OSV-5M columns, read from
# data/manifests/location_attributes.csv, or from data/raw/train.csv if absent), loss = country + 0.5 x (climate + land cover), weight fixed in advance; only the
# country output is evaluated and selects the best epoch.
#   CNN of stages 9-10 (one-cycle, no dropout, 60 epochs, P1): 3 runs with the auxiliary heads (training
#   seeds 42, 43, 44) and 2 new runs without them (seeds 43, 44; seed 42 is 2026-11-21_cnn_combined_60ep).
#   About 29 min each on an RTX 3080.
#   Fine-tuned StreetCLIP: configuration C (last 4 blocks, backbone learning rate 3e-5, P2, head started
#   from the P2 probe) + the auxiliary heads, started at zero. About 45 min.
# Submit from the repository root:  sbatch jobs/stage10_multitask.sbatch

#SBATCH --job-name=geo-s10-multitask
#SBATCH --partition=gpu_prod_long,gpu_prod_night
#SBATCH --nodes=1
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/venvs/geoguessr/bin/activate
export HF_HUB_OFFLINE=1   # StreetCLIP weights are already in ~/.cache/huggingface

echo "node: $(hostname) | gpu: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
# Resumable: runs already finished (metrics_val.json present) are skipped.
is_done() { compgen -G "outputs/runs/*_$1/metrics_val.json" > /dev/null || compgen -G "outputs/runs/*_$1_[0-9]*/metrics_val.json" > /dev/null; }

AUX=("auxiliary.targets=[climate,land_cover]" "auxiliary.weight=0.5")

cnn() {  # cnn <name> <seed> <override>...
  local name=$1 seed=$2; shift 2
  if is_done "$name"; then echo "$name: already done, skipped"; return; fi
  local sets=()
  for s in training.scheduler=one_cycle model.dropout=0.0 training.epochs=60 "$@"; do sets+=(--set "$s"); done
  python scripts/train.py --train train_p1 --name "$name" --seed "$seed" --workers 6 "${sets[@]}" \
      || echo "FAILED: $name"
}

cnn cnn_multitask_s42 42 "${AUX[@]}"
cnn cnn_multitask_s43 43 "${AUX[@]}"
cnn cnn_multitask_s44 44 "${AUX[@]}"
cnn cnn_combined_60ep_s43 43
cnn cnn_combined_60ep_s44 44

name=ft_p2_b4_lr3e-5_multitask
if is_done "$name"; then
  echo "$name: already done, skipped"
else
  probe=$(ls -d outputs/runs/*_probe_streetclip_p2_for_ft* | tail -1)/probe.joblib
  python scripts/finetune_streetclip.py --train train_p2 --name "$name" --probe "$probe" --workers 6 \
      --set model.unfreeze_blocks=4 --set training.lr_backbone=3.0e-5 \
      --set "${AUX[0]}" --set "${AUX[1]}" || echo "FAILED: $name"
fi

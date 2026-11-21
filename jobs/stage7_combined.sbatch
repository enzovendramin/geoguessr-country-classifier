#!/bin/bash
# Stage 7, closing run: the two changes that helped most and can be combined without changing the
# model size (one-cycle schedule + no dropout), for 30 epochs (same budget as the ablations) and
# 60 epochs (the baseline was still improving at epoch 30). P1, training seed 42, as the ablations.
# Chosen on validation with one seed: the result is slightly optimistic.
# Submit from the repository root:  sbatch jobs/stage7_combined.sbatch

#SBATCH --job-name=geo-s7-combined
#SBATCH --partition=gpu_prod_long,gpu_prod_night
#SBATCH --nodes=1
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/venvs/geoguessr/bin/activate
echo "node: $(hostname) | gpu: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"

# Resumable: runs already finished (metrics_val.json present) are skipped.
is_done() { compgen -G "outputs/runs/*_$1/metrics_val.json" > /dev/null || compgen -G "outputs/runs/*_$1_[0-9]*/metrics_val.json" > /dev/null; }

run() {  # run <name> <override>...
  local name=$1; shift
  if is_done "$name"; then echo "$name: already done, skipped"; return; fi
  local sets=()
  for s in "$@"; do sets+=(--set "$s"); done
  python scripts/train.py --train train_p1 --name "$name" --seed 42 --workers 6 "${sets[@]}" \
      || echo "FAILED: $name"
}

run cnn_combined_30ep  training.scheduler=one_cycle model.dropout=0.0
run cnn_combined_60ep  training.scheduler=one_cycle model.dropout=0.0 training.epochs=60

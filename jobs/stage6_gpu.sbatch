#!/bin/bash
# Stage 6, step 2 (GPU): StreetCLIP embeddings of the 6 training draws + validation, then the
# 6 CNN runs (configurations A and B x sampling seeds 42, 43, 44; each run uses its sampling
# seed as training seed). Needs stage6_download.sbatch to have finished.
# The linear probes, the prior correction and the learning curve run afterwards on the laptop,
# from the copied embeddings (outputs/embeddings/streetclip/*.npz).
# Submit from the repository root:  sbatch jobs/stage6_gpu.sbatch

#SBATCH --job-name=geo-s6-gpu
#SBATCH --partition=gpu_prod_long
#SBATCH --nodes=1
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/venvs/geoguessr/bin/activate
export HF_HUB_OFFLINE=1   # StreetCLIP weights are already in ~/.cache/huggingface

echo "node: $(hostname) | gpu: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
# Resumable: embeddings already on disk and runs already finished (metrics_val.json present)
# are skipped, so the job can simply be submitted again after an interruption.
is_done() { compgen -G "outputs/runs/*_$1/metrics_val.json" > /dev/null || compgen -G "outputs/runs/*_$1_[0-9]*/metrics_val.json" > /dev/null; }

missing=()
for m in train_a_s42 train_a_s43 train_a_s44 train_b_s42 train_b_s43 train_b_s44 val; do
  [ -f "outputs/embeddings/streetclip/$m.npz" ] || missing+=("$m")
done
if [ ${#missing[@]} -gt 0 ]; then
  python scripts/extract_embeddings.py --encoder streetclip --workers 6 --manifests "${missing[@]}"
else
  echo "embeddings: all present, skipped"
fi

# A failed run is reported and the next one still starts.
for seed in 42 43 44; do
  for config in b a; do
    name=cnn_${config}_s${seed}
    if is_done "$name"; then echo "$name: already done, skipped"; continue; fi
    python scripts/train.py --train train_${config}_s${seed} --name "$name" \
        --seed ${seed} --workers 6 --prior-correction || echo "FAILED: $name"
  done
done

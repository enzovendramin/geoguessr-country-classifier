#!/bin/bash
# Stage 6, learning curve extension (GPU): StreetCLIP embeddings of P2 (32,000 images, ~5 min on
# an RTX 3080). Needs stage6_p2_download.sbatch to have finished. The linear probe runs afterwards
# on the laptop, from the copied embeddings (outputs/embeddings/streetclip/train_p2.npz).
# Submit from the repository root:  sbatch --dependency=afterok:<download job id> jobs/stage6_p2_embeddings.sbatch

#SBATCH --job-name=geo-s6-p2-emb
#SBATCH --partition=gpu_prod_long,gpu_prod_night
#SBATCH --nodes=1
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/venvs/geoguessr/bin/activate
export HF_HUB_OFFLINE=1   # StreetCLIP weights are already in ~/.cache/huggingface

echo "node: $(hostname) | gpu: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
if [ -f outputs/embeddings/streetclip/train_p2.npz ]; then
  echo "train_p2 embeddings already present, skipped"
else
  python scripts/extract_embeddings.py --encoder streetclip --workers 6 --manifests train_p2
fi

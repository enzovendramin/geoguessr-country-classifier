#!/bin/bash
# Stage 9, second job (protocol in PROJECT.md section 6.3), after stage9_flip_segment.sbatch:
#   9.3  category occlusion of the validation photos, three models (scripts/occlusion_test.py):
#        8,000 photos x 19 versions (original + 9 groups hidden + 9 area-matched controls)
#   9.4  share of each model's Grad-CAM heatmap on each clue group (scripts/gradcam_groups.py)
# Needs the masks in outputs/segmentation/val/masks. Resumable: finished steps are skipped.
# Submit from the repository root:  sbatch jobs/stage9_occlusion_gradcam.sbatch

#SBATCH --job-name=geo-s9-occ-cam
#SBATCH --partition=gpu_prod_long,gpu_prod_night
#SBATCH --nodes=1
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/venvs/geoguessr/bin/activate
export HF_HUB_OFFLINE=1   # StreetCLIP and the segmentation model config are already in ~/.cache/huggingface

echo "node: $(hostname) | gpu: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"

if compgen -G "outputs/runs/*_occlusion_test/summary.csv" > /dev/null; then
  echo "occlusion: already done, skipped"
else
  python scripts/occlusion_test.py --workers 6 || echo "FAILED: occlusion"
fi

if compgen -G "outputs/runs/*_gradcam_groups/summary.csv" > /dev/null; then
  echo "Grad-CAM groups: already done, skipped"
else
  python scripts/gradcam_groups.py --workers 6 || echo "FAILED: Grad-CAM groups"
fi

#!/bin/bash
# Stage 9, first job (protocol in PROJECT.md section 6.3):
#   9.1  flip test of the three models on the validation photos (scripts/flip_test.py)
#   9.5  embeddings of the CNN and of the fine-tuned StreetCLIP on P2 and validation, for probing
#        (the frozen StreetCLIP embeddings already exist in outputs/embeddings/streetclip_dce/)
#   9.2  segmentation of the validation photos with Mask2Former trained on Mapillary Vistas
#        (scripts/segment_images.py; the model, 866 MB, is downloaded once into ~/.cache/huggingface)
# Needs outputs/runs/2026-11-21_ft_p2_b4_lr3e-5/best_trainable.pt (stage 8, on the cluster) and the
# P2 images (stage 6 P2 download). Resumable: finished steps are skipped.
# Submit from the repository root:  sbatch jobs/stage9_flip_segment.sbatch

#SBATCH --job-name=geo-s9-flip-seg
#SBATCH --partition=gpu_prod_long,gpu_prod_night
#SBATCH --nodes=1
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/venvs/geoguessr/bin/activate

echo "node: $(hostname) | gpu: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"

if compgen -G "outputs/runs/*_flip_test/summary.csv" > /dev/null; then
  echo "flip test: already done, skipped"
else
  HF_HUB_OFFLINE=1 python scripts/flip_test.py --workers 6 || echo "FAILED: flip test"
fi

for encoder in cnn streetclip_ft; do
  if [ -f "outputs/embeddings/$encoder/val.npz" ]; then
    echo "embeddings $encoder: already done, skipped"
  else
    HF_HUB_OFFLINE=1 python scripts/extract_embeddings.py --encoder "$encoder" --manifests train_p2 val --workers 6 \
        || echo "FAILED: embeddings $encoder"
  fi
done

if [ -f outputs/segmentation/val/groups.csv ]; then
  echo "segmentation: already done, skipped"
else
  # batch size 1: 3.9 GB of GPU memory at input height 1024 (laptop check); ~0.7 photos/s on the laptop GPU
  python scripts/segment_images.py --manifest val --workers 6 --batch-size 1 --examples 32 || echo "FAILED: segmentation"
fi

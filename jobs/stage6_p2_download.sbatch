#!/bin/bash
# Stage 6, learning curve extension (CPU only): download and verify the P2 images
# (train_p2: 2,000 per country, contains P1). Images already on disk (P1 and the stage 6 draws)
# are skipped: about 11,400 new images, ~0.5 GB.
# The md5 printed below (line endings ignored) must match the laptop: 021192404d36cf80aff2fa6b2b22eed8
# Submit from the repository root:  sbatch jobs/stage6_p2_download.sbatch

#SBATCH --job-name=geo-s6-p2-download
#SBATCH --partition=cpu_prod
#SBATCH --nodes=1
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/venvs/geoguessr/bin/activate

echo "$(tr -d '\r' < data/manifests/train_p2.csv | md5sum | cut -d' ' -f1)  data/manifests/train_p2.csv"
python scripts/download_images.py train_p2 --workers 16
python scripts/verify_images.py train_p2
du -sh data/images

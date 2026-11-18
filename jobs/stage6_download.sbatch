#!/bin/bash
# Stage 6, step 1 (CPU only): build the training draws and download their images.
# Builds train_a_s{42,43,44} and train_b_s{42,43,44} from train_master.csv (deterministic: the md5
# sums printed below must match the ones computed the same way on the laptop), downloads the images not yet on disk (about 36,000,
# ~1.6 GB; P1 is already there) and verifies every image.
# Submit from the repository root:  mkdir -p logs && sbatch jobs/stage6_download.sbatch

#SBATCH --job-name=geo-s6-download
#SBATCH --partition=cpu_prod
#SBATCH --nodes=1
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/venvs/geoguessr/bin/activate

DRAWS="train_a_s42 train_a_s43 train_a_s44 train_b_s42 train_b_s43 train_b_s44"
python scripts/build_sample_manifests.py --seeds 42 43 44
# md5 ignoring line endings (files written on Windows end lines with \r\n, on Linux with \n).
for f in data/manifests/train_[ab]_s*.csv; do echo "$(tr -d '\r' < "$f" | md5sum | cut -d' ' -f1)  $f"; done
python scripts/download_images.py $DRAWS --workers 16
python scripts/verify_images.py $DRAWS
du -sh data/images

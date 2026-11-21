#!/bin/bash
# Stage 8, short check run before any real fine-tuning (decided 2026-11-18): 30 training steps with
# the real batch size (32), last 4 blocks unfrozen, on P1. Reports peak GPU memory (must fit the
# 10 GB RTX 3080 nodes), speed, which parameters receive gradients, frozen vs trained weight
# changes and a checkpoint round trip (check_report.json in the run folder).
# The head starts from a linear probe trained here on the DCE embeddings of the seed-42 B draw
# (= P1, same images), so no file has to be copied to the cluster.
# Submit from the repository root:  sbatch jobs/stage8_check.sbatch

#SBATCH --job-name=geo-s8-check
#SBATCH --partition=gpu_prod_long,gpu_prod_night
#SBATCH --nodes=1
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/venvs/geoguessr/bin/activate
export HF_HUB_OFFLINE=1   # StreetCLIP weights are already in ~/.cache/huggingface

echo "node: $(hostname) | gpu: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
python scripts/train_linear_probe.py --encoder streetclip --train train_b_s42 --name probe_streetclip_b_s42_for_ft
probe=$(ls -d outputs/runs/*_probe_streetclip_b_s42_for_ft* | tail -1)/probe.joblib
python scripts/finetune_streetclip.py --train train_p1 --name ft_check --check-steps 30 --probe "$probe" --workers 6

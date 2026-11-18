#!/bin/bash
# Stage 7: CNN ablation study. One change at a time with respect to the baseline
# (configs/baseline_cnn.yaml), all on P1 with training seed 42, so each run differs from the
# stage 6 run cnn_b_s42 (same images, same seed) by exactly one option.
# Random variation reference: the 3 runs cnn_b_s{42,43,44} of stage 6.
# Submit from the repository root:  sbatch jobs/stage7_ablations.sbatch

#SBATCH --job-name=geo-s7-ablations
#SBATCH --partition=gpu_prod_night
#SBATCH --nodes=1
#SBATCH --time=11:00:00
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
  if is_done "abl_${name}"; then echo "abl_${name}: already done, skipped"; return; fi
  local sets=()
  for s in "$@"; do sets+=(--set "$s"); done
  python scripts/train.py --train train_p1 --name "abl_${name}" --seed 42 --workers 6 "${sets[@]}" \
      || echo "FAILED: abl_${name}"
}

run dropout_0          model.dropout=0.0
run dropout_0.5        model.dropout=0.5
run no_batchnorm       model.batchnorm=false
run no_color_jitter    augmentation.color_jitter=null
run hflip              augmentation.horizontal_flip=true
run lr_3e-4            training.learning_rate=0.0003
run lr_3e-3            training.learning_rate=0.003
run batch_32           training.batch_size=32
run batch_128          training.batch_size=128
run sched_constant     training.scheduler=constant
run sched_one_cycle    training.scheduler=one_cycle
run depth_3            "model.channels=[32,64,128]"
run depth_5            "model.channels=[32,64,128,256,512]"

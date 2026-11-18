#!/bin/bash
# End-to-end check on a GPU node: 2 epochs of the baseline CNN on P0.
# Submit from the repository root:  mkdir -p logs && sbatch jobs/smoke_test.sbatch

#SBATCH --job-name=geo-smoke
#SBATCH --partition=gpu_prod_long
#SBATCH --nodes=1
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/venvs/geoguessr/bin/activate

echo "node: $(hostname) | gpu: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
python -c "import torch; print('torch', torch.__version__, '| cuda available:', torch.cuda.is_available())"
python scripts/train.py --train train_p0 --name smoke_test_dce --epochs 2 --workers 6

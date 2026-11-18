#!/bin/bash
# Create the Python environment on the DCE cluster.
# Run from the repository root, inside an interactive CPU session (not on the gateway):
#   srun -p cpu_inter -t 01:00:00 bash jobs/setup_env.sh
set -euo pipefail

VENV=~/venvs/geoguessr
python3 -m venv "$VENV"
source "$VENV/bin/activate"

pip install --no-cache-dir --upgrade pip
# PyTorch built for CUDA 12.8: supports every DCE GPU (RTX 2080 Ti, RTX 3090, RTX 5080).
pip install --no-cache-dir torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install --no-cache-dir -r requirements.txt
pip install --no-cache-dir -e .

python -c "import torch, transformers; print('torch', torch.__version__, '| transformers', transformers.__version__)"
du -sh "$VENV"

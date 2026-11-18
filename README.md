# GeoGuessr Country Classifier

Country classification from street-level images (OSV-5M dataset) and a game to compare human and model guesses.

- Plans and decisions: [PROJECT.md](PROJECT.md)
- Results and comments: [RESULTS.md](RESULTS.md)

## Structure

```
configs/     fixed settings (data rules, country list)
data/        metadata, manifests, index and images (not in git)
scripts/     one script per pipeline step
src/         reusable code (geoguessr_classifier package)
notebooks/   explorations and plots
outputs/     results and trained models (not in git)
webapp/      web game (FastAPI + HTML/CSS/JavaScript), see webapp/README.md
jobs/        scripts for the DCE GPU cluster (Slurm), see jobs/README.md
```

## Setup

```bash
python -m venv .venv --system-site-packages
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
pip install -e .
python scripts/check_environment.py
```

The OSV-5M metadata files `train.csv` and `test.csv` ([Hugging Face](https://huggingface.co/datasets/osv5m/osv5m)) go in `data/raw/`.

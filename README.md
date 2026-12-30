# GeoGuessr Country Classifier

Recognising the country of a single street photo among 16 countries of
[OpenStreetView-5M](https://huggingface.co/datasets/osv5m/osv5m), and analysing which clues the models use.
Deep Learning course project, CentraleSupélec (Enzo Vendramin).

**Report:** [docs/report/Vendramin_GeoGuessr_Country_Classifier.pdf](docs/report/Vendramin_GeoGuessr_Country_Classifier.pdf)

## Results (test set, 8,000 photos, evaluated once)

| Model | Training photos | Test accuracy |
|---|---|---:|
| CNN from scratch, baseline | 1,000 per country | 45.9% |
| CNN from scratch, tuned (one-cycle, no dropout, 60 epochs) | 1,000 per country | 61.0% |
| Frozen EfficientNet-B0 + linear classifier | 1,000 per country | 42.5% |
| Zero-shot StreetCLIP | none | 83.1% |
| Frozen StreetCLIP + linear classifier | 2,000 per country | 87.7% |
| **Fine-tuned StreetCLIP (last 4 blocks)** | 2,000 per country | **90.3%** |

Lab notebook with every dated measurement and comment, stage by stage: [RESULTS.md](RESULTS.md).

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate                      # Windows (Linux: source .venv/bin/activate)
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install -e .
python scripts/check_environment.py
```

## Data

Images and generated files are not in git. Put the OSV-5M metadata (`train.csv`, `test.csv`) in `data/raw/`, then:

```bash
python scripts/count_eligible_countries.py      # countries with >= 10,000 train and >= 500 test photos
python scripts/build_manifests.py               # validation/test/training sets (1 km + sequence separation, fixed seed)
python scripts/build_shard_index.py             # where each photo is in the OSV-5M zip files
python scripts/download_images.py train_p1 train_p2 val test
python scripts/verify_images.py train_p1 train_p2 val test
```

The 16 countries are listed in `configs/countries.yaml`.

## Main experiments

```bash
# CNN from scratch: baseline and tuned
python scripts/train.py --train train_p1 --name baseline_cnn_p1
python scripts/train.py --train train_p1 --name cnn_tuned --set training.scheduler=one_cycle --set model.dropout=0.0 --set training.epochs=60

# Frozen encoders + linear classifier, and zero-shot StreetCLIP
python scripts/extract_embeddings.py --encoder streetclip --manifests train_p2 val
python scripts/train_linear_probe.py --encoder streetclip --train train_p2
python scripts/zero_shot_streetclip.py

# Partial fine-tuning of StreetCLIP, started from the linear classifier
python scripts/finetune_streetclip.py --train train_p2 --name ft_p2_b4_lr3e-5 --probe outputs/runs/<probe run>/probe.joblib \
    --set model.unfreeze_blocks=4 --set training.lr_backbone=3.0e-5

# Final evaluation of the six models (the script refuses a second run on test)
python scripts/evaluate_test.py --manifest val
python scripts/evaluate_test.py --manifest test
```

The clue analysis (`flip_test.py`, `segment_images.py`, `occlusion_test.py`, `gradcam_groups.py`, `probe_embeddings.py`),
the clue injection (`oracle_clues.py`, `train.py` / `finetune_streetclip.py` with auxiliary targets, `ocr_coverage.py`)
and the report figures (`report_figures.py`, `qualitative_examples.py`) have their usage at the top of each script.
The heavy runs were done on a Slurm GPU cluster: see [jobs/README.md](jobs/README.md).

## Web game

Play against the models on the test photos and see where they looked: see [webapp/README.md](webapp/README.md).

## Structure

```
configs/   settings (countries, data rules, CNN, fine-tuning, clue study)
scripts/   one script per step
src/       reusable code (package geoguessr_classifier)
jobs/      Slurm jobs for the GPU cluster
webapp/    web game (FastAPI + HTML/CSS/JavaScript)
docs/      report (LaTeX source and PDF)
```

## Licences

OSV-5M images: CC BY-SA 4.0 (Mapillary contributors). StreetCLIP weights: CC BY-NC 4.0.

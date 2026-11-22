# Running on the DCE cluster

Scripts to run the project on the CentraleSupélec DCE (Slurm cluster). Everything is run from the repository root on the cluster.

## One-time setup

```bash
git clone git@github.com:<owner>/geoguessr-country-classifier.git
cd geoguessr-country-classifier
srun -p cpu_inter -t 01:00:00 bash jobs/setup_env.sh      # Python environment in ~/venvs/geoguessr
```

Data: copy `data/manifests/` and `data/index/` from a machine where they were built (or rebuild them with `scripts/build_manifests.py` and `scripts/build_shard_index.py`), then download the images inside a CPU session:

```bash
source ~/venvs/geoguessr/bin/activate
srun -p cpu_inter -t 01:00:00 python scripts/download_images.py train_p1 val test --workers 16
```

## Jobs

| Script | Purpose | Partition | Time limit |
|---|---|---|---|
| `smoke_test.sbatch` | End-to-end check: 2 epochs of the baseline CNN on P0 | `gpu_prod_long` | 15 min |
| `stage6_download.sbatch` | Stage 6: build the training draws (A and B × seeds 42, 43, 44), download and verify their images | `cpu_prod` | 1 h 30 |
| `stage6_gpu.sbatch` | Stage 6: StreetCLIP embeddings of the draws + validation, then 6 CNN runs (A and B × 3 seeds). After the download job | `gpu_prod_long` | 4 h |
| `stage7_ablations.sbatch` | Stage 7: 13 CNN ablation runs on P1, one change at a time | `gpu_prod_night` | 11 h |
| `stage7_combined.sbatch` | Stage 7: closing CNN runs, one-cycle + no dropout, 30 and 60 epochs | `gpu_prod_long` or `gpu_prod_night` | 2 h |
| `stage6_p2_download.sbatch` | Learning curve extension: download and verify the P2 images (2,000 per country) | `cpu_prod` | 1 h |
| `stage6_p2_embeddings.sbatch` | Learning curve extension: StreetCLIP embeddings of P2. After the P2 download job | `gpu_prod_long` or `gpu_prod_night` | 1 h |
| `stage8_check.sbatch` | Stage 8: short fine-tuning check (30 steps, batch 32, last 4 blocks): memory, speed, gradients, checkpoint | `gpu_prod_long` or `gpu_prod_night` | 45 min |
| `stage8_finetune.sbatch` | Stage 8: StreetCLIP fine-tuning on P2, configurations A (4 blocks, 1e-5), B (6 blocks, 1e-5), C (4 blocks, 3e-5) | `gpu_prod_long` or `gpu_prod_night` | 4 h |
| `stage9_flip_segment.sbatch` | Stage 9: flip test of the three models, CNN and fine-tuned StreetCLIP embeddings (P2 + validation), segmentation of the validation photos (Mask2Former, Mapillary Vistas) | `gpu_prod_long` or `gpu_prod_night` | 3 h |
| `stage9_occlusion_gradcam.sbatch` | Stage 9: category occlusion (9 groups + area-matched controls) and Grad-CAM share per group, three models. After the segmentation | `gpu_prod_long` or `gpu_prod_night` | 3 h |
| `stage10_multitask.sbatch` | Stage 10b: multi-task training with climate and land cover as auxiliary targets — CNN (3 runs with, 2 new runs without) and fine-tuned StreetCLIP (configuration C + auxiliary heads). Needs `data/manifests/location_attributes.csv` (written by `scripts/export_location_attributes.py`, copied to the cluster) or `data/raw/train.csv`. Ran in 3 h 06 min on an RTX 3090 | `gpu_prod_long` or `gpu_prod_night` | 5 h |

A job can wait for another one: `sbatch --dependency=afterok:<jobid> jobs/stage6_gpu.sbatch` starts only if the download job ended without error.

A job can list several partitions (`#SBATCH --partition=gpu_prod_long,gpu_prod_night`): it starts on the first one with a free node. Used since the night partition stayed closed from 18 to 21/11/2026.

Results stay in `outputs/` on the cluster; copy back what the laptop needs, e.g. `scp -r dce:geoguessr-country-classifier/outputs/embeddings/streetclip outputs/embeddings/`.

```bash
mkdir -p logs
sbatch jobs/smoke_test.sbatch
squeue -u $USER                  # job status
cat logs/geo-smoke-<jobid>.out   # output
```

## Cluster notes

- Jobs submitted with `sbatch` keep running when the SSH connection closes or the laptop is off; an interactive `srun` stops with the connection.
- Each job gets a whole node (8 CPUs on the `sh` nodes), hence `--workers 6` for data loading. `gpu_prod_night` only runs jobs in the evening and at weekends (during the day it is `down`: jobs can be submitted and wait in the queue).
- GPU nodes: `sh` RTX 3080 10 GB or RTX 3090 24 GB depending on the node, not selectable by type (`gpu_prod_long`, up to 48 h), `dani` RTX 5080 16 GB and `tx` RTX 2080 Ti 11 GB (`gpu_prod_night`, evenings and weekends, up to 12 h). Interactive tests: `gpu_inter` (2 h).
- Do not run computations on the gateway; use `srun` or `sbatch`.
- Keep the home directory well below 100 GB; the Hugging Face cache (`~/.cache/huggingface`) can be deleted and downloaded again.

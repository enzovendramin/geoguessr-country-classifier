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

```bash
mkdir -p logs
sbatch jobs/smoke_test.sbatch
squeue -u $USER                  # job status
cat logs/geo-smoke-<jobid>.out   # output
```

## Cluster notes

- GPU nodes: `sh` RTX 3090 24 GB (`gpu_prod_long`, up to 48 h), `dani` RTX 5080 16 GB and `tx` RTX 2080 Ti 11 GB (`gpu_prod_night`, evenings and weekends, up to 12 h). Interactive tests: `gpu_inter` (2 h).
- Do not run computations on the gateway; use `srun` or `sbatch`.
- Keep the home directory well below 100 GB; the Hugging Face cache (`~/.cache/huggingface`) can be deleted and downloaded again.

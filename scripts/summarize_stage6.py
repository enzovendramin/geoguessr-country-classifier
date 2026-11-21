"""Stage 6 summary: balancing experiment (A, A + prior correction, B) and learning curve.

Reads the run folders in outputs/runs/ whose training manifest is a draw train_a_s<seed> or
train_b_s<seed> (written by train.py and train_linear_probe.py), and reports, for every model and
configuration, the mean and the standard deviation over the sampling seeds. If the same run was
repeated, the most recent folder is used (and printed).

Outputs in outputs/stage6/:
  balancing.csv            model x configuration: mean and std of accuracy, top-3, macro-F1
  balancing_per_country.csv  per-country validation accuracy, mean over seeds
  learning_curve.csv       StreetCLIP + linear probe: images per country -> mean and std accuracy
  learning_curve.png       the same as a chart, with the zero-shot accuracy as the 0-image reference

The larger nested phases (P2 = train_p2, 2,000 images per country, ...) extend the learning curve as
a single draw: they are built from the seed-42 queue, so they contain the seed-42 B draw (= P1).

Usage:  python scripts/summarize_stage6.py
"""

import json
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

from geoguessr_classifier.config import project_path

DRAW = re.compile(r"^train_(?P<config>[ab])_s(?P<seed>\d+)$")
PHASES = {"train_p2": 2000, "train_p3": 5000, "train_p4": 10000}  # balanced, split seed 42
METRICS = ["accuracy", "top3_accuracy", "macro_f1"]


def collect_runs() -> pd.DataFrame:
    rows = []
    for run_dir in sorted(project_path("outputs/runs").iterdir()):
        cfg_path, metrics_path = run_dir / "config.yaml", run_dir / "metrics_val.json"
        if not (cfg_path.exists() and metrics_path.exists()):
            continue
        cfg = yaml.safe_load(open(cfg_path, encoding="utf-8"))
        manifest = str(cfg.get("train_manifest", ""))
        is_cnn = isinstance(cfg["model"], dict)
        if manifest in PHASES and not is_cnn:
            metrics = json.load(open(metrics_path))
            rows.append({"run": run_dir.name, "model": cfg["model"], "seed": 42, "config": "B",
                         "per_country": PHASES[manifest], **{m: metrics[m] for m in METRICS}})
            continue
        match = DRAW.match(manifest)
        if not match:
            continue
        if is_cnn and cfg.get("overrides"):
            continue  # stage 7 ablations are not part of stage 6
        metrics = json.load(open(metrics_path))
        base = {"run": run_dir.name, "model": "cnn" if is_cnn else cfg["model"],
                "seed": int(match["seed"]), "per_country": cfg.get("per_country") or 1000}
        config = match["config"].upper()
        rows.append({**base, "config": config, **{m: metrics[m] for m in METRICS}})
        if "prior_corrected" in metrics and config == "A":
            rows.append({**base, "config": "A + prior correction",
                         **{m: metrics["prior_corrected"][m] for m in METRICS}})
    runs = pd.DataFrame(rows)
    if runs.empty:
        raise SystemExit("no stage 6 runs found in outputs/runs/")
    # Most recent run for each (model, configuration, seed, size): folder names start with the date.
    runs = runs.sort_values("run").groupby(["model", "config", "seed", "per_country"], as_index=False).last()
    return runs


def mean_std(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    out = df.groupby(keys)[METRICS].agg(["mean", "std", "count"])
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    return out.reset_index()


def main() -> None:
    out_dir = project_path("outputs/stage6")
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = collect_runs()
    print("Runs used:")
    print(runs[["model", "config", "seed", "per_country", "run"]].to_string(index=False))

    full = runs[runs["per_country"] == 1000]
    balancing = mean_std(full, ["model", "config"])
    balancing.to_csv(out_dir / "balancing.csv", index=False)
    print("\nBalancing (validation, mean +/- std over seeds):")
    for _, r in balancing.iterrows():
        print(f"  {r['model']:<26} {r['config']:<22} acc {r['accuracy_mean']:.3f} +/- {r['accuracy_std']:.3f} | "
              f"top-3 {r['top3_accuracy_mean']:.3f} | macro-F1 {r['macro_f1_mean']:.3f} +/- {r['macro_f1_std']:.3f} "
              f"(n = {int(r['accuracy_count'])})")

    per_country = []
    for _, r in full.iterrows():
        name = "per_country_val_prior_corrected.csv" if r["config"] == "A + prior correction" else "per_country_val.csv"
        pc = pd.read_csv(project_path("outputs/runs") / r["run"] / name)
        per_country.append(pc.assign(model=r["model"], config=r["config"], seed=r["seed"]))
    per_country = (pd.concat(per_country).groupby(["model", "config", "country"])["accuracy"].mean()
                   .unstack("country").reset_index())
    per_country.to_csv(out_dir / "balancing_per_country.csv", index=False)

    curve_runs = runs[(runs["config"] == "B") & (runs["model"] != "cnn")]
    if curve_runs.empty:
        return
    curve = mean_std(curve_runs, ["model", "per_country"])
    curve.to_csv(out_dir / "learning_curve.csv", index=False)
    print("\nLearning curve (validation accuracy, mean +/- std over seeds):")
    for _, r in curve.iterrows():
        print(f"  {r['model']:<26} {int(r['per_country']):>5} per country: {r['accuracy_mean']:.3f} +/- "
              f"{r['accuracy_std']:.3f} (n = {int(r['accuracy_count'])})")

    fig, ax = plt.subplots(figsize=(6, 4))
    for model, g in curve.groupby("model"):
        # A size with a single draw has no standard deviation: drawn without an error bar.
        ax.errorbar(g["per_country"], g["accuracy_mean"], yerr=g["accuracy_std"].fillna(0), marker="o",
                    capsize=3, label=model)
    zero_shot = sorted(project_path("outputs/runs").glob("*zero_shot_streetclip*/metrics_val.json"))
    if zero_shot:
        acc = json.load(open(zero_shot[-1]))["accuracy"]
        ax.axhline(acc, color="grey", linestyle="--", label=f"StreetCLIP zero-shot ({acc:.1%})")
    ax.set_xscale("log")
    ax.set_xlabel("training images per country (log scale)")
    ax.set_ylabel("validation accuracy")
    ax.set_title("Learning curve (mean +/- std over the draws)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "learning_curve.png", dpi=120)
    plt.close(fig)
    print(f"\nResults in {out_dir}")


if __name__ == "__main__":
    main()

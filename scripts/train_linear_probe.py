"""Linear probe: a linear classifier (logistic regression) trained on frozen embeddings (stages 5 and 6).

The embeddings are standardised (mean 0, std 1 per number, statistics from the training
embeddings of this run only), then a multinomial logistic regression is fitted for every
regularisation strength C of a fixed grid (small C = simpler model). The C with the best
validation accuracy is kept (selection on validation, never on test).

Safety check: the image ids stored with the embeddings must be exactly the ids of the manifests
(same images, same order), so a cache extracted from another selection is never reused silently.

Options:
  --per-country N    train only on the images with rank < N in the manifest (nested subsets of
                     a draw, for the learning curve: 10, 50, 200, 1000).
  --prior-correction also report the validation metrics with the training prior removed (used
                     for configuration A; the chosen C is the same, it is the same model).

Outputs in outputs/runs/<date>_<name>/ (a new folder for every run, never overwritten):
  config.yaml, c_search.csv, metrics_val.json, per_country_val.csv, confusion_matrix_val.png,
  val_scores.npz (validation scores of the chosen C), probe.joblib (scaler + classifier)

Usage:  python scripts/train_linear_probe.py --encoder streetclip --train train_p1
        python scripts/train_linear_probe.py --encoder streetclip --train train_a_s43 --prior-correction
        python scripts/train_linear_probe.py --encoder streetclip --train train_b_s43 --per-country 50
"""

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from geoguessr_classifier.config import load_config, load_country_codes, new_run_dir, project_path
from geoguessr_classifier.metrics import (compute_metrics, per_country_accuracy, plot_confusion_matrix,
                                          prior_correct, train_prior)

C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]


def load_checked(encoder: str, manifest: str):
    """Embeddings of a manifest, after checking that they belong to exactly its images."""
    mdir = project_path(load_config("data")["paths"]["manifests_dir"])
    rows = pd.read_csv(mdir / f"{manifest}.csv", dtype=str, keep_default_na=False)
    data = np.load(project_path("outputs/embeddings") / encoder / f"{manifest}.npz")
    if not np.array_equal(data["ids"].astype(str), rows["id"].to_numpy()):
        raise ValueError(f"embeddings of {manifest} do not match the manifest ids: "
                         f"re-run extract_embeddings.py --encoder {encoder} --manifests {manifest}")
    return data["features"].astype(np.float32), data["labels"], rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", required=True)
    parser.add_argument("--train", default="train_p1")
    parser.add_argument("--per-country", type=int, help="use only images with rank < N (learning curve)")
    parser.add_argument("--prior-correction", action="store_true")
    parser.add_argument("--name", help="run name (default: probe_<encoder>_<train>[_n<N>])")
    args = parser.parse_args()

    countries = load_country_codes()
    x_train, y_train, train_rows = load_checked(args.encoder, args.train)
    if args.per_country:
        keep = train_rows["rank"].astype(int).to_numpy() < args.per_country
        x_train, y_train = x_train[keep], y_train[keep]
        counts = np.bincount(y_train, minlength=len(countries))
        if not (counts == args.per_country).all():
            raise ValueError(f"--per-country {args.per_country}: per-country counts {counts.tolist()}")
    x_val, y_val, val_rows = load_checked(args.encoder, "val")
    print(f"{args.encoder} | train {args.train}{f' (rank < {args.per_country})' if args.per_country else ''}: "
          f"{x_train.shape} | val {x_val.shape}")

    search, best = [], None
    for c in C_GRID:
        start = time.time()
        probe = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000))
        probe.fit(x_train, y_train)
        train_acc = probe.score(x_train, y_train)
        val_acc = probe.score(x_val, y_val)
        search.append({"C": c, "train_accuracy": train_acc, "val_accuracy": val_acc, "seconds": time.time() - start})
        print(f"  C={c:<6} train acc {train_acc:.3f} | val acc {val_acc:.3f} | {time.time() - start:.0f}s", flush=True)
        if best is None or val_acc > best[1]:
            best = (probe, val_acc, c)
    probe, _, best_c = best
    if best_c in (C_GRID[0], C_GRID[-1]):
        print(f"  note: the best C ({best_c}) is at the edge of the grid")

    default_name = f"probe_{args.encoder}_{args.train.removeprefix('train_')}"
    if args.per_country:
        default_name += f"_n{args.per_country}"
    run_dir = new_run_dir(args.name or default_name)
    yaml.safe_dump({"model": f"linear_probe_{args.encoder}", "encoder": args.encoder, "train_manifest": args.train,
                    "per_country": args.per_country, "train_images": int(len(y_train)), "val_images": int(len(y_val)),
                    "embedding_dim": int(x_train.shape[1]),
                    "classifier": "StandardScaler + multinomial LogisticRegression (lbfgs)",
                    "c_grid": C_GRID, "best_c": best_c, "select_best_by": "val_accuracy",
                    "prior_correction": args.prior_correction},
                   open(run_dir / "config.yaml", "w", encoding="utf-8"), sort_keys=False)
    pd.DataFrame(search).to_csv(run_dir / "c_search.csv", index=False)
    joblib.dump(probe, run_dir / "probe.joblib")

    scores = probe.decision_function(x_val)
    np.savez(run_dir / "val_scores.npz", ids=val_rows["id"].to_numpy(), labels=y_val, scores=scores)
    metrics = {**compute_metrics(scores, y_val), "best_c": best_c, "chance_accuracy": 1 / len(countries)}
    per_country = per_country_accuracy(scores, y_val, countries)
    per_country.to_csv(run_dir / "per_country_val.csv", index=False)
    plot_confusion_matrix(scores, y_val, countries, run_dir / "confusion_matrix_val.png",
                          f"Linear probe on {args.encoder}, {run_dir.name} — validation (C={best_c})")
    if args.prior_correction:
        prior = train_prior(y_train, len(countries))
        corrected = prior_correct(scores, prior)
        metrics["train_prior"] = dict(zip(countries, prior.round(5).tolist()))
        metrics["prior_corrected"] = compute_metrics(corrected, y_val)
        per_country_accuracy(corrected, y_val, countries).to_csv(
            run_dir / "per_country_val_prior_corrected.csv", index=False)
    json.dump(metrics, open(run_dir / "metrics_val.json", "w"), indent=2)

    print(f"\nBest C={best_c}: val accuracy {metrics['accuracy']:.3f} | top-3 {metrics['top3_accuracy']:.3f} "
          f"| macro-F1 {metrics['macro_f1']:.3f}")
    if args.prior_correction:
        pc = metrics["prior_corrected"]
        print(f"Prior-corrected: val accuracy {pc['accuracy']:.3f} | top-3 {pc['top3_accuracy']:.3f} "
              f"| macro-F1 {pc['macro_f1']:.3f}")
    print(per_country.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"Results in {run_dir}")


if __name__ == "__main__":
    main()

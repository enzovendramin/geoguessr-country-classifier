"""Stage 5b: "linear probe" = a linear classifier (logistic regression) trained on frozen embeddings.

The embeddings are standardised (mean 0, std 1 per number, statistics from the training set),
then a multinomial logistic regression is fitted for several regularisation strengths C
(small C = simpler model). The C with the best validation accuracy is kept, as decided in the
project (selection on validation, never on test).

Outputs in outputs/runs/<date>_probe_<encoder>_<train>/:
  config.yaml, c_search.csv, metrics_val.json, per_country_val.csv, confusion_matrix_val.png,
  probe.joblib (the fitted scaler + classifier)

Usage:  python scripts/train_linear_probe.py --encoder efficientnet_b0 --train train_p1
"""

import argparse
import json
import time
from datetime import date

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from geoguessr_classifier.config import load_country_codes, project_path
from geoguessr_classifier.metrics import compute_metrics, per_country_accuracy, plot_confusion_matrix

C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]


def load(encoder: str, manifest: str):
    data = np.load(project_path("outputs/embeddings") / encoder / f"{manifest}.npz")
    return data["features"].astype(np.float32), data["labels"], data["ids"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", required=True)
    parser.add_argument("--train", default="train_p1")
    args = parser.parse_args()

    countries = load_country_codes()
    x_train, y_train, _ = load(args.encoder, args.train)
    x_val, y_val, _ = load(args.encoder, "val")
    print(f"{args.encoder}: train {x_train.shape}, val {x_val.shape}")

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

    run_dir = project_path("outputs/runs") / f"{date.today().isoformat()}_probe_{args.encoder}_{args.train.removeprefix('train_')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump({"model": f"linear_probe_{args.encoder}", "encoder": args.encoder, "train_manifest": args.train,
                    "train_images": int(len(y_train)), "val_images": int(len(y_val)), "embedding_dim": int(x_train.shape[1]),
                    "classifier": "StandardScaler + multinomial LogisticRegression (lbfgs)",
                    "c_grid": C_GRID, "best_c": best_c, "select_best_by": "val_accuracy"},
                   open(run_dir / "config.yaml", "w", encoding="utf-8"), sort_keys=False)
    pd.DataFrame(search).to_csv(run_dir / "c_search.csv", index=False)
    joblib.dump(probe, run_dir / "probe.joblib")

    scores = probe.decision_function(x_val)
    metrics = {**compute_metrics(scores, y_val), "best_c": best_c, "chance_accuracy": 1 / len(countries)}
    json.dump(metrics, open(run_dir / "metrics_val.json", "w"), indent=2)
    per_country = per_country_accuracy(scores, y_val, countries)
    per_country.to_csv(run_dir / "per_country_val.csv", index=False)
    plot_confusion_matrix(scores, y_val, countries, run_dir / "confusion_matrix_val.png",
                          f"Linear probe on {args.encoder} — validation (C={best_c})")

    print(f"\nBest C={best_c}: val accuracy {metrics['accuracy']:.3f} | top-3 {metrics['top3_accuracy']:.3f} "
          f"| macro-F1 {metrics['macro_f1']:.3f}")
    print(per_country.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"Results in {run_dir}")


if __name__ == "__main__":
    main()

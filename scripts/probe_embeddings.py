"""Stage 9.5: probing. Is climate or land cover written in each model's embedding, beyond the country?

A linear classifier (standardisation + logistic regression) is trained on the P2 embeddings of a model
to predict an OSV-5M location attribute (climate zone, land cover class) and evaluated on validation.
Baselines that only know the country:
  majority         the most frequent value overall;
  country (true)   the most frequent value of the photo's true country (counted on P2): what perfect
                   country recognition alone gives. A probe above it reads information *within*
                   countries, i.e. the embedding describes the place, not only the country;
  country (model)  the same with the model's own predicted country.
The attributes are never model inputs, only probing targets (PROJECT.md section 6.3).

Values with fewer than --min-count photos in P2 are merged into one "rare" class. C is chosen on a
stratified 20% of P2 held out from the probe's training; the probe is then refitted on all of P2.

Inputs: outputs/embeddings/<folder>/{train,val}.npz, data/raw/train.csv (attributes), and the
validation logits of the flip test run (the models' predicted countries).
Outputs in outputs/runs/<date>_<name>/: summary.csv, config.yaml.

Usage:  python scripts/probe_embeddings.py
"""

import argparse
import time

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from geoguessr_classifier.clue_models import MODEL_NAMES
from geoguessr_classifier.config import load_config, load_country_codes, new_run_dir, project_path

EMBEDDINGS = {"cnn": "cnn", "streetclip_frozen": "streetclip_dce", "streetclip_ft": "streetclip_ft"}
C_GRID = [0.001, 0.01, 0.1, 1.0]
RARE = -1


def read_attributes(ids: set, columns: list[str]) -> pd.DataFrame:
    """OSV-5M attributes of the given photos, read from the raw train CSV (about 10 s)."""
    raw = project_path(load_config("data")["paths"]["raw_dir"]) / "train.csv"
    parts = [chunk[chunk["id"].isin(ids)] for chunk in
             pd.read_csv(raw, usecols=["id", *columns], dtype={"id": str}, chunksize=500_000)]
    return pd.concat(parts).set_index("id")


def load_embeddings(folder: str, split: str):
    d = np.load(project_path("outputs/embeddings") / folder / f"{split}.npz")
    return d["ids"].astype(str), d["labels"], d["features"].astype(np.float32)


def country_majority(countries_train, values_train, countries_eval) -> np.ndarray:
    """Most frequent attribute value of each country (in training), applied to the given countries."""
    majority = pd.Series(values_train).groupby(countries_train).agg(lambda s: s.value_counts().index[0])
    return majority.reindex(countries_eval).to_numpy()


def score(y_true, y_pred) -> tuple[float, float]:
    return float((y_true == y_pred).mean()), float(f1_score(y_true, y_pred, average="macro"))


def fit_probe(x, y, seed: int):
    """C chosen on a held-out 20% of the training photos, then refitted on all of them."""
    stratify = y if pd.Series(y).value_counts().min() >= 2 else None
    x_fit, x_hold, y_fit, y_hold = train_test_split(x, y, test_size=0.2, stratify=stratify, random_state=seed)
    held_out = {}
    for c in C_GRID:
        probe = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000))
        held_out[c] = float((probe.fit(x_fit, y_fit).predict(x_hold) == y_hold).mean())
    best = max(held_out, key=held_out.get)
    return make_pipeline(StandardScaler(), LogisticRegression(C=best, max_iter=2000)).fit(x, y), best, held_out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=MODEL_NAMES)
    parser.add_argument("--attributes", nargs="+", default=["climate", "land_cover"])
    parser.add_argument("--train", default="train_p2")
    parser.add_argument("--eval", default="val")
    parser.add_argument("--min-count", type=int, default=30)
    parser.add_argument("--flip-run", default="outputs/runs/2026-11-21_flip_test",
                        help="run folder with logits_<model>.npz (predicted countries on validation)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--name", default="probing")
    args = parser.parse_args()

    countries = np.array(load_country_codes())
    ids_train, labels_train, _ = load_embeddings(EMBEDDINGS[args.models[0]], args.train)
    ids_eval, labels_eval, _ = load_embeddings(EMBEDDINGS[args.models[0]], args.eval)
    attributes = read_attributes(set(ids_train) | set(ids_eval), args.attributes)
    run_dir = new_run_dir(args.name)
    (run_dir / "config.yaml").write_text(yaml.safe_dump({**vars(args), "c_grid": C_GRID,
                                                         "embeddings": {m: EMBEDDINGS[m] for m in args.models}}))
    print(f"Run: {run_dir.name} | probes trained on {args.train} ({len(ids_train):,}), evaluated on "
          f"{args.eval} ({len(ids_eval):,})", flush=True)

    rows = []
    for attribute in args.attributes:
        y_train = attributes.loc[ids_train, attribute].to_numpy()
        y_eval = attributes.loc[ids_eval, attribute].to_numpy()
        counts = pd.Series(y_train).value_counts()
        rare = set(counts[counts < args.min_count].index)
        y_train = np.where(np.isin(y_train, list(rare)), RARE, y_train)
        y_eval = np.where(np.isin(y_eval, list(rare)) | ~np.isin(y_eval, counts.index), RARE, y_eval)
        n_classes = len(set(y_train))
        majority = pd.Series(y_train).value_counts().index[0]
        base_majority = score(y_eval, np.full_like(y_eval, majority))
        base_country = score(y_eval, country_majority(countries[labels_train], y_train, countries[labels_eval]))
        print(f"{attribute}: {n_classes} classes ({len(rare)} rare values merged) | baselines: majority "
              f"{base_majority[0]:.3f}, true country {base_country[0]:.3f}", flush=True)

        for model in args.models:
            start = time.time()
            ids_m, _, x_train = load_embeddings(EMBEDDINGS[model], args.train)
            ids_e, _, x_eval = load_embeddings(EMBEDDINGS[model], args.eval)
            if not ((ids_m == ids_train).all() and (ids_e == ids_eval).all()):
                raise ValueError(f"{model}: embedding ids differ from the first model's")
            probe, best_c, held_out = fit_probe(x_train, y_train, args.seed)
            accuracy, macro_f1 = score(y_eval, probe.predict(x_eval))
            flip = np.load(project_path(args.flip_run) / f"logits_{model}.npz")
            if not (flip["ids"].astype(str) == ids_eval).all():
                raise ValueError(f"{model}: flip-test ids differ from the embedding ids")
            predicted = countries[flip["original"].argmax(1)]
            base_model = score(y_eval, country_majority(countries[labels_train], y_train, predicted))
            rows.append({"attribute": attribute, "model": model, "classes": n_classes, "c": best_c,
                         "probe_accuracy": accuracy, "probe_macro_f1": macro_f1,
                         "majority_accuracy": base_majority[0], "country_true_accuracy": base_country[0],
                         "country_true_macro_f1": base_country[1], "country_model_accuracy": base_model[0],
                         "gain_over_country_true": accuracy - base_country[0]})
            print(f"  {model:<18} probe {accuracy:.3f} (macro-F1 {macro_f1:.3f}, C={best_c}) | its predicted "
                  f"country alone {base_model[0]:.3f} | gain over the true country {accuracy - base_country[0]:+.3f}"
                  f" | {(time.time() - start) / 60:.1f} min", flush=True)

    pd.DataFrame(rows).to_csv(run_dir / "summary.csv", index=False)
    print(f"Results in {run_dir}", flush=True)


if __name__ == "__main__":
    main()

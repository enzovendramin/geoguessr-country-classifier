"""Stage 10a: oracle clues. How much would the true value of a location attribute add to a model?

The true driving side, climate zone or land cover class of the photo's location is appended (one-hot) to
the model's embedding, and the same linear classifier as in the probing (standardisation + logistic
regression, C chosen on a held-out 20%) is trained with and without it. Both are evaluated on the same
validation photos, so the difference is the most that a perfect detector of that clue could add: an upper
bound, never a deployable model (the attributes describe the location, PROJECT.md section 2).
Reference: the attribute alone, without the photo, which shows how much of the country it gives away.

The classifier is trained only on photos the model never saw: on its own training photos a model is
nearly always right, and the classifier would learn to ignore the clue. The CNN was trained on P1, so its
classifier uses the 16,000 P2 photos outside P1; frozen StreetCLIP never saw OSV-5M, so it uses all of P2.

Inputs: outputs/embeddings/<folder>/{train,val}.npz, climate and land cover from
data/manifests/location_attributes.csv (or data/raw/train.csv), our driving-side table (configs/countries.yaml).
Outputs in outputs/runs/<date>_<name>/: summary.csv, per_country.csv, config.yaml.

Usage:  python scripts/oracle_clues.py
"""

import argparse
import time

import numpy as np
import pandas as pd
import yaml

from geoguessr_classifier.auxiliary import read_attributes
from geoguessr_classifier.clue_models import driving_sides
from geoguessr_classifier.config import load_country_codes, new_run_dir, project_path
from probe_embeddings import EMBEDDINGS, fit_probe, load_embeddings, score

MODELS = ("cnn", "streetclip_frozen")
EXCLUDE = {"cnn": "train_p1"}  # training photos of the model, left out of its classifier's training set
ATTRIBUTES = ("drive_side", "climate", "land_cover")
NAMES = {"drive_side": "driving side", "climate": "climate", "land_cover": "land cover"}


def encode(train_values, eval_values, min_count: int):
    """One-hot columns for an attribute; values with fewer than min_count training photos, and values
    never seen in training, share one "rare" column."""
    counts = pd.Series(train_values).value_counts()
    column = {v: k for k, v in enumerate(sorted(v for v in counts.index if counts[v] >= min_count))}
    n = len(column) + 1  # the last column holds the rare and unseen values

    def one_hot(values):
        return np.eye(n, dtype=np.float32)[[column.get(v, n - 1) for v in values]]
    return one_hot(train_values), one_hot(eval_values), n


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    parser.add_argument("--train", default="train_p2")
    parser.add_argument("--eval", default="val")
    parser.add_argument("--min-count", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--name", default="oracle_clues")
    args = parser.parse_args()

    countries = np.array(load_country_codes())
    side_of_class = np.array(driving_sides())
    run_dir = new_run_dir(args.name)
    (run_dir / "config.yaml").write_text(yaml.safe_dump({
        **vars(args), "attributes": list(ATTRIBUTES), "exclude": {m: EXCLUDE.get(m) for m in args.models},
        "embeddings": {m: EMBEDDINGS[m] for m in args.models}}))

    ids_all, _, _ = load_embeddings(EMBEDDINGS[args.models[0]], args.train)
    ids_eval, labels_eval, _ = load_embeddings(EMBEDDINGS[args.models[0]], args.eval)
    raw = read_attributes(set(ids_all) | set(ids_eval), ["climate", "land_cover"])
    print(f"Run: {run_dir.name} | evaluated on {args.eval} ({len(ids_eval):,} photos)", flush=True)

    summary, per_country = [], []
    for model in args.models:
        ids_train, labels_train, x_train = load_embeddings(EMBEDDINGS[model], args.train)
        ids_e, _, x_eval = load_embeddings(EMBEDDINGS[model], args.eval)
        if not (ids_e == ids_eval).all():
            raise ValueError(f"{model}: validation embedding ids differ")
        if model in EXCLUDE:
            seen = set(pd.read_csv(project_path("data/manifests") / f"{EXCLUDE[model]}.csv", dtype={"id": str})["id"])
            keep = ~np.isin(ids_train, list(seen))
            ids_train, labels_train, x_train = ids_train[keep], labels_train[keep], x_train[keep]
        values_train = {"drive_side": side_of_class[labels_train], **{a: raw.loc[ids_train, a].to_numpy() for a in ("climate", "land_cover")}}
        values_eval = {"drive_side": side_of_class[labels_eval], **{a: raw.loc[ids_eval, a].to_numpy() for a in ("climate", "land_cover")}}
        one_hot = {a: encode(values_train[a], values_eval[a], args.min_count) for a in ATTRIBUTES}
        print(f"{model}: classifier trained on {len(ids_train):,} photos the model never saw | one-hot columns: "
              + ", ".join(f"{NAMES[a]} {one_hot[a][2]}" for a in ATTRIBUTES), flush=True)

        conditions = [("image", True, ())] + [(f"image + {NAMES[a]}", True, (a,)) for a in ATTRIBUTES]
        conditions += [("image + all three", True, ATTRIBUTES)]
        conditions += [(f"{NAMES[a]} alone", False, (a,)) for a in ATTRIBUTES] + [("all three alone", False, ATTRIBUTES)]
        reference = None
        for name, with_image, attributes in conditions:
            start = time.time()
            parts_train = ([x_train] if with_image else []) + [one_hot[a][0] for a in attributes]
            parts_eval = ([x_eval] if with_image else []) + [one_hot[a][1] for a in attributes]
            probe, best_c, _ = fit_probe(np.hstack(parts_train), labels_train, args.seed)
            predicted = probe.predict(np.hstack(parts_eval))
            accuracy, macro_f1 = score(labels_eval, predicted)
            correct = predicted == labels_eval
            if reference is None:
                reference = correct
            row = {"model": model, "condition": name, "with_image": with_image, "attributes": "+".join(attributes),
                   "train_photos": len(ids_train), "c": best_c, "accuracy": accuracy, "macro_f1": macro_f1,
                   "gain_over_image": accuracy - reference.mean(),
                   "fixed": int((~reference & correct).sum()), "broken": int((reference & ~correct).sum())}
            summary.append(row)
            for k, code in enumerate(countries):
                in_country = labels_eval == k
                per_country.append({"model": model, "condition": name, "country": code,
                                    "accuracy": float(correct[in_country].mean())})
            paired = f" | fixed {row['fixed']}, broken {row['broken']}" if with_image and attributes else ""
            print(f"  {name:<26} {accuracy:6.1%} (macro-F1 {macro_f1:.3f}, C={best_c}) | gain over image "
                  f"{row['gain_over_image'] * 100:+5.1f} pts{paired} | {(time.time() - start) / 60:.1f} min", flush=True)

    pd.DataFrame(summary).to_csv(run_dir / "summary.csv", index=False)
    pd.DataFrame(per_country).to_csv(run_dir / "per_country.csv", index=False)
    print(f"Results in {run_dir}", flush=True)


if __name__ == "__main__":
    main()

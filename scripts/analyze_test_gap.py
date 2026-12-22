"""Why are all models lower on test than on validation? (analysis after the final evaluation, 2026-12-22)

Hypothesis: the validation photos were drawn from the official OSV-5M train split, like our training photos,
so even 1 km and a sequence apart they may be closer to the training photos (same places, regions,
photographers) than the test photos, which come from the official test split. Models trained on our photos
would then gain from that closeness on validation, while the zero-shot model, which never saw them, would not.

No model is run or changed: the analysis uses the manifests (coordinates, region, sequence) and the scores
saved by scripts/evaluate_test.py on validation and test.
  1. distance from each validation / test photo to the nearest training photo (P1 for the CNNs and
     EfficientNet, P2 for the StreetCLIP models), per country;
  2. accuracy by distance band, validation and test pooled, for each model; the advantage of the trained
     StreetCLIP models over zero-shot by band;
  3. sequences shared with the training photos;
  4. regions: share of the photos of each country in regions that hold at least 1% of its training photos.
The photographer (creator_id) cannot be checked: it is only in the raw OSV-5M CSVs, deleted after stage 10.

Outputs in outputs/runs/<date>_test_gap_analysis/: distances.csv, accuracy_by_distance.csv, regions.csv,
summary.json.

Usage:  python scripts/analyze_test_gap.py
"""

import json

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from geoguessr_classifier.config import load_config, load_country_codes, new_run_dir, project_path
from geoguessr_classifier.geo import EARTH_RADIUS_KM

MODELS = {"cnn_final": "train_p1", "efficientnet_linear": "train_p1", "streetclip_zero_shot": "train_p2",
          "streetclip_frozen": "train_p2", "streetclip_ft": "train_p2"}
BANDS = [1, 2, 5, 10, 25, 100, np.inf]  # km; no photo is closer than 1 km to a training photo
LABELS = ["1-2 km", "2-5 km", "5-10 km", "10-25 km", "25-100 km", "> 100 km"]


def nearest_km(query: pd.DataFrame, ref: pd.DataFrame) -> np.ndarray:
    tree = BallTree(np.radians(ref[["latitude", "longitude"]].to_numpy(float)), metric="haversine")
    dist, _ = tree.query(np.radians(query[["latitude", "longitude"]].to_numpy(float)), k=1)
    return dist[:, 0] * EARTH_RADIUS_KM


def correct(run: str, key: str, ids: pd.Series) -> np.ndarray:
    z = np.load(project_path("outputs/runs") / run / f"logits_{key}.npz")
    assert (z["ids"] == ids.to_numpy()).all(), (run, key)
    return z["logits"].argmax(1) == z["labels"]


def main() -> None:
    manifests = project_path(load_config("data")["paths"]["manifests_dir"])
    read = lambda name: pd.read_csv(manifests / f"{name}.csv", dtype=str, keep_default_na=False)
    train = {m: read(m) for m in ("train_p1", "train_p2")}
    sets = {"val": read("val"), "test": read("test")}
    runs = {"val": "2026-12-22_final_evaluation_val", "test": "2026-12-22_final_evaluation_test"}
    run_dir = new_run_dir("test_gap_analysis")

    photos = []
    for split, df in sets.items():
        df = df[["id", "country", "latitude", "longitude", "region", "sequence"]].copy()
        df["split"] = split
        for m, tr in train.items():
            df[f"km_{m}"] = np.nan
            for country, part in df.groupby("country"):
                df.loc[part.index, f"km_{m}"] = nearest_km(part, tr[tr["country"] == country])
            df[f"shared_sequence_{m}"] = df["sequence"].isin(set(tr["sequence"])) & (df["sequence"] != "")
        for key in MODELS:
            df[f"correct_{key}"] = correct(runs[split], key, df["id"])
        photos.append(df)
    photos = pd.concat(photos, ignore_index=True)

    # 1. distances per country and split (to P2, the larger training set)
    dist = photos.groupby(["country", "split"])["km_train_p2"].agg(
        median="median", within_5km=lambda d: (d < 5).mean(), within_25km=lambda d: (d < 25).mean()).unstack()
    overall = photos.groupby("split")["km_train_p2"].agg(
        median="median", within_5km=lambda d: (d < 5).mean(), within_25km=lambda d: (d < 25).mean())
    dist.round(3).to_csv(run_dir / "distances.csv")

    # 2. accuracy by distance band (validation and test pooled), per model
    rows = []
    for key, m in MODELS.items():
        band = pd.cut(photos[f"km_{m}"], BANDS, labels=LABELS, right=False)
        for (label, split), part in photos.groupby([band, "split"], observed=True):
            rows.append({"model": key, "band": label, "split": split, "photos": len(part),
                         "accuracy": part[f"correct_{key}"].mean()})
    by_band = pd.DataFrame(rows)
    by_band.round(4).to_csv(run_dir / "accuracy_by_distance.csv", index=False)
    pooled = (photos.assign(band=pd.cut(photos["km_train_p2"], BANDS, labels=LABELS, right=False))
              .groupby("band", observed=True)
              .agg(photos=("id", "size"), val_share=("split", lambda s: (s == "val").mean()),
                   zero_shot=("correct_streetclip_zero_shot", "mean"), frozen=("correct_streetclip_frozen", "mean"),
                   fine_tuned=("correct_streetclip_ft", "mean")))
    pooled["frozen_minus_zero_shot"] = pooled["frozen"] - pooled["zero_shot"]
    pooled["fine_tuned_minus_zero_shot"] = pooled["fine_tuned"] - pooled["zero_shot"]

    # 3. shared sequences; 4. regions frequent in training
    shared = photos.groupby("split")[["shared_sequence_train_p1", "shared_sequence_train_p2"]].sum()
    region_rows = []
    for country, tr in train["train_p2"].groupby("country"):
        frequent = set(tr["region"].value_counts(normalize=True).loc[lambda s: s >= 0.01].index)
        for split, df in sets.items():
            part = df[df["country"] == country]
            region_rows.append({"country": country, "split": split,
                                "share_in_frequent_training_regions": part["region"].isin(frequent).mean(),
                                "top_regions": "; ".join(f"{r} {s:.0%}" for r, s in
                                                         part["region"].value_counts(normalize=True).head(3).items())})
    regions = pd.DataFrame(region_rows)
    regions.round(3).to_csv(run_dir / "regions.csv", index=False)

    # validation accuracy re-weighted to the test photos' distance profile: the part of the gap due to distance
    drop = {}
    for key in MODELS:
        d = by_band[by_band.model == key].pivot(index="band", columns="split", values=["accuracy", "photos"])
        val, test = (photos.loc[photos.split == s, f"correct_{key}"].mean() for s in ("val", "test"))
        reweighted = (d[("accuracy", "val")] * d[("photos", "test")] / d[("photos", "test")].sum()).sum()
        drop[key] = {"val": val, "val_reweighted_to_test_distances": reweighted, "test": test,
                     "gap": test - val, "gap_from_distance": reweighted - val}
    json.dump({"distance_to_train_p2": overall.to_dict(orient="index"), "shared_sequences": shared.to_dict(),
               "streetclip_by_band": pooled.reset_index().to_dict(orient="records"), "accuracy": drop},
              open(run_dir / "summary.json", "w"), indent=2, default=float)

    pd.set_option("display.width", 200)
    print("Distance to the nearest P2 training photo of the same country:\n" + overall.round(3).to_string())
    print("\nShared sequences with the training photos:\n" + shared.to_string())
    print("\nStreetCLIP models by distance band (validation + test pooled):\n" + pooled.round(3).to_string())
    print("\nAccuracy by band and split:\n" + by_band.pivot_table(index=["model", "band"], columns="split",
                                                                    values="accuracy", observed=True).round(3).to_string())
    print("\nPer country, distance (median km, share < 5 km):\n" + dist.round(2).to_string())
    print("\nRegions (share of photos in regions with >= 1% of the P2 training photos):\n"
          + regions.pivot(index="country", columns="split", values="share_in_frequent_training_regions").round(3).to_string())
    print("\nGap explained by distance (validation re-weighted to the test distances):\n"
          + (pd.DataFrame(drop).T * 100).round(1).to_string())
    print("\nArgentina, top regions:\n" + regions[regions.country == "AR"].to_string(index=False))
    print(f"\nResults in {run_dir}")


if __name__ == "__main__":
    main()

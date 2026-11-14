"""Stage 1: count images per country in the official OSV-5M splits and list eligible countries.

A country is eligible when it has at least `min_train_images` in train.csv and
`min_test_images` in test.csv (see configs/data.yaml).

Output: outputs/country_counts.csv (all countries) and outputs/eligible_countries.csv.

Usage:  python scripts/count_eligible_countries.py
"""

import pandas as pd

from geoguessr_classifier.config import load_config, project_path

COLUMNS = ["country", "quadtree_10_1000", "drive_side"]


def read_metadata(path) -> pd.DataFrame:
    # keep_default_na=False: otherwise pandas reads Namibia's code "NA" as a missing value.
    return pd.read_csv(path, usecols=COLUMNS, keep_default_na=False, dtype=str)


def main() -> None:
    cfg = load_config("data")
    raw_dir = project_path(cfg["paths"]["raw_dir"])
    out_dir = project_path(cfg["paths"]["outputs_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Reading train.csv (this takes a minute)...")
    train = read_metadata(raw_dir / "train.csv")
    test = read_metadata(raw_dir / "test.csv")
    print(f"train: {len(train):,} images | test: {len(test):,} images")

    counts = pd.DataFrame({
        "train_images": train.groupby("country").size(),
        "test_images": test.groupby("country").size(),
        # Number of distinct spatial cells: a rough measure of geographic coverage.
        "train_cells": train.groupby("country")["quadtree_10_1000"].nunique(),
        # Share of the country's images that fall in its single busiest cell (concentration).
        "top_cell_share": train.groupby("country")["quadtree_10_1000"]
                               .agg(lambda s: s.value_counts(normalize=True).iloc[0]),
        "drive_side": train.groupby("country")["drive_side"].agg(lambda s: s.mode().iloc[0]),
    }).fillna({"train_images": 0, "test_images": 0, "train_cells": 0})
    int_cols = ["train_images", "test_images", "train_cells"]
    counts[int_cols] = counts[int_cols].astype(int)
    counts = counts.sort_values("train_images", ascending=False)
    counts.index.name = "country"
    counts.to_csv(out_dir / "country_counts.csv")

    rules = cfg["eligibility"]
    eligible = counts[(counts["train_images"] >= rules["min_train_images"])
                      & (counts["test_images"] >= rules["min_test_images"])]
    eligible.to_csv(out_dir / "eligible_countries.csv")

    print(f"\nCountries in train: {len(counts)}")
    print(f"Eligible (train >= {rules['min_train_images']:,} and test >= {rules['min_test_images']}): "
          f"{len(eligible)}\n")
    print(eligible.to_string(float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()

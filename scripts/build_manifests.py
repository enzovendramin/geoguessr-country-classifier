"""Stage 2: build reproducible manifests (lists of image ids) for test, validation and training.

Rules (configs/data.yaml):
  * test       : N random images per country from the official test split.
  * validation : N random images per country from the official train split.
  * train pool : the remaining train images, minus those closer than `buffer_km` to any
                 validation image and those sharing a Mapillary sequence with one.
  * training   : each country's pool is shuffled once into a queue; phase pK takes the first
                 phases[pK] images of the queue, so smaller phases are nested in larger ones.
  * exp. A     : the first n_c images of each queue, n_c proportional to the country's
                 frequency in the original train split (with a floor), same total as B.

Every random draw uses a generator seeded by (seed, country, purpose), so results do not
depend on CSV row order, and adding a country later does not change the others.

Outputs in data/manifests/: test.csv, val.csv, train_master.csv, train_p0.csv ... train_p4.csv,
train_exp_a.csv and manifest_info.yaml.

Usage:  python scripts/build_manifests.py
"""

import zlib
from datetime import date

import numpy as np
import pandas as pd
import yaml

from geoguessr_classifier.config import load_config, load_country_codes, project_path
from geoguessr_classifier.geo import within_km

COLUMNS = ["id", "latitude", "longitude", "country", "sequence", "quadtree_10_1000", "region", "city"]
LATLON = ["latitude", "longitude"]


def read_split(path, countries: list[str]) -> pd.DataFrame:
    """Read a metadata CSV keeping only the project countries (in chunks, to save memory)."""
    chunks = []
    for chunk in pd.read_csv(path, usecols=COLUMNS, dtype=str, keep_default_na=False, chunksize=500_000):
        chunks.append(chunk[chunk["country"].isin(countries)])
    df = pd.concat(chunks, ignore_index=True).rename(columns={"quadtree_10_1000": "cell"})
    df[LATLON] = df[LATLON].astype(float)
    if df["id"].duplicated().any():
        raise ValueError(f"duplicated ids in {path}")
    return df


def rng_for(seed: int, country: str, purpose: str) -> np.random.Generator:
    return np.random.default_rng([seed, zlib.crc32(country.encode()), zlib.crc32(purpose.encode())])


def shuffle(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Deterministic shuffle: sort by id first so the input row order does not matter."""
    df = df.sort_values("id", kind="stable").reset_index(drop=True)
    return df.iloc[rng.permutation(len(df))].reset_index(drop=True)


def proportional_allocation(counts: pd.Series, total: int, minimum: int) -> pd.Series:
    """Split `total` proportionally to `counts`, giving at least `minimum` to every country.

    Countries whose proportional share would fall below the minimum get the minimum; the rest
    of the budget is split proportionally among the others (repeated until stable). Rounding
    uses the largest-remainder method so the result sums exactly to `total`.
    """
    fixed = pd.Series(dtype=float)
    free = counts.astype(float)
    while True:
        budget = total - minimum * len(fixed)
        share = free / free.sum() * budget
        below = share[share < minimum].index
        if len(below) == 0:
            break
        fixed = pd.concat([fixed, pd.Series(minimum, index=below, dtype=float)])
        free = free.drop(below)
    raw = pd.concat([fixed, share]).reindex(counts.index)
    alloc = np.floor(raw).astype(int)
    leftover = total - alloc.sum()
    order = (raw - alloc).sort_values(ascending=False).index[:leftover]
    alloc[order] += 1
    return alloc


def main() -> None:
    cfg = load_config("data")
    seed = cfg["seed"]
    countries = load_country_codes()
    raw_dir = project_path(cfg["paths"]["raw_dir"])
    out_dir = project_path(cfg["paths"]["manifests_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    val_cfg, phases, exp_a_cfg = cfg["validation"], cfg["phases"], cfg["experiment_a"]

    print("Reading metadata (about a minute)...")
    train_all = read_split(raw_dir / "train.csv", countries)
    test_all = read_split(raw_dir / "test.csv", countries)
    print(f"train rows (16 countries): {len(train_all):,} | test rows: {len(test_all):,}")

    # 1. Fixed test set.
    test = pd.concat([
        shuffle(test_all[test_all["country"] == c], rng_for(seed, c, "test")).head(cfg["test_images_per_country"])
        for c in countries
    ], ignore_index=True)

    # 2. Validation set (from the official train split).
    val = pd.concat([
        shuffle(train_all[train_all["country"] == c], rng_for(seed, c, "val")).head(val_cfg["images_per_country"])
        for c in countries
    ], ignore_index=True)

    # 3. Train pool: remove validation images, their 1 km neighbourhood and their sequences.
    #    Checked against the validation images of ALL countries (border areas).
    rest = train_all[~train_all["id"].isin(val["id"])]
    near_val = within_km(rest[LATLON].to_numpy(), val[LATLON].to_numpy(), val_cfg["buffer_km"])
    if val_cfg["exclude_same_sequence"]:
        val_sequences = set(val["sequence"]) - {""}
        same_sequence = rest["sequence"].isin(val_sequences).to_numpy()
    else:
        same_sequence = np.zeros(len(rest), dtype=bool)
    pool = rest[~(near_val | same_sequence)]
    removed = pd.DataFrame({"country": rest["country"], "near_val": near_val, "same_sequence": same_sequence})

    # 4. Experiment A allocation (proportional to the original train frequency).
    original_counts = train_all["country"].value_counts().reindex(countries)
    exp_a_alloc = proportional_allocation(original_counts, exp_a_cfg["total_images"], exp_a_cfg["min_per_country"])

    # 5. One shuffled queue per country; keep as many images as the largest training set needs.
    max_phase = max(phases.values())
    queues = []
    for c in countries:
        queue = shuffle(pool[pool["country"] == c], rng_for(seed, c, "train"))
        needed = max(max_phase, int(exp_a_alloc[c]))
        if len(queue) < needed:
            raise ValueError(f"{c}: only {len(queue)} train images available, {needed} needed")
        queue = queue.head(needed).copy()
        queue["rank"] = np.arange(len(queue))
        queues.append(queue)
    train_master = pd.concat(queues, ignore_index=True)
    for name, size in phases.items():
        train_master[name] = train_master["rank"] < size
    train_master["exp_a"] = train_master["rank"] < train_master["country"].map(exp_a_alloc)

    # 6. Write manifests.
    test.assign(split="test").to_csv(out_dir / "test.csv", index=False)
    val.assign(split="val").to_csv(out_dir / "val.csv", index=False)
    train_master.assign(split="train").to_csv(out_dir / "train_master.csv", index=False)
    base_cols = [c for c in train_master.columns if c not in list(phases) + ["exp_a"]]
    for name in list(phases) + ["exp_a"]:
        subset = train_master.loc[train_master[name], base_cols].assign(split="train")
        subset.to_csv(out_dir / f"train_{name}.csv", index=False)

    per_country = pd.DataFrame({
        "train_original": original_counts,
        "removed_near_val": removed.groupby("country")["near_val"].sum(),
        "removed_same_sequence": removed.groupby("country")["same_sequence"].sum(),
        "train_pool": pool["country"].value_counts(),
        "exp_a": exp_a_alloc,
    }).reindex(countries).astype(int)
    info = {
        "created": date.today().isoformat(),
        "seed": seed,
        "countries": countries,
        "config": {k: cfg[k] for k in ["sampling", "test_images_per_country", "validation", "phases", "experiment_a"]},
        "per_country": {c: per_country.loc[c].to_dict() for c in countries},
    }
    with open(out_dir / "manifest_info.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(info, f, sort_keys=False)

    print(f"\ntest: {len(test):,} | val: {len(val):,} | train_master: {len(train_master):,}")
    print(per_country.to_string())
    print(f"\nManifests written to {out_dir}")


if __name__ == "__main__":
    main()

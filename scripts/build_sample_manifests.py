"""Stage 6: training draws for the balancing experiment (A vs B) and the learning curve.

Two different seeds are kept apart:
  * the *split seed* (configs/data.yaml, 42) fixed the test set, the validation set and the
    leakage-free training queue of each country (train_master.csv: 10,000 images per country,
    already checked against validation with the 1 km zone and the sequences). Never changed here.
  * the *sampling seed* chooses which training images of that queue a repetition uses.

For each sampling seed s, every country's queue is put in one random order (rank 0, 1, ...):
  train_b_s<s>.csv : the first 1,000 images of each country (configuration B, balanced);
  train_a_s<s>.csv : the first n_c images, n_c proportional to the country's original frequency
                     (configuration A, same allocation as train_exp_a, total 16,000).
A and B of the same seed come from the same order, so they share images (as A and P1 do).
The "rank" column of train_b gives the nested learning-curve subsets: rank < 10, 50, 200, 1000.

Seed 42 keeps the original queue order, so train_b_s42 = train_p1 and train_a_s42 = train_exp_a
(checked). Other seeds reshuffle the queue with their own generator.

Usage:  python scripts/build_sample_manifests.py --seeds 42 43 44
"""

import argparse
import zlib

import numpy as np
import pandas as pd
import yaml

from geoguessr_classifier.config import load_config, load_country_codes, project_path

FLAGS = ["p0", "p1", "p2", "p3", "p4", "exp_a"]  # train_master columns that belong to the original order
B_PER_COUNTRY = 1000


def draw_order(queue: pd.DataFrame, country: str, split_seed: int, sampling_seed: int) -> pd.DataFrame:
    """The country's queue in the order used by this sampling seed (new 'rank' column)."""
    if sampling_seed == split_seed:
        queue = queue.sort_values("rank", kind="stable")            # original order
    else:
        rng = np.random.default_rng([sampling_seed, zlib.crc32(country.encode()), zlib.crc32(b"resample")])
        queue = queue.sort_values("id", kind="stable")              # independent of the file's row order
        queue = queue.iloc[rng.permutation(len(queue))]
    return queue.assign(rank=np.arange(len(queue))).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()

    cfg = load_config("data")
    split_seed = cfg["seed"]
    countries = load_country_codes()
    mdir = project_path(cfg["paths"]["manifests_dir"])
    master = pd.read_csv(mdir / "train_master.csv", dtype=str, keep_default_na=False)
    master["rank"] = master["rank"].astype(int)
    info = yaml.safe_load(open(mdir / "manifest_info.yaml", encoding="utf-8"))
    alloc_a = {c: int(info["per_country"][c]["exp_a"]) for c in countries}
    held_out = set(pd.read_csv(mdir / "val.csv", usecols=["id"], dtype=str)["id"]) | \
        set(pd.read_csv(mdir / "test.csv", usecols=["id"], dtype=str)["id"])
    columns = [c for c in master.columns if c not in FLAGS]

    for seed in args.seeds:
        ordered = {c: draw_order(master[master["country"] == c], c, split_seed, seed) for c in countries}
        b = pd.concat([ordered[c].head(B_PER_COUNTRY) for c in countries], ignore_index=True)[columns]
        a = pd.concat([ordered[c].head(alloc_a[c]) for c in countries], ignore_index=True)[columns]

        # Checks: sizes, no validation/test image, nothing outside the leakage-free queue.
        for name, df, expected in [("b", b, {c: B_PER_COUNTRY for c in countries}), ("a", a, alloc_a)]:
            counts = df["country"].value_counts().to_dict()
            assert counts == expected, f"seed {seed} {name}: wrong counts {counts}"
            assert not df["id"].duplicated().any(), f"seed {seed} {name}: duplicated ids"
            assert not set(df["id"]) & held_out, f"seed {seed} {name}: validation/test image in training"
        if seed == split_seed:
            for name, df, original in [("b", b, "train_p1"), ("a", a, "train_exp_a")]:
                ids = pd.read_csv(mdir / f"{original}.csv", usecols=["id"], dtype=str)["id"]
                assert set(df["id"]) == set(ids), f"seed {seed} {name} differs from {original}"

        b.to_csv(mdir / f"train_b_s{seed}.csv", index=False)
        a.to_csv(mdir / f"train_a_s{seed}.csv", index=False)
        print(f"seed {seed}: train_b_s{seed}.csv ({len(b):,}) and train_a_s{seed}.csv ({len(a):,}) written")

    all_ids = set()
    for seed in args.seeds:
        for name in ("a", "b"):
            all_ids |= set(pd.read_csv(mdir / f"train_{name}_s{seed}.csv", usecols=["id"], dtype=str)["id"])
    print(f"Distinct training images over all draws: {len(all_ids):,}")


if __name__ == "__main__":
    main()

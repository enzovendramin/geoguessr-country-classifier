"""Stage 2 check: verify the manifests built by build_manifests.py.

Checks counts, nesting, absence of overlap and of geographic / sequence leakage, and that
every id comes from the right official split.

Usage:  python scripts/verify_manifests.py
"""

import sys

import pandas as pd

from geoguessr_classifier.config import load_config, load_country_codes, project_path
from geoguessr_classifier.geo import within_km

LATLON = ["latitude", "longitude"]
failures = []


def check(condition: bool, message: str) -> None:
    print(f"  [{'ok' if condition else 'FAIL'}] {message}")
    if not condition:
        failures.append(message)


def read(path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"id": str, "sequence": str, "cell": str, "country": str},
                       keep_default_na=False)


def main() -> int:
    cfg = load_config("data")
    countries = load_country_codes()
    mdir = project_path(cfg["paths"]["manifests_dir"])
    raw_dir = project_path(cfg["paths"]["raw_dir"])
    phases = cfg["phases"]
    val_cfg = cfg["validation"]

    test, val, master = read(mdir / "test.csv"), read(mdir / "val.csv"), read(mdir / "train_master.csv")
    subsets = {name: read(mdir / f"train_{name}.csv") for name in list(phases) + ["exp_a"]}

    print("Countries and counts")
    for name, df, expected in [("test", test, cfg["test_images_per_country"]),
                               ("val", val, val_cfg["images_per_country"])]:
        counts = df["country"].value_counts()
        check(set(counts.index) == set(countries), f"{name}: exactly the 16 project countries")
        check((counts == expected).all(), f"{name}: {expected} images per country")
    for name, size in phases.items():
        counts = subsets[name]["country"].value_counts().reindex(countries)
        check((counts == size).all(), f"train_{name}: {size} images per country")
    exp_a = subsets["exp_a"]
    a_counts = exp_a["country"].value_counts().reindex(countries)
    check(len(exp_a) == cfg["experiment_a"]["total_images"], f"exp_a: {len(exp_a):,} images in total")
    check(a_counts.min() >= cfg["experiment_a"]["min_per_country"], f"exp_a: every country >= floor (min {a_counts.min()})")

    print("Nesting")
    names = sorted(phases, key=phases.get)
    for small, large in zip(names, names[1:]):
        check(set(subsets[small]["id"]) <= set(subsets[large]["id"]), f"train_{small} is inside train_{large}")
    check(set(exp_a["id"]) <= set(master["id"]), "exp_a is inside train_master")
    for name in list(phases) + ["exp_a"]:
        flagged = set(master.loc[master[name].astype(str) == "True", "id"])
        check(flagged == set(subsets[name]["id"]), f"train_{name}.csv matches the flag in train_master")

    print("No overlap between splits")
    for a_name, a, b_name, b in [("train", master, "val", val), ("train", master, "test", test), ("val", val, "test", test)]:
        check(not (set(a["id"]) & set(b["id"])), f"{a_name} and {b_name} share no image")
    for name, df in [("test", test), ("val", val), ("train_master", master)]:
        check(not df["id"].duplicated().any(), f"{name}: no duplicated ids")

    print("No leakage between train and validation")
    near = within_km(master[LATLON].to_numpy(), val[LATLON].to_numpy(), val_cfg["buffer_km"])
    check(not near.any(), f"no train image within {val_cfg['buffer_km']} km of a validation image ({near.sum()} found)")
    shared = (set(master["sequence"]) & set(val["sequence"])) - {""}
    check(not shared, f"no sequence shared by train and validation ({len(shared)} found)")

    print("Separation from the official test split (OSV-5M rule)")
    for name, df in [("train", master), ("val", val)]:
        near = within_km(df[LATLON].to_numpy(), test[LATLON].to_numpy(), 1.0)
        check(not near.any(), f"no {name} image within 1 km of a test image ({near.sum()} found)")

    print("Ids come from the right official split")
    raw_test_ids = set(pd.read_csv(raw_dir / "test.csv", usecols=["id"], dtype=str)["id"])
    raw_train_ids = set(pd.read_csv(raw_dir / "train.csv", usecols=["id"], dtype=str)["id"])
    check(set(test["id"]) <= raw_test_ids, "test ids are in the official test split")
    check((set(val["id"]) | set(master["id"])) <= raw_train_ids, "val and train ids are in the official train split")

    print(f"\n{'ALL CHECKS PASSED' if not failures else f'{len(failures)} CHECK(S) FAILED'}")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())

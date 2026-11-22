"""Export the OSV-5M location attributes of the project's photos to a small CSV.

The attributes (climate zone, land cover, soil) are only in the raw train CSV (about 3 GB, kept on the
laptop until stage 10). Stage 10b trains on the cluster, which only needs those of the training and
validation photos: this script writes them to data/manifests/location_attributes.csv (about 1 MB), which
auxiliary.read_attributes reads instead of the raw CSV when it exists.

Usage:  python scripts/export_location_attributes.py
"""

import pandas as pd

from geoguessr_classifier.auxiliary import ATTRIBUTES_FILE, TARGETS, read_attributes
from geoguessr_classifier.config import load_config, project_path

MANIFESTS = ("train_p2", "val")  # P2 contains P0 and P1


def main() -> None:
    mdir = project_path(load_config("data")["paths"]["manifests_dir"])
    ids = set()
    for name in MANIFESTS:
        ids |= set(pd.read_csv(mdir / f"{name}.csv", usecols=["id"], dtype=str)["id"])
    out = project_path(ATTRIBUTES_FILE)
    if out.exists():
        out.unlink()  # read from the raw CSV, not from an earlier export
    table = read_attributes(ids, sorted(TARGETS))
    if set(table.index) != ids:
        raise ValueError(f"{len(ids - set(table.index))} photos are missing from the raw CSV")
    table.sort_index().to_csv(out)
    print(f"{len(table):,} photos ({', '.join(MANIFESTS)}), columns {sorted(TARGETS)} -> {out}")


if __name__ == "__main__":
    main()

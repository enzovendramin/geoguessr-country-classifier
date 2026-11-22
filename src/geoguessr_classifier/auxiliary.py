"""OSV-5M location attributes as extra training targets (stage 10b, multi-task learning).

The attributes (climate zone, land cover class, ...) describe the photo's location, not the photo, so they
are never model inputs at evaluation (PROJECT.md section 2). In multi-task training the model predicts them
from the photo, next to the country, through extra output layers ("auxiliary heads"); the loss is
    country loss + weight x (sum of the auxiliary losses),
and only the country output is evaluated.
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from geoguessr_classifier.config import load_config, project_path

TARGETS = {"climate", "land_cover", "soil"}  # categorical OSV-5M columns that can be auxiliary targets
# Small export of these attributes for the training and validation photos (scripts/export_location_attributes.py);
# the cluster has it but not the raw CSV.
ATTRIBUTES_FILE = "data/manifests/location_attributes.csv"


def read_attributes(ids, columns) -> pd.DataFrame:
    """OSV-5M attributes of the given photos: from the small export when it holds them all, otherwise from
    the raw train CSV (about 10 s)."""
    exported = project_path(ATTRIBUTES_FILE)
    if exported.exists():
        table = pd.read_csv(exported, dtype={"id": str}).set_index("id")
        if set(columns) <= set(table.columns) and set(ids) <= set(table.index):
            return table.loc[table.index.isin(ids), list(columns)]
    raw = project_path(load_config("data")["paths"]["raw_dir"]) / "train.csv"
    parts = [chunk[chunk["id"].isin(ids)] for chunk in
             pd.read_csv(raw, usecols=["id", *columns], dtype={"id": str}, chunksize=500_000)]
    return pd.concat(parts).set_index("id")


def encode_targets(train_ids, eval_ids, targets, min_count: int = 30):
    """Class index of every photo for every target. Values with at least min_count training photos get their
    own class; rarer values, values never seen in training and missing values share the last class.
    Returns (train codes [N, T], eval codes [M, T], number of classes per target)."""
    unknown = set(targets) - TARGETS
    if unknown:
        raise ValueError(f"unknown auxiliary targets {sorted(unknown)}; allowed: {sorted(TARGETS)}")
    attributes = read_attributes(set(train_ids) | set(eval_ids), list(targets))
    train_codes, eval_codes, n_classes = [], [], []
    for target in targets:
        values = attributes.loc[list(train_ids), target]
        counts = values.value_counts()
        index = {v: k for k, v in enumerate(sorted(counts[counts >= min_count].index))}
        rare = len(index)
        train_codes.append([index.get(v, rare) for v in values])
        eval_codes.append([index.get(v, rare) for v in attributes.loc[list(eval_ids), target]])
        n_classes.append(rare + 1)
    return np.array(train_codes, dtype=np.int64).T, np.array(eval_codes, dtype=np.int64).T, n_classes


class WithTargets(Dataset):
    """Wraps a dataset of (image, country) and appends the auxiliary class indices: (image, country, targets)."""

    def __init__(self, base, codes: np.ndarray):
        if len(base) != len(codes):
            raise ValueError(f"{len(base)} photos but {len(codes)} rows of auxiliary targets")
        self.base, self.codes = base, torch.as_tensor(codes)
        self.ids, self.labels = base.ids, base.labels

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, i):
        image, label = self.base[i]
        return image, label, self.codes[i]


def multitask_loss(logits, aux_logits, labels, aux_labels, weight: float, loss_fn):
    """Total loss, country loss and the list of auxiliary losses."""
    country = loss_fn(logits, labels)
    aux = [loss_fn(out, aux_labels[:, k]) for k, out in enumerate(aux_logits)]
    return country + weight * sum(aux), country, aux

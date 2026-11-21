"""Stage 9.1: test-time horizontal flip of the validation photos, for each model of the clue study.

A horizontal flip turns left-hand traffic into right-hand traffic (and also mirrors text). If a model
relies on the driving side, flipped photos should send its errors to countries with the other driving
side. Each model is evaluated on the original and on the flipped photos (same images); on the whole
validation set the original accuracy must match the model's recorded one, which checks the loading.

Outputs in outputs/runs/<date>_<name>/: summary.csv (per model and version: accuracy, top-3,
macro-F1, driving-side split, share of predictions changed by the flip), per_country.csv,
logits_<model>.npz (ids, labels, original, flipped), config.yaml.

Usage:  python scripts/flip_test.py                                    # three models, all of validation
        python scripts/flip_test.py --models cnn --per-country 20      # quick check on 320 photos
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Subset

from geoguessr_classifier.clue_models import MODEL_NAMES, driving_sides, load_clue_model
from geoguessr_classifier.config import load_config, load_country_codes, new_run_dir, project_path
from geoguessr_classifier.data import ManifestDataset
from geoguessr_classifier.metrics import compute_metrics, driving_side_split


def hflip(image, image_id):
    return image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)


def first_per_country(labels, n: int) -> list[int]:
    """Indices of the first n images of each country (small balanced subset for quick checks)."""
    counts, keep = {}, []
    for i, y in enumerate(labels):
        if counts.get(y, 0) < n:
            counts[y] = counts.get(y, 0) + 1
            keep.append(i)
    return keep


def predict(clue_model, dataset, indices, device, workers: int) -> np.ndarray:
    data = dataset if indices is None else Subset(dataset, indices)
    loader = DataLoader(data, batch_size=clue_model.batch_size, num_workers=workers, pin_memory=True)
    return torch.cat([clue_model.logits(images.to(device, non_blocking=True)).cpu() for images, _ in loader]).numpy()


def recorded_accuracy(name: str):
    path = project_path(load_config("clue_study")["models"][name]) / "metrics_val.json"
    return json.loads(path.read_text())["accuracy"] if path.exists() else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=MODEL_NAMES)
    parser.add_argument("--manifest", default="val")
    parser.add_argument("--per-country", type=int, default=None, help="only the first N photos of each country")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--name", default="flip_test")
    args = parser.parse_args()

    data_cfg = load_config("data")
    countries, sides = load_country_codes(), driving_sides()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = project_path(data_cfg["paths"]["manifests_dir"]) / f"{args.manifest}.csv"
    images_dir = project_path(data_cfg["paths"]["images_dir"])
    run_dir = new_run_dir(args.name)
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    (run_dir / "config.yaml").write_text(yaml.safe_dump({
        **vars(args), "model_runs": {m: load_config("clue_study")["models"][m] for m in args.models}, "gpu": gpu}))
    print(f"Run: {run_dir.name} | {args.manifest} | models {args.models} | {gpu}", flush=True)

    summary, per_country = [], []
    for name in args.models:
        start = time.time()
        clue_model = load_clue_model(name, device)
        logits = {}
        for version, modify in (("original", None), ("flipped", hflip)):
            dataset = ManifestDataset(manifest, images_dir, countries, clue_model.transform,
                                      decode_height=clue_model.decode_height, modify=modify)
            indices = first_per_country(dataset.labels, args.per_country) if args.per_country else None
            labels = np.asarray(dataset.labels if indices is None else [dataset.labels[i] for i in indices])
            ids = np.asarray(dataset.ids if indices is None else [dataset.ids[i] for i in indices])
            logits[version] = predict(clue_model, dataset, indices, device, args.workers)
        np.savez(run_dir / f"logits_{name}.npz", ids=ids, labels=labels, **logits)

        changed = float((logits["original"].argmax(1) != logits["flipped"].argmax(1)).mean())
        for version, scores in logits.items():
            summary.append({"model": name, "version": version, "images": len(labels),
                            **compute_metrics(scores, labels), **driving_side_split(scores, labels, sides),
                            "changed_predictions": changed if version == "flipped" else 0.0})
        for i, code in enumerate(countries):
            mask = labels == i
            per_country.append({"model": name, "country": code, "drive_side": sides[i], "images": int(mask.sum()),
                                **{f"accuracy_{v}": float((s[mask].argmax(1) == i).mean()) for v, s in logits.items()}})

        o, f = summary[-2], summary[-1]
        recorded = recorded_accuracy(name)
        recorded = f" (recorded on the whole set: {recorded:.3f})" if recorded is not None else ""
        print(f"{name}: accuracy {o['accuracy']:.3f} -> flipped {f['accuracy']:.3f}{recorded}", flush=True)
        print(f"  right driving side predicted {o['right_side_share']:.3f} -> {f['right_side_share']:.3f} | "
              f"errors to the other side {o['errors_other_side']} -> {f['errors_other_side']}, "
              f"to the same side {o['errors_same_side']} -> {f['errors_same_side']} | "
              f"predictions changed by the flip {changed:.1%} | {(time.time() - start) / 60:.1f} min", flush=True)
        del clue_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    pd.DataFrame(summary).to_csv(run_dir / "summary.csv", index=False)
    pd.DataFrame(per_country).to_csv(run_dir / "per_country.csv", index=False)
    print(f"Results in {run_dir}", flush=True)


if __name__ == "__main__":
    main()

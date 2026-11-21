"""Stage 9.3: category occlusion of the validation photos, for each model of the clue study.

For every photo, the model scores the original and, for each of the 9 clue groups, a version with the
group painted over and an area-matched control (geoguessr_classifier.occlusion). Needs the masks of
scripts/segment_images.py. Main measure: the accuracy drop when the group is hidden, read together
with the group's area. The control's drop is the reference for small groups; for large groups (sky,
road, vegetation) an equal area elsewhere removes most of the rest of the photo, so the "effect"
(control accuracy minus group accuracy) is not meaningful there (laptop check, 2026-11-21).

Outputs in outputs/runs/<date>_<name>/:
  logits_<model>.npz  ids, labels, conditions, logits (photos x versions x countries, float16)
  areas.npz           ids, groups, share of the centred square painted in the group and control versions
  summary.csv         per model and group: accuracies (original, group, control), effect, on all photos
                      and on the photos where the group is present
  per_country.csv     per model, group and country: effect on all photos
  config.yaml

Usage:  python scripts/occlusion_test.py                                     # three models, all of validation
        python scripts/occlusion_test.py --models cnn --per-country 5 --masks-dir outputs/segmentation/seg_check/masks
"""

import argparse
import time

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from geoguessr_classifier.clue_models import MODEL_NAMES, load_clue_model
from geoguessr_classifier.config import load_config, load_country_codes, new_run_dir, project_path
from geoguessr_classifier.occlusion import OcclusionDataset, group_index


def vistas_labels(model_id: str) -> dict:
    """id2label of the segmentation model, read from its config only (no weights needed)."""
    from transformers import AutoConfig
    return AutoConfig.from_pretrained(model_id).id2label


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=MODEL_NAMES)
    parser.add_argument("--manifest", default="val")
    parser.add_argument("--masks-dir", default=None, help="default: outputs/segmentation/<manifest>/masks")
    parser.add_argument("--per-country", type=int, default=None, help="only the first N photos of each country")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--name", default="occlusion_test")
    parser.add_argument("--control", choices=["outside", "anywhere"], default=None,
                        help="where the control blocks go (default: configs/clue_study.yaml)")
    args = parser.parse_args()

    data_cfg, study = load_config("data"), load_config("clue_study")
    occ = study["occlusion"]
    if args.control:
        occ["control"] = args.control
    countries = load_country_codes()
    manifest = pd.read_csv(project_path(data_cfg["paths"]["manifests_dir"]) / f"{args.manifest}.csv",
                           usecols=["id", "country"], dtype=str, keep_default_na=False)
    if args.per_country:
        manifest = manifest.groupby("country", sort=False).head(args.per_country).reset_index(drop=True)
    ids = manifest["id"].tolist()
    labels = np.array([countries.index(c) for c in manifest["country"]])
    masks_dir = project_path(args.masks_dir or f"outputs/segmentation/{args.manifest}/masks")
    missing = [i for i in ids if not (masks_dir / f"{i}.png").exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} masks missing in {masks_dir}, e.g. {missing[0]}")

    group_names, of_class = group_index(vistas_labels(study["segmentation"]["model"]), study["clue_groups"])
    groups = group_names[:-1]  # "other" is not occluded
    conditions = OcclusionDataset.conditions(groups)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    run_dir = new_run_dir(args.name)
    (run_dir / "config.yaml").write_text(yaml.safe_dump({
        **vars(args), "masks_dir": str(masks_dir), "occlusion": occ, "groups": study["clue_groups"],
        "model_runs": {m: study["models"][m] for m in args.models}, "gpu": gpu}))
    print(f"Run: {run_dir.name} | {len(ids):,} photos x {len(conditions)} versions | models {args.models} | {gpu}",
          flush=True)

    present = None
    summary, per_country = [], []
    for name in args.models:
        start = time.time()
        clue_model = load_clue_model(name, device)
        dataset = OcclusionDataset(ids, labels.tolist(), project_path(data_cfg["paths"]["images_dir"]), masks_dir,
                                   clue_model.transform, clue_model.decode_height, of_class, len(groups),
                                   occ["fill_rgb"], occ["seed"], occ["block_px"],
                                   outside_only=occ["control"] == "outside")
        photos_per_batch = max(1, clue_model.batch_size // len(conditions))
        loader = DataLoader(dataset, batch_size=photos_per_batch, num_workers=args.workers, pin_memory=True)
        logits, areas, done = [], [], 0
        for versions, _, area in loader:
            b, v = versions.shape[:2]
            scores = clue_model.logits(versions.flatten(0, 1).to(device, non_blocking=True))
            logits.append(scores.reshape(b, v, -1).cpu().numpy().astype(np.float16))
            areas.append(area.numpy())
            done += b
            if done % 1000 < b:
                print(f"  {name}: {done:,} photos, {done / (time.time() - start):.1f} photos/s", flush=True)
        logits, areas = np.concatenate(logits), np.concatenate(areas)
        np.savez(run_dir / f"logits_{name}.npz", ids=np.array(ids), labels=labels, conditions=np.array(conditions),
                 logits=logits)
        if present is None:  # the masks are the same for every model
            np.savez(run_dir / "areas.npz", ids=np.array(ids), groups=np.array(groups),
                     group_area=areas[:, :, 0], control_area=areas[:, :, 1])
            present = areas[:, :, 0] >= occ["present_threshold"]

        correct = logits.argmax(axis=2) == labels[:, None]  # photos x versions
        original = correct[:, 0]
        print(f"{name}: original accuracy {original.mean():.3f} | {(time.time() - start) / 60:.1f} min", flush=True)
        for g, group in enumerate(groups):
            hidden, control = correct[:, 1 + 2 * g], correct[:, 2 + 2 * g]
            on = present[:, g]
            row = {"model": name, "group": group, "photos": len(ids), "photos_present": int(on.sum()),
                   "mean_area": float(areas[:, g, 0].mean()),
                   "accuracy_original": float(original.mean()), "accuracy_group": float(hidden.mean()),
                   "accuracy_control": float(control.mean()),
                   "drop_group": float(original.mean() - hidden.mean()),
                   "drop_control": float(original.mean() - control.mean()),
                   "effect": float(control.mean() - hidden.mean())}
            if on.any():
                row.update({"present_accuracy_original": float(original[on].mean()),
                            "present_drop_group": float(original[on].mean() - hidden[on].mean()),
                            "present_drop_control": float(original[on].mean() - control[on].mean()),
                            "present_effect": float(control[on].mean() - hidden[on].mean())})
            summary.append(row)
            print(f"  {group:<19} mean area {row['mean_area']:5.1%}, present in {on.mean():5.1%} | drop when "
                  f"hidden {row['drop_group']:+.3f}, control {row['drop_control']:+.3f} | effect "
                  f"{row['effect']:+.3f}", flush=True)
            for c, code in enumerate(countries):
                in_country = labels == c
                per_country.append({"model": name, "group": group, "country": code,
                                    "photos_present": int((on & in_country).sum()),
                                    "mean_area": float(areas[in_country, g, 0].mean()),
                                    "accuracy_original": float(original[in_country].mean()),
                                    "drop_group": float(original[in_country].mean() - hidden[in_country].mean()),
                                    "drop_control": float(original[in_country].mean() - control[in_country].mean())})
        del clue_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    pd.DataFrame(summary).to_csv(run_dir / "summary.csv", index=False)
    pd.DataFrame(per_country).to_csv(run_dir / "per_country.csv", index=False)
    print(f"Results in {run_dir}", flush=True)


if __name__ == "__main__":
    main()

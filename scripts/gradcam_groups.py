"""Stage 9.4: share of each model's Grad-CAM heatmap falling on each clue group.

For every validation photo, the heatmap of the predicted country (clue_models.build_gradcam) is laid
over the centred square the model sees and compared with the segmentation of that square:
  heat share  part of the heatmap's total mass on the group's pixels;
  area share  part of the square covered by the group.
Their ratio (over all photos: mean heat share / mean area share) is the group's "attention
enrichment": above 1, the model looks at the group more than its size alone would explain. Heatmaps
show where the gradient is strong, not what the model needs; stage 9.3 (occlusion) measures that.

Outputs in outputs/runs/<date>_<name>/: shares_<model>.npz (ids, labels, predictions, groups,
heat_share and area_share, photos x groups including "other"), summary.csv (per model and group),
config.yaml.

Usage:  python scripts/gradcam_groups.py
        python scripts/gradcam_groups.py --models cnn --per-country 2 --masks-dir outputs/segmentation/seg_check/masks
"""

import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from geoguessr_classifier.clue_models import MODEL_NAMES, build_gradcam, load_clue_model
from geoguessr_classifier.config import load_config, load_country_codes, new_run_dir, project_path
from geoguessr_classifier.data import ManifestDataset
from geoguessr_classifier.occlusion import group_index

GRID = 128  # heatmaps and group maps are compared on a 128 x 128 grid over the square the model sees


class PhotosWithGroups(Dataset):
    """Model input of each photo + the clue group of each cell of the square the model sees."""

    def __init__(self, base: ManifestDataset, indices, masks_dir, of_class, view_fraction: float):
        self.base, self.indices = base, indices
        self.masks_dir, self.of_class, self.view_fraction = masks_dir, of_class, view_fraction

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, k):
        i = self.indices[k]
        image, label = self.base[i]
        groups = self.of_class[np.asarray(Image.open(self.masks_dir / f"{self.base.ids[i]}.png"))]
        height, width = groups.shape
        side = round(self.view_fraction * height)
        top, left = (height - side) // 2, (width - side) // 2
        view = Image.fromarray(groups[top:top + side, left:left + side].astype(np.uint8))
        view = np.asarray(view.resize((GRID, GRID), Image.Resampling.NEAREST)).astype(np.int64)
        return image, label, torch.from_numpy(view)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=MODEL_NAMES)
    parser.add_argument("--manifest", default="val")
    parser.add_argument("--masks-dir", default=None, help="default: outputs/segmentation/<manifest>/masks")
    parser.add_argument("--per-country", type=int, default=None, help="only the first N photos of each country")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--name", default="gradcam_groups")
    args = parser.parse_args()

    from transformers import AutoConfig

    data_cfg, study = load_config("data"), load_config("clue_study")
    countries = load_country_codes()
    group_names, of_class = group_index(AutoConfig.from_pretrained(study["segmentation"]["model"]).id2label,
                                        study["clue_groups"])
    masks_dir = project_path(args.masks_dir or f"outputs/segmentation/{args.manifest}/masks")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    run_dir = new_run_dir(args.name)
    (run_dir / "config.yaml").write_text(yaml.safe_dump({
        **vars(args), "masks_dir": str(masks_dir), "groups": group_names, "grid": GRID,
        "model_runs": {m: study["models"][m] for m in args.models}, "gpu": gpu}))

    summary = []
    for name in args.models:
        start = time.time()
        clue_model = load_clue_model(name, device)
        cam = build_gradcam(clue_model)
        base = ManifestDataset(project_path(data_cfg["paths"]["manifests_dir"]) / f"{args.manifest}.csv",
                               project_path(data_cfg["paths"]["images_dir"]), countries, clue_model.transform,
                               decode_height=clue_model.decode_height)
        indices = list(range(len(base)))
        if args.per_country:
            counts, indices = {}, []
            for i, y in enumerate(base.labels):
                if counts.get(y, 0) < args.per_country:
                    counts[y] = counts.get(y, 0) + 1
                    indices.append(i)
        loader = DataLoader(PhotosWithGroups(base, indices, masks_dir, of_class, clue_model.view_fraction),
                            batch_size=args.batch_size, num_workers=args.workers, pin_memory=True)
        heat_share, area_share, predictions = [], [], []
        n_groups = len(group_names)
        for images, _, groups in loader:
            heatmaps, logits = cam(images.to(device, non_blocking=True))
            heat = F.interpolate(heatmaps[:, None].float(), size=(GRID, GRID), mode="bilinear",
                                 align_corners=False)[:, 0].clamp(min=0).flatten(1)
            groups = groups.to(device).flatten(1)
            mass = torch.zeros(len(heat), n_groups, device=device).scatter_add_(1, groups, heat)
            heat_share.append((mass / mass.sum(1, keepdim=True).clamp(min=1e-8)).cpu().numpy())
            cells = torch.zeros_like(mass).scatter_add_(1, groups, torch.ones_like(heat))
            area_share.append((cells / groups.shape[1]).cpu().numpy())
            predictions.append(logits.argmax(1).cpu().numpy())
        heat_share, area_share = np.concatenate(heat_share), np.concatenate(area_share)
        labels = np.array([base.labels[i] for i in indices])
        np.savez(run_dir / f"shares_{name}.npz", ids=np.array([base.ids[i] for i in indices]), labels=labels,
                 predictions=np.concatenate(predictions), groups=np.array(group_names),
                 heat_share=heat_share.astype(np.float32), area_share=area_share.astype(np.float32))
        accuracy = float((np.concatenate(predictions) == labels).mean())
        print(f"{name}: {len(indices):,} photos, accuracy {accuracy:.3f} | {(time.time() - start) / 60:.1f} min",
              flush=True)
        for g, group in enumerate(group_names):
            heat, area = float(heat_share[:, g].mean()), float(area_share[:, g].mean())
            summary.append({"model": name, "group": group, "mean_area_share": area, "mean_heat_share": heat,
                            "enrichment": heat / area if area > 0 else float("nan")})
            print(f"  {group:<19} area {area:6.1%} | heatmap {heat:6.1%} | enrichment "
                  f"{heat / area if area > 0 else float('nan'):5.2f}", flush=True)
        del cam, clue_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    pd.DataFrame(summary).to_csv(run_dir / "summary.csv", index=False)
    print(f"Results in {run_dir}", flush=True)


if __name__ == "__main__":
    main()

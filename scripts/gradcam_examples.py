"""Grad-CAM diagnostics for a trained CNN run, on validation images.

Produces, inside the run folder:
  gradcam_examples.png : 2 random validation images per country, heatmap of the predicted class,
                         title "true -> predicted (probability)".
  gradcam_mean.png     : heatmap averaged over all validation images (where the model looks on
                         average), plus the average per image row (top = sky, bottom = road/hood).

Usage:  python scripts/gradcam_examples.py --run outputs/runs/2026-11-14_baseline_cnn_p1
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Subset

from geoguessr_classifier.config import load_config, load_country_codes, project_path
from geoguessr_classifier.data import IMAGENET_MEAN, IMAGENET_STD, ManifestDataset, build_transforms
from geoguessr_classifier.gradcam import GradCAM
from geoguessr_classifier.models import build_model


def to_display(image: torch.Tensor) -> np.ndarray:
    """Undo the normalisation: tensor 3 x H x W -> H x W x 3 in [0, 1]."""
    mean = torch.tensor(IMAGENET_MEAN)[:, None, None]
    std = torch.tensor(IMAGENET_STD)[:, None, None]
    return (image.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="run folder with config.yaml and best_model.pt")
    parser.add_argument("--per-country", type=int, default=2)
    args = parser.parse_args()

    run_dir = project_path(args.run)
    cfg = yaml.safe_load(open(run_dir / "config.yaml", encoding="utf-8"))
    data_cfg = load_config("data")
    countries = load_country_codes()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(cfg["model"], len(countries)).to(device)
    model.load_state_dict(torch.load(run_dir / "best_model.pt", map_location=device))
    cam = GradCAM(model, model.features[-1])  # last convolutional block (14 x 14 maps)

    val_set = ManifestDataset(project_path(data_cfg["paths"]["manifests_dir"]) / "val.csv",
                              project_path(data_cfg["paths"]["images_dir"]), countries,
                              build_transforms(cfg["image"], cfg["augmentation"], train=False),
                              cfg["image"]["resize_height"])
    size = cfg["image"]["crop_size"]

    # 1. Average heatmap over the whole validation set.
    total, n = None, 0
    for images, _ in DataLoader(val_set, batch_size=64, num_workers=2):
        heatmaps, _ = cam(images.to(device))
        batch_sum = heatmaps.sum(dim=0)
        total = batch_sum if total is None else total + batch_sum
        n += len(images)
    mean_map = F.interpolate((total / n)[None, None], size=(size, size), mode="bilinear")[0, 0].cpu().numpy()
    fig, (ax_map, ax_rows) = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [1, 1]})
    ax_map.imshow(mean_map, cmap="jet")
    ax_map.set_title(f"Mean Grad-CAM over {n:,} validation images")
    ax_map.axis("off")
    ax_rows.plot(mean_map.mean(axis=1), np.arange(size))
    ax_rows.invert_yaxis()
    ax_rows.set_xlabel("mean importance")
    ax_rows.set_ylabel("image row (0 = top)")
    ax_rows.set_title("Importance per row")
    fig.tight_layout()
    fig.savefig(run_dir / "gradcam_mean.png", dpi=110)
    plt.close(fig)

    # 2. Examples: k random validation images per country.
    labels = np.array(val_set.labels)
    rng = np.random.default_rng(0)
    picks = [i for c in range(len(countries)) for i in rng.choice(np.where(labels == c)[0], args.per_country, replace=False)]
    images, true = next(iter(DataLoader(Subset(val_set, picks), batch_size=len(picks))))
    heatmaps, logits = cam(images.to(device))
    heatmaps = F.interpolate(heatmaps[:, None], size=(size, size), mode="bilinear")[:, 0].cpu().numpy()
    probs = logits.softmax(dim=1).cpu()

    cols = 8
    rows = int(np.ceil(len(picks) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.4, rows * 2.6))
    for k, ax in enumerate(axes.flat):
        ax.axis("off")
        if k >= len(picks):
            continue
        pred = int(probs[k].argmax())
        ax.imshow(to_display(images[k]))
        ax.imshow(heatmaps[k], cmap="jet", alpha=0.4)
        ok = pred == int(true[k])
        ax.set_title(f"{countries[true[k]]} -> {countries[pred]} ({probs[k, pred]:.0%})",
                     fontsize=9, color="green" if ok else "red")
    fig.suptitle("Grad-CAM of the predicted country (green = correct, red = wrong)")
    fig.tight_layout()
    fig.savefig(run_dir / "gradcam_examples.png", dpi=110)
    plt.close(fig)

    print(f"Saved gradcam_mean.png and gradcam_examples.png in {run_dir}")
    row_importance = mean_map.mean(axis=1)
    thirds = [row_importance[i * size // 3:(i + 1) * size // 3].mean() for i in range(3)]
    share = np.array(thirds) / sum(thirds)
    print(f"Share of mean importance by image third: top {share[0]:.0%} | middle {share[1]:.0%} | bottom {share[2]:.0%}")


if __name__ == "__main__":
    main()

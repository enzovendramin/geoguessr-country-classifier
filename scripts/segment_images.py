"""Stage 9.2: semantic segmentation of photos with Mask2Former trained on Mapillary Vistas.

Every pixel gets one of the 65 Vistas classes (road, lane marking, building, pole, traffic sign,
vegetation, sky, car, ego vehicle, ...). Each photo is resized to `input_height` (aspect ratio kept,
width rounded to a multiple of 32), segmented, and the class map is brought back to the photo's size.
The model's own image processor is not used: it squashes every photo into a 384 x 384 square.
Photos of the same size are batched together, so no padding is needed.

Outputs in outputs/segmentation/<out name>/:
  masks/<id>.png   class index of every pixel (0-64, order of the model's id2label), photo size
  fractions.npz    ids and the share of each class (n x 65) inside the centred square the StreetCLIP
                   models see (height x height; the CNN sees the central 87.5% of it)
  groups.csv       id, country and the share of each clue group (configs/clue_study.yaml) in that square
  examples.png     with --examples N: N photos next to their coloured clue groups
  config.yaml

Usage:  python scripts/segment_images.py --manifest val
        python scripts/segment_images.py --manifest val --per-country 2 --examples 16 --out-name seg_check
"""

import argparse
import os
import time
from collections import defaultdict

os.environ.setdefault("USE_TF", "0")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from geoguessr_classifier.config import load_config, project_path

# Colours of the clue groups in examples.png (validated categorical palette; camera car in near-black).
GROUP_COLOURS = {"lane_markings": "#eda100", "road": "#6250d6", "vegetation_terrain": "#008300", "sky": "#2a78d6",
                 "buildings": "#eb6834", "poles": "#1baf7a", "signs": "#e34948", "vehicles": "#e87ba4",
                 "camera_car": "#222222"}


class PhotoDataset(Dataset):
    def __init__(self, ids, images_dir, input_height: int, mean, std):
        self.ids, self.images_dir, self.input_height = ids, images_dir, input_height
        self.normalize = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean, std)])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        with Image.open(self.images_dir / f"{self.ids[i]}.jpg") as image:
            image = image.convert("RGB")
        width = max(32, round(image.width * self.input_height / image.height / 32) * 32)
        resized = image.resize((width, self.input_height), Image.Resampling.BILINEAR)
        return self.normalize(resized), self.ids[i], image.height, image.width


def size_batches(ids, images_dir, batch_size: int) -> list[list[int]]:
    """Batches of indices of photos with the same size (read from the file headers only)."""
    by_size = defaultdict(list)
    for i, image_id in enumerate(ids):
        with Image.open(images_dir / f"{image_id}.jpg") as image:
            by_size[image.size].append(i)
    return [group[k:k + batch_size] for group in by_size.values() for k in range(0, len(group), batch_size)]


def collate(items):
    images, ids, heights, widths = zip(*items)
    return torch.stack(images), list(ids), heights[0], widths[0]


@torch.no_grad()
def segment(model, images, height: int, width: int) -> np.ndarray:
    """Class index per pixel (B x height x width), as Mask2Former's semantic post-processing:
    each query's class probabilities (without "no object") weighted by its mask probabilities."""
    with torch.autocast(device_type=images.device.type, dtype=torch.float16, enabled=images.is_cuda):
        out = model(pixel_values=images)
    classes = out.class_queries_logits.float().softmax(-1)[..., :-1]
    masks = out.masks_queries_logits.float().sigmoid()
    scores = torch.einsum("bqc,bqhw->bchw", classes, masks)
    scores = F.interpolate(scores, size=(height, width), mode="bilinear", align_corners=False)
    return scores.argmax(1).to(torch.uint8).cpu().numpy()


def group_index(id2label: dict, groups: dict) -> tuple[list[str], np.ndarray]:
    """Group names (configured groups + "other") and the group of each class."""
    names = list(groups) + ["other"]
    label_to_class = {label: int(k) for k, label in id2label.items()}
    of_class = np.full(len(id2label), len(groups), dtype=np.int64)
    for g, labels in enumerate(groups.values()):
        for label in labels:
            if label not in label_to_class:
                raise ValueError(f"class {label!r} is not a class of the segmentation model")
            of_class[label_to_class[label]] = g
    return names, of_class


def central_fractions(mask: np.ndarray, n_classes: int) -> np.ndarray:
    height, width = mask.shape
    left = max(0, (width - height) // 2)
    square = mask[:, left:left + height]
    return np.bincount(square.ravel(), minlength=n_classes) / square.size


def plot_examples(ids, images_dir, masks_dir, of_class, group_names, path) -> None:
    colours = np.zeros((len(group_names), 4))
    for g, name in enumerate(group_names):
        if name in GROUP_COLOURS:
            colours[g] = matplotlib.colors.to_rgba(GROUP_COLOURS[name], alpha=0.6)
    rows = (len(ids) + 1) // 2
    fig, axes = plt.subplots(rows, 4, figsize=(16, 2.3 * rows + 0.6), squeeze=False)
    for k, ax in enumerate(axes.ravel()):
        ax.axis("off")
        if k // 2 >= len(ids):
            continue
        image_id = ids[k // 2]
        photo = np.asarray(Image.open(images_dir / f"{image_id}.jpg").convert("RGB"))
        ax.imshow(photo)
        if k % 2 == 1:
            groups = of_class[np.asarray(Image.open(masks_dir / f"{image_id}.png"))]
            ax.imshow(colours[groups])
        else:
            ax.set_title(image_id, fontsize=7)
    handles = [plt.Rectangle((0, 0), 1, 1, color=GROUP_COLOURS[n]) for n in group_names if n in GROUP_COLOURS]
    fig.legend(handles, [n for n in group_names if n in GROUP_COLOURS], loc="lower center", ncol=9, fontsize=9,
               frameon=False)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="val")
    parser.add_argument("--per-country", type=int, default=None, help="only the first N photos of each country")
    parser.add_argument("--input-height", type=int, default=None, help="default: configs/clue_study.yaml")
    parser.add_argument("--batch-size", type=int, default=1, help="1 photo at height 1024 needs ~3.9 GB of GPU memory")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--examples", type=int, default=0)
    parser.add_argument("--out-name", default=None, help="default: the manifest name")
    args = parser.parse_args()

    from transformers import Mask2FormerForUniversalSegmentation

    data_cfg, study = load_config("data"), load_config("clue_study")
    seg_cfg = study["segmentation"]
    input_height = args.input_height or seg_cfg["input_height"]
    images_dir = project_path(data_cfg["paths"]["images_dir"])
    manifest = pd.read_csv(project_path(data_cfg["paths"]["manifests_dir"]) / f"{args.manifest}.csv",
                           usecols=["id", "country"], dtype=str, keep_default_na=False)
    if args.per_country:
        manifest = manifest.groupby("country", sort=False).head(args.per_country).reset_index(drop=True)
    out_dir = project_path("outputs/segmentation") / (args.out_name or args.manifest)
    masks_dir = out_dir / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Mask2FormerForUniversalSegmentation.from_pretrained(seg_cfg["model"]).to(device).eval()
    id2label = model.config.id2label
    group_names, of_class = group_index(id2label, study["clue_groups"])
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    (out_dir / "config.yaml").write_text(yaml.safe_dump({**vars(args), "input_height": input_height,
                                                         "model": seg_cfg["model"], "gpu": gpu}))
    print(f"{seg_cfg['model']} | {args.manifest}: {len(manifest):,} photos | input height {input_height} | {gpu}",
          flush=True)

    ids = manifest["id"].tolist()
    # ImageNet normalisation, as in the model's preprocessor_config.json
    dataset = PhotoDataset(ids, images_dir, input_height, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    loader = DataLoader(dataset, batch_sampler=size_batches(ids, images_dir, args.batch_size),
                        num_workers=args.workers, collate_fn=collate, pin_memory=True)
    fractions, start = {}, time.time()
    for images, batch_ids, height, width in loader:
        for image_id, mask in zip(batch_ids, segment(model, images.to(device, non_blocking=True), height, width)):
            Image.fromarray(mask).save(masks_dir / f"{image_id}.png")
            fractions[image_id] = central_fractions(mask, len(id2label))
        if len(fractions) % 400 < len(batch_ids):
            print(f"  {len(fractions):,} photos, {len(fractions) / (time.time() - start):.1f} photos/s", flush=True)

    shares = np.stack([fractions[i] for i in ids]).astype(np.float32)
    np.savez(out_dir / "fractions.npz", ids=np.array(ids), fractions=shares,
             classes=np.array([id2label[k] for k in sorted(id2label, key=int)]))
    groups = np.zeros((len(ids), len(group_names)), dtype=np.float32)
    np.add.at(groups.T, of_class, shares.T)  # sum the class shares of each group
    pd.concat([manifest, pd.DataFrame(groups, columns=group_names)], axis=1).to_csv(
        out_dir / "groups.csv", index=False, float_format="%.4f")
    if args.examples:
        plot_examples(ids[:args.examples], images_dir, masks_dir, of_class, group_names, out_dir / "examples.png")
    elapsed = time.time() - start
    memory = f" | peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB" if device.type == "cuda" else ""
    print(f"{len(ids):,} photos in {elapsed / 60:.1f} min ({len(ids) / elapsed:.1f} photos/s){memory} -> {out_dir}",
          flush=True)


if __name__ == "__main__":
    main()

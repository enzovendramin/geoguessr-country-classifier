"""Datasets and image transforms."""

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2

# Mean and standard deviation of each colour channel on ImageNet: the usual normalisation,
# also expected by the pretrained models of stage 5.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class ManifestDataset(Dataset):
    """Images listed in a manifest CSV, with the country turned into a class index.

    modify: optional function (PIL image, image id) -> PIL image, applied to the photo before the
    transform (stage 9 tests such as horizontal flips or occlusion).
    """

    def __init__(self, manifest_csv, images_dir, countries: list[str], transform, decode_height: int | None = None,
                 modify=None):
        df = pd.read_csv(manifest_csv, usecols=["id", "country"], dtype=str, keep_default_na=False)
        class_index = {code: i for i, code in enumerate(countries)}
        self.ids = df["id"].tolist()
        self.labels = [class_index[c] for c in df["country"]]
        self.images_dir = images_dir
        self.transform = transform
        self.decode_height = decode_height
        self.modify = modify

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i):
        with Image.open(self.images_dir / f"{self.ids[i]}.jpg") as image:
            if self.decode_height:
                # JPEG "draft" mode decodes directly at 1/2, 1/4 or 1/8 scale, never below the
                # requested size: ~3x faster than decoding at full size and resizing afterwards.
                scale = self.decode_height / image.height
                image.draft("RGB", (round(image.width * scale), self.decode_height))
            image = image.convert("RGB")
        if self.modify is not None:
            image = self.modify(image, self.ids[i])
        return self.transform(image), self.labels[i]


def build_transforms(image_cfg: dict, aug_cfg: dict, train: bool) -> v2.Compose:
    """Resize to a fixed height, crop a square, convert to a normalised tensor."""
    steps = [v2.Resize(image_cfg["resize_height"])]  # resizes the shorter side (the height)
    if train and aug_cfg["random_crop"]:
        steps.append(v2.RandomCrop(image_cfg["crop_size"]))
    else:
        steps.append(v2.CenterCrop(image_cfg["crop_size"]))
    if train and aug_cfg.get("color_jitter"):
        steps.append(v2.ColorJitter(**aug_cfg["color_jitter"]))
    if train and aug_cfg.get("horizontal_flip"):
        steps.append(v2.RandomHorizontalFlip())
    steps += [v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return v2.Compose(steps)

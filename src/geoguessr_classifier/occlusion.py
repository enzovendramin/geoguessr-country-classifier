"""Category occlusion (stage 9.3): hide one clue group of a photo and see what the model loses.

For every photo and every clue group (configs/clue_study.yaml) two versions are made, both at the
photo's full size, before the model's own preprocessing:
  group    all pixels of the group are painted with the fill colour (mean colour of the photos);
  control  the same number of pixels is painted, but outside the group, in randomly chosen square
           blocks of the centred square the StreetCLIP models see (side = the photo's shorter side).
Painting removes information and adds unnatural grey shapes whatever is under them; the control
measures that general cost, so the effect of the group is the accuracy of the control minus the
accuracy of the group version. The blocks depend only on (seed, photo id, group), so all models see
exactly the same versions.

Areas are measured in that centred square. The CNN sees its central 87.5%; painted pixels in the
outer band are invisible to it, for the group and for the control alike.
"""

import zlib

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def group_index(id2label: dict, groups: dict) -> tuple[list[str], np.ndarray]:
    """Group names (configured groups + "other") and the group index of each segmentation class."""
    names = list(groups) + ["other"]
    label_to_class = {label: int(k) for k, label in id2label.items()}
    of_class = np.full(len(id2label), len(groups), dtype=np.int64)
    for g, labels in enumerate(groups.values()):
        for label in labels:
            if label not in label_to_class:
                raise ValueError(f"class {label!r} is not a class of the segmentation model")
            of_class[label_to_class[label]] = g
    return names, of_class


def view_box(height: int, width: int, fraction: float = 1.0, multiple: int = 1) -> tuple[int, int, int]:
    """(top, left, side) of the centred square a model sees in a photo. The models resize the photo's
    shorter side (the height, except for the few portrait photos) and crop a centred square, so the
    square's side is `fraction` x the shorter side (1 for StreetCLIP, 0.875 for the CNN), rounded down
    to a multiple of `multiple`."""
    side = int(round(fraction * min(height, width))) // multiple * multiple
    return (height - side) // 2, (width - side) // 2, side


def control_mask(group_mask: np.ndarray, rng: np.random.Generator, block: int, outside_only: bool = True) -> np.ndarray:
    """Pixels in random blocks of the centred square, about as many as the group has inside that
    square (at most one block more). outside_only: only pixels outside the group (fewer if the rest
    of the square is smaller); otherwise whole blocks anywhere in the square, group included."""
    top, left, side = view_box(*group_mask.shape, multiple=block)
    square = group_mask[top:top + side, left:left + side]
    target = int(square.sum())
    control = np.zeros_like(group_mask)
    if target == 0 or side == 0:
        return control
    n = side // block
    outside = ~square if outside_only else np.ones_like(square)
    counts = outside.reshape(n, block, n, block).sum(axis=(1, 3)).ravel()  # outside pixels per block
    order = rng.permutation(n * n)
    chosen = order[:int(np.searchsorted(np.cumsum(counts[order]), target)) + 1]
    blocks = np.zeros(n * n, dtype=bool)
    blocks[chosen] = True
    in_blocks = np.repeat(np.repeat(blocks.reshape(n, n), block, axis=0), block, axis=1)
    control[top:top + side, left:left + side] = in_blocks & outside
    return control


def occlusion_masks(groups_map: np.ndarray, n_groups: int, image_id: str, seed: int, block: int,
                    outside_only: bool = True):
    """For each configured group (not "other"): (group mask, control mask), photo size."""
    masks = []
    for g in range(n_groups):
        group = groups_map == g
        rng = np.random.default_rng([seed, zlib.crc32(image_id.encode()), g])
        masks.append((group, control_mask(group, rng, block, outside_only)))
    return masks


def square_share(mask: np.ndarray) -> float:
    """Share of the centred square the StreetCLIP models see (view_box) covered by a mask."""
    top, left, side = view_box(*mask.shape)
    return float(mask[top:top + side, left:left + side].mean())


class OcclusionDataset(Dataset):
    """Each item: all versions of one photo as a (1 + 2 x groups) x 3 x crop x crop tensor (original,
    then group and control for each group), its class index and the areas of the painted masks."""

    def __init__(self, ids, labels, images_dir, masks_dir, transform, decode_height, of_class, n_groups: int,
                 fill_rgb, seed: int, block: int, outside_only: bool = True):
        self.ids, self.labels = ids, labels
        self.images_dir, self.masks_dir = images_dir, masks_dir
        self.transform, self.decode_height = transform, decode_height
        self.of_class, self.n_groups = of_class, n_groups
        self.fill = np.asarray(fill_rgb, dtype=np.uint8)
        self.seed, self.block, self.outside_only = seed, block, outside_only

    @staticmethod
    def conditions(group_names: list[str]) -> list[str]:
        return ["original"] + [f"{g}_{kind}" for g in group_names for kind in ("group", "control")]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        image_id = self.ids[i]
        with Image.open(self.images_dir / f"{image_id}.jpg") as image:
            if self.decode_height:  # JPEG draft decoding, as in data.ManifestDataset
                scale = self.decode_height / image.height
                image.draft("RGB", (round(image.width * scale), self.decode_height))
            photo = np.asarray(image.convert("RGB"))
        groups_map = self.of_class[np.asarray(Image.open(self.masks_dir / f"{image_id}.png"))]
        versions, areas = [self.transform(Image.fromarray(photo))], []
        for group, control in occlusion_masks(groups_map, self.n_groups, image_id, self.seed, self.block,
                                              self.outside_only):
            areas.append((square_share(group), square_share(control)))
            for mask in (group, control):
                if mask.shape != photo.shape[:2]:  # photo decoded at a smaller size (CNN)
                    mask = np.asarray(Image.fromarray(mask).resize(photo.shape[1::-1], Image.Resampling.NEAREST))
                painted = photo.copy()
                painted[mask] = self.fill
                versions.append(self.transform(Image.fromarray(painted)))
        return torch.stack(versions), self.labels[i], torch.tensor(areas, dtype=torch.float32)

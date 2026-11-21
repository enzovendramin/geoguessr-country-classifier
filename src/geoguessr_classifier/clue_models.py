"""The three models of the clue study (stage 9) behind one interface.

  cnn                CNN trained from scratch (stage 7 closing run: one-cycle, no dropout, 60 epochs)
  streetclip_frozen  frozen StreetCLIP + the linear classifier trained on P2
  streetclip_ft      StreetCLIP fine-tuned on P2 (stage 8, configuration C: last 4 blocks)

The two StreetCLIP models share the stage 8 code (StreetCLIPClassifier): the frozen one is the
fine-tuning model before training, with the linear classifier folded into its head, so both use
exactly the same preprocessing. Each model keeps its own preprocessing (resize, centred square crop,
normalisation); a test that changes the photo (flip, occlusion) is applied to the full photo before
it, as if the model saw a new photo.

Run folders are listed in configs/clue_study.yaml.
"""

from dataclasses import dataclass
from typing import Callable

import joblib
import torch
import yaml
from torch import nn
from torchvision.transforms import v2

from geoguessr_classifier.config import load_config, load_country_codes, project_path
from geoguessr_classifier.data import build_transforms
from geoguessr_classifier.encoders import preprocessing
from geoguessr_classifier.finetune import _run_block, build_streetclip_classifier
from geoguessr_classifier.gradcam import GradCAM, ViTGradCAM
from geoguessr_classifier.models import build_model

MODEL_NAMES = ("cnn", "streetclip_frozen", "streetclip_ft")


@dataclass
class ClueModel:
    name: str
    model: nn.Module                       # images -> class scores (logits)
    features: Callable                     # images -> embedding (input of the final linear layer)
    transform: v2.Compose                  # full PIL photo -> model input
    decode_height: int                     # JPEG draft decoding height (see data.ManifestDataset)
    batch_size: int
    view_fraction: float                   # side of the centred square the model sees / photo height

    @torch.no_grad()
    def logits(self, images: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=images.device.type, dtype=torch.float16, enabled=images.is_cuda):
            return self.model(images).float()

    @torch.no_grad()
    def embed(self, images: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=images.device.type, dtype=torch.float16, enabled=images.is_cuda):
            return self.features(images).float()


def _read_yaml(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_clue_model(name: str, device) -> ClueModel:
    run_dir = project_path(load_config("clue_study")["models"][name])
    n_classes = len(load_country_codes())

    if name == "cnn":
        cfg = _read_yaml(run_dir / "config.yaml")
        model = build_model(cfg["model"], n_classes).to(device)
        model.load_state_dict(torch.load(run_dir / "best_model.pt", map_location=device))
        model.eval()
        return ClueModel(name, model, lambda x: model.pool(model.features(x)).flatten(1),
                         build_transforms(cfg["image"], cfg["augmentation"], train=False),
                         cfg["image"]["resize_height"], batch_size=128,
                         view_fraction=cfg["image"]["crop_size"] / cfg["image"]["resize_height"])

    if name == "streetclip_frozen":
        model = build_streetclip_classifier(n_classes, unfreeze_blocks=0)
        model.init_head_from_probe(joblib.load(run_dir / "probe.joblib"))
    elif name == "streetclip_ft":
        cfg = _read_yaml(run_dir / "config.yaml")
        if (cfg["image"]["resize"], cfg["image"]["crop"]) != (336, 336):
            raise ValueError("expected the standard StreetCLIP preprocessing (resize 336, crop 336)")
        model = build_streetclip_classifier(n_classes, unfreeze_blocks=cfg["model"]["unfreeze_blocks"])
        model.load_trainable_state(torch.load(run_dir / "best_trainable.pt", map_location="cpu"))
    else:
        raise ValueError(f"unknown model: {name} (expected one of {MODEL_NAMES})")
    model = model.to(device).eval()
    transform, resize, crop = preprocessing("streetclip")  # resize 336 (bicubic), centred crop 336, CLIP normalisation
    return ClueModel(name, model, model.embed, transform, resize, batch_size=64, view_fraction=crop / resize)


class _ViTCamAdapter(nn.Module):
    """The two methods ViTGradCAM needs, for a StreetCLIPClassifier: the tokens entering the last
    transformer block, and the rest of the model from there (last block, layer norm, projection, head)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    @torch.no_grad()
    def tokens(self, images):
        m = self.model
        hidden = m.vision.pre_layrnorm(m.vision.embeddings(images))
        for layer in m.layers[:-1]:
            hidden = _run_block(layer, hidden)
        return hidden

    def head(self, tokens):
        m = self.model
        hidden = _run_block(m.layers[-1], tokens)
        return m.head(m.projection(m.vision.post_layernorm(hidden[:, 0])))


def build_gradcam(clue_model: ClueModel):
    """Grad-CAM of a clue model: callable on a batch -> (heatmaps B x h x w in [0, 1], logits).
    CNN: last convolutional block (14 x 14). StreetCLIP: patch tokens entering the last block (24 x 24)."""
    if clue_model.name == "cnn":
        return GradCAM(clue_model.model, clue_model.model.features[-1])
    return ViTGradCAM(_ViTCamAdapter(clue_model.model), grid=336 // 14)


def driving_sides() -> list[str]:
    """Driving side ("left"/"right") of each class, in the order of configs/countries.yaml."""
    return [c["drive_side"] for c in load_config("countries")["countries"]]

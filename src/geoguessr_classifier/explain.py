"""Load a trained model wrapped in the matching Grad-CAM, with its preprocessing.

Used by scripts/export_game_predictions.py (whole image sets) and by the web server
(single uploaded photos).
"""

import joblib
import torch

from geoguessr_classifier.data import build_transforms
from geoguessr_classifier.encoders import StreetCLIPWithProbe, load_streetclip, preprocessing
from geoguessr_classifier.gradcam import GradCAM, ViTGradCAM
from geoguessr_classifier.models import build_model


def load_explainer(cfg: dict, run_dir, n_classes: int, device) -> dict:
    """Return the model's Grad-CAM (callable on a batch: -> heatmaps, logits) and preprocessing.

    cfg is the run's config.yaml. Supported: CNNs trained by scripts/train.py and linear probes
    on StreetCLIP trained by scripts/train_linear_probe.py.
    """
    if cfg["model"] == "linear_probe_streetclip":
        clip, _ = load_streetclip(device)
        model = StreetCLIPWithProbe(clip, joblib.load(run_dir / "probe.joblib")).eval()
        transform, resize, crop = preprocessing("streetclip")
        return {"cam": ViTGradCAM(model, grid=crop // 14), "transform": transform,
                "decode_height": resize, "crop_fraction": crop / resize, "batch_size": 16,
                "heatmap": "Grad-CAM (ViT patches)"}
    model = build_model(cfg["model"], n_classes).to(device)
    model.load_state_dict(torch.load(run_dir / "best_model.pt", map_location=device))
    return {"cam": GradCAM(model, model.features[-1]),
            "transform": build_transforms(cfg["image"], cfg["augmentation"], train=False),
            "decode_height": cfg["image"]["resize_height"],
            "crop_fraction": cfg["image"]["crop_size"] / cfg["image"]["resize_height"],
            "batch_size": 64, "heatmap": "Grad-CAM"}

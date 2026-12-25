"""Qualitative figure for the report: where the tuned CNN and the fine-tuned StreetCLIP (C) look, on test photos.

Four categories, fixed before looking at any photo, one photo drawn at random (seed 0) in each, using the
test scores saved by scripts/evaluate_test.py:
  both right      the CNN and C both predict the true country;
  only StreetCLIP right    C right, the CNN wrong;
  ES -> PT        a Spanish photo that C predicts as Portugal (the most frequent confusion);
  both wrong      the CNN and C both wrong.
For each photo: the square each model sees, with the Grad-CAM heatmap of its predicted country (the CNN's
last convolutional block; StreetCLIP's patch tokens entering its last block, as in stage 9).

Output: outputs/runs/<date>_qualitative_examples/examples.png (and examples.json: the photos and predictions).

Usage:  python scripts/qualitative_examples.py
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from geoguessr_classifier.clue_models import build_gradcam, load_clue_model
from geoguessr_classifier.config import load_config, load_country_codes, new_run_dir, project_path
from geoguessr_classifier.occlusion import view_box

RUN = "outputs/runs/2026-12-22_final_evaluation_test"
SEED = 0


def heatmaps(name: str, ids: list[str], images_dir, device):
    clue = load_clue_model(name, device)
    cam = build_gradcam(clue)
    out = []
    for image_id in ids:
        with Image.open(images_dir / f"{image_id}.jpg") as image:
            photo = image.convert("RGB")
        heat, logits = cam(clue.transform(photo)[None].to(device))
        probs = logits.float().softmax(1)[0].cpu().numpy()
        out.append((heat[0].float().cpu(), int(probs.argmax()), float(probs.max()), clue.view_fraction))
    del clue, cam
    torch.cuda.empty_cache()
    return out


def overlay(photo: Image.Image, heat: torch.Tensor, fraction: float, size: int = 336) -> np.ndarray:
    top, left, side = view_box(photo.height, photo.width, fraction)
    square = np.asarray(photo.crop((left, top, left + side, top + side)).resize((size, size)), dtype=np.float32) / 255
    heat = F.interpolate(heat[None, None], size=(size, size), mode="bilinear", align_corners=False)[0, 0].numpy()
    colour = plt.get_cmap("jet")(heat)[..., :3]
    alpha = 0.55 * heat[..., None]
    return square * (1 - alpha) + colour * alpha


def main() -> None:
    codes = load_country_codes()
    images_dir = project_path(load_config("data")["paths"]["images_dir"])
    cnn = np.load(project_path(RUN) / "logits_cnn_final.npz")
    ft = np.load(project_path(RUN) / "logits_streetclip_ft.npz")
    ids, labels = cnn["ids"], cnn["labels"]
    assert (ids == ft["ids"]).all()
    p_cnn, p_ft = cnn["logits"].argmax(1), ft["logits"].argmax(1)
    es, pt = codes.index("ES"), codes.index("PT")
    categories = {
        "both right": (p_cnn == labels) & (p_ft == labels),
        "only StreetCLIP right": (p_cnn != labels) & (p_ft == labels),
        "ES \u2192 PT": (labels == es) & (p_ft == pt),
        "both wrong": (p_cnn != labels) & (p_ft != labels),
    }
    rng = np.random.default_rng(SEED)
    chosen = {name: str(ids[rng.choice(np.flatnonzero(mask))]) for name, mask in categories.items()}

    device = torch.device("cuda")
    maps = {"cnn": heatmaps("cnn", list(chosen.values()), images_dir, device),
            "streetclip_ft": heatmaps("streetclip_ft", list(chosen.values()), images_dir, device)}

    run_dir = new_run_dir("qualitative_examples")
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.3))
    records = []
    for k, (category, image_id) in enumerate(chosen.items()):
        with Image.open(images_dir / f"{image_id}.jpg") as image:
            photo = image.convert("RGB")
        true = codes[int(labels[list(ids).index(image_id)])]
        record = {"category": category, "id": image_id, "true": true}
        for row, (key, label) in enumerate((("cnn", "tuned CNN"), ("streetclip_ft", "fine-tuned StreetCLIP"))):
            heat, pred, prob, fraction = maps[key][k]
            ax = axes[row, k]
            ax.imshow(overlay(photo, heat, fraction))
            ax.set_xticks([]), ax.set_yticks([])
            colour = "#1a7f37" if codes[pred] == true else "#c62828"
            ax.set_title(f"{label}: {codes[pred]} ({prob:.0%})", fontsize=12, color=colour)
            if row == 0:
                ax.annotate(f"{category}, true {true}", xy=(0.5, 1.13), xycoords="axes fraction", ha="center",
                            va="bottom", fontsize=12.5, fontweight="bold")
            record[key] = {"predicted": codes[pred], "probability": round(prob, 3)}
        records.append(record)
    fig.tight_layout(h_pad=2.4)
    fig.subplots_adjust(top=0.88)
    fig.savefig(run_dir / "examples.png", dpi=110)
    json.dump(records, open(run_dir / "examples.json", "w"), indent=2)
    print(json.dumps(records, indent=1))
    print(f"Results in {run_dir}")


if __name__ == "__main__":
    main()

"""Stage 5c: StreetCLIP zero-shot, i.e. country classification without any training on our data.

CLIP models put images and texts in the same embedding space. Each country name is turned into
a text embedding; an image is assigned to the country whose text embedding is the most similar
(cosine similarity) to the image embedding. Labels are the plain country names, as in the model
card. Uses the image embeddings saved by extract_embeddings.py --encoder streetclip.

Outputs in outputs/runs/<date>_zero_shot_streetclip/:
  config.yaml, metrics_val.json, per_country_val.csv, confusion_matrix_val.png

Usage:  python scripts/zero_shot_streetclip.py
"""

import json
from datetime import date

import numpy as np
import torch
import yaml

from geoguessr_classifier.config import load_config, load_country_codes, project_path
from geoguessr_classifier.encoders import load_streetclip
from geoguessr_classifier.metrics import compute_metrics, per_country_accuracy, plot_confusion_matrix


def main() -> None:
    countries = load_country_codes()
    names = [c["name"] for c in load_config("countries")["countries"]]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = load_streetclip(device)

    with torch.no_grad():
        tokens = tokenizer(names, padding=True, return_tensors="pt").to(device)
        text = model.get_text_features(**tokens).float()
        text = text / text.norm(dim=1, keepdim=True)
        scale = float(model.logit_scale.exp())

    data = np.load(project_path("outputs/embeddings/streetclip/val.npz"))
    image = torch.from_numpy(data["features"].astype(np.float32)).to(device)
    image = image / image.norm(dim=1, keepdim=True)
    logits = (scale * image @ text.T).cpu().numpy()
    labels = data["labels"]

    run_dir = project_path("outputs/runs") / f"{date.today().isoformat()}_zero_shot_streetclip"
    run_dir.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump({"model": "zero_shot_streetclip", "labels": names, "train_images": 0,
                    "val_images": int(len(labels)), "similarity": "cosine x CLIP logit scale"},
                   open(run_dir / "config.yaml", "w", encoding="utf-8"), sort_keys=False)
    metrics = {**compute_metrics(logits, labels), "chance_accuracy": 1 / len(countries)}
    json.dump(metrics, open(run_dir / "metrics_val.json", "w"), indent=2)
    per_country = per_country_accuracy(logits, labels, countries)
    per_country.to_csv(run_dir / "per_country_val.csv", index=False)
    plot_confusion_matrix(logits, labels, countries, run_dir / "confusion_matrix_val.png",
                          "StreetCLIP zero-shot — validation")

    print(f"Zero-shot StreetCLIP: val accuracy {metrics['accuracy']:.3f} | top-3 {metrics['top3_accuracy']:.3f} "
          f"| macro-F1 {metrics['macro_f1']:.3f}")
    print(per_country.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"Results in {run_dir}")


if __name__ == "__main__":
    main()

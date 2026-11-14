"""Pre-compute everything the web game shows for one model: probabilities and heatmaps.

For every image of the game set (validation during development, test at the very end):
  * the 16 country probabilities;
  * the Grad-CAM heatmap of the predicted country, stored at its native resolution as uint8
    (14 x 14 for the baseline CNN, 24 x 24 patches for StreetCLIP); the web server colours and
    upsamples it on request.

Supported runs: CNNs trained by scripts/train.py and linear probes on StreetCLIP trained by
scripts/train_linear_probe.py.

Outputs in outputs/game/<split>/:
  images.json                 id, country, latitude, longitude, place name (shared by all models)
  <model_key>/predictions.json  countries, ids and probabilities (same order as images.json)
  <model_key>/heatmaps.npy      uint8 array (n_images x h x w)
and outputs/game/models.json, the list of models available in the game.

Usage:
  python scripts/export_game_predictions.py --run outputs/runs/2026-11-14_baseline_cnn_p1 \
      --key baseline_cnn --name "Baseline CNN (from scratch)"
  python scripts/export_game_predictions.py --run outputs/runs/2026-11-14_probe_streetclip_p1 \
      --key streetclip_probe --name "StreetCLIP + linear probe"
"""

import argparse
import json

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from geoguessr_classifier.config import load_config, load_country_codes, project_path
from geoguessr_classifier.data import ManifestDataset, build_transforms
from geoguessr_classifier.encoders import StreetCLIPWithProbe, load_streetclip, preprocessing
from geoguessr_classifier.gradcam import GradCAM, ViTGradCAM
from geoguessr_classifier.models import build_model


def load_explainer(cfg: dict, run_dir, n_classes: int, device) -> dict:
    """Model wrapped in the right Grad-CAM, plus its preprocessing."""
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


def place_name(row) -> str:
    """'City, Region' from the manifest, skipping empty or repeated parts."""
    parts = [p for p in (row["city"], row["region"]) if p]
    return ", ".join(dict.fromkeys(parts))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="training run folder")
    parser.add_argument("--key", required=True, help="short identifier, e.g. baseline_cnn")
    parser.add_argument("--name", required=True, help="name shown in the game")
    parser.add_argument("--split", default="val", choices=["val", "test"],
                        help="val during development; test only for the final evaluation")
    args = parser.parse_args()

    run_dir = project_path(args.run)
    cfg = yaml.safe_load(open(run_dir / "config.yaml", encoding="utf-8"))
    metrics = json.load(open(run_dir / "metrics_val.json"))
    data_cfg = load_config("data")
    countries = load_country_codes()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = project_path("outputs/game") / args.split
    model_dir = out_dir / args.key
    model_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = project_path(data_cfg["paths"]["manifests_dir"]) / f"{args.split}.csv"
    manifest = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
    images = [{"id": r["id"], "country": r["country"], "latitude": float(r["latitude"]),
               "longitude": float(r["longitude"]), "place": place_name(r)} for _, r in manifest.iterrows()]
    json.dump(images, open(out_dir / "images.json", "w", encoding="utf-8"), ensure_ascii=False)

    explainer = load_explainer(cfg, run_dir, len(countries), device)
    dataset = ManifestDataset(manifest_path, project_path(data_cfg["paths"]["images_dir"]), countries,
                              explainer["transform"], explainer["decode_height"])

    all_probs, all_maps = [], []
    loader = DataLoader(dataset, batch_size=explainer["batch_size"], num_workers=2)
    for batch, _ in tqdm(loader, desc=f"{args.key} on {args.split}", mininterval=10):
        heatmaps, logits = explainer["cam"](batch.to(device))
        all_probs.append(logits.softmax(dim=1).cpu().numpy())
        all_maps.append((heatmaps.cpu().numpy() * 255).round().astype(np.uint8))
    probs = np.concatenate(all_probs)
    np.save(model_dir / "heatmaps.npy", np.concatenate(all_maps))
    json.dump({"countries": countries, "ids": manifest["id"].tolist(),
               "probabilities": np.round(probs, 4).tolist()}, open(model_dir / "predictions.json", "w"))

    # Register the model for the game.
    registry_path = project_path("outputs/game/models.json")
    registry = json.load(open(registry_path, encoding="utf-8")) if registry_path.exists() else []
    previous = next((m for m in registry if m["key"] == args.key), {})
    registry = [m for m in registry if m["key"] != args.key]
    registry.append({"key": args.key, "name": args.name, "run": run_dir.name,
                     "val_accuracy": round(metrics["accuracy"], 4), "heatmap": explainer["heatmap"],
                     # The model sees a centered square covering this fraction of the image height.
                     "crop_fraction": explainer["crop_fraction"],
                     "splits": sorted(set(previous.get("splits", [])) | {args.split})})
    json.dump(registry, open(registry_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    accuracy = (probs.argmax(1) == np.array(dataset.labels)).mean()
    print(f"Exported {len(images):,} images for '{args.key}' on {args.split} "
          f"(accuracy check: {accuracy:.3f}) -> {model_dir}")


if __name__ == "__main__":
    main()

"""Stage 5a: pass images once through a frozen pretrained encoder and save their embeddings.

Output: outputs/embeddings/<encoder>/<manifest>.npz with
  ids (image ids), labels (class index, order of configs/countries.yaml), features (float16).

Usage:  python scripts/extract_embeddings.py --encoder efficientnet_b0 --manifests train_p1 val
        python scripts/extract_embeddings.py --encoder streetclip --manifests train_p1 val
"""

import argparse
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from geoguessr_classifier.config import load_config, load_country_codes, project_path
from geoguessr_classifier.data import ManifestDataset
from geoguessr_classifier.encoders import build_encoder


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", required=True, choices=["efficientnet_b0", "streetclip"])
    parser.add_argument("--manifests", nargs="+", required=True, help="e.g. train_p1 val")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    data_cfg = load_config("data")
    countries = load_country_codes()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = build_encoder(args.encoder, device)
    out_dir = project_path("outputs/embeddings") / args.encoder
    out_dir.mkdir(parents=True, exist_ok=True)

    for name in args.manifests:
        dataset = ManifestDataset(project_path(data_cfg["paths"]["manifests_dir"]) / f"{name}.csv",
                                  project_path(data_cfg["paths"]["images_dir"]), countries,
                                  encoder.transform, decode_height=encoder.resize)
        loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers, pin_memory=True)
        features, start = [], time.time()
        for images, _ in tqdm(loader, desc=f"{args.encoder} {name}", mininterval=10):
            images = images.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                features.append(encoder.embed(images).cpu().numpy().astype(np.float16))
        features = np.concatenate(features)
        np.savez(out_dir / f"{name}.npz", ids=np.array(dataset.ids), labels=np.array(dataset.labels), features=features)
        elapsed = time.time() - start
        print(f"{name}: {features.shape[0]:,} images x {features.shape[1]} numbers in {elapsed / 60:.1f} min "
              f"({features.shape[0] / elapsed:.0f} images/s) -> {out_dir / (name + '.npz')}", flush=True)


if __name__ == "__main__":
    main()

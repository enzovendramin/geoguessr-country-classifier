"""Final evaluation (protocol fixed 2026-12-22, PROJECT.md section 2): the six pre-declared models on the
test set, evaluated once, with no change to any model afterwards.

  cnn_v0                CNN from scratch, stage 4 baseline (P1, 30 epochs)
  cnn_final             CNN from scratch, stage 7 closing run (one-cycle, no dropout, 60 epochs)
  efficientnet_linear   frozen EfficientNet-B0 (ImageNet) + linear classifier (P1)
  streetclip_zero_shot  StreetCLIP zero-shot (country names, no training on our data)
  streetclip_frozen     frozen StreetCLIP + linear classifier (P2)
  streetclip_ft         StreetCLIP fine-tuned on P2, configuration C (main model, declared before the test)

Every model keeps its own preprocessing and the exact inference path of its stage: the CNNs and the two
StreetCLIP classifiers as in stage 9 (configs/clue_study.yaml), EfficientNet and zero-shot through the
stage 5 embeddings (float16), then the saved linear classifier or the country-name text embeddings.

Metrics per model: accuracy with its 95% Wilson interval, top-3 accuracy, macro-F1, per-country accuracy,
the difference to the recorded validation accuracy; confusion matrix of the main model; paired comparisons
on the same photos (photos fixed and broken, exact binomial test on the photos where the two differ).

Check first on validation: `--manifest val` must reproduce the recorded validation accuracies.
The test run refuses to start if a test evaluation already exists (the test set is used once).

Outputs in outputs/runs/<date>_final_evaluation_<manifest>/:
  logits_<model>.npz, summary.csv, per_country.csv, pairs.csv, summary.json,
  confusion_matrix_streetclip_ft.png

Usage:  python scripts/evaluate_test.py --manifest val
        python scripts/evaluate_test.py --manifest test
"""

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import binomtest
from statsmodels.stats.proportion import proportion_confint
from torch.utils.data import DataLoader
from tqdm import tqdm

from geoguessr_classifier.clue_models import load_clue_model
from geoguessr_classifier.config import load_config, load_country_codes, new_run_dir, project_path
from geoguessr_classifier.data import ManifestDataset, build_transforms
from geoguessr_classifier.encoders import build_encoder, load_streetclip, preprocessing
from geoguessr_classifier.metrics import compute_metrics, plot_confusion_matrix
from geoguessr_classifier.models import build_model

MODELS = {  # key -> (name in the tables, run folder holding the recorded validation metrics)
    "cnn_v0": ("CNN from scratch, baseline V0", "outputs/runs/2026-11-14_baseline_cnn_p1"),
    "cnn_final": ("CNN from scratch, final", "outputs/runs/2026-11-21_cnn_combined_60ep"),
    "efficientnet_linear": ("Frozen EfficientNet-B0 + linear", "outputs/runs/2026-11-14_probe_efficientnet_b0_p1"),
    "streetclip_zero_shot": ("StreetCLIP zero-shot", "outputs/runs/2026-11-14_zero_shot_streetclip"),
    "streetclip_frozen": ("Frozen StreetCLIP + linear (P2)", "outputs/runs/2026-11-21_probe_streetclip_p2_for_ft"),
    "streetclip_ft": ("Fine-tuned StreetCLIP (C)", "outputs/runs/2026-11-21_ft_p2_b4_lr3e-5"),
}
MAIN = "streetclip_ft"
PAIRS = [("streetclip_ft", "streetclip_frozen"), ("streetclip_frozen", "streetclip_zero_shot"),
         ("streetclip_zero_shot", "efficientnet_linear"), ("cnn_final", "cnn_v0")]


def run_images(dataset_args, transform, decode_height, forward, batch_size, workers, desc):
    """Apply forward (a batch of images on the GPU -> numpy array) to every photo of the manifest."""
    manifest_csv, images_dir, countries = dataset_args
    dataset = ManifestDataset(manifest_csv, images_dir, countries, transform, decode_height=decode_height)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=workers, pin_memory=True)
    outputs = [forward(images.cuda(non_blocking=True)) for images, _ in tqdm(loader, desc=desc, mininterval=20)]
    return np.array(dataset.ids), np.array(dataset.labels), np.concatenate(outputs)


@torch.no_grad()
def model_logits(key, dataset_args, workers):
    device = torch.device("cuda")
    amp = dict(device_type="cuda", dtype=torch.float16)

    if key in ("cnn_final", "streetclip_frozen", "streetclip_ft"):  # stage 9 loaders
        clue = load_clue_model({"cnn_final": "cnn"}.get(key, key), device)
        return run_images(dataset_args, clue.transform, clue.decode_height,
                          lambda x: clue.logits(x).cpu().numpy(), clue.batch_size, workers, key)

    if key == "cnn_v0":  # same loading as the stage 9 CNN, from the stage 4 run folder
        run_dir = project_path(MODELS[key][1])
        cfg = yaml.safe_load(open(run_dir / "config.yaml", encoding="utf-8"))
        model = build_model(cfg["model"], len(dataset_args[2])).to(device)
        model.load_state_dict(torch.load(run_dir / "best_model.pt", map_location=device))
        model.eval()

        def forward(x):
            with torch.autocast(**amp):
                return model(x).float().cpu().numpy()
        return run_images(dataset_args, build_transforms(cfg["image"], cfg["augmentation"], train=False),
                          cfg["image"]["resize_height"], forward, 128, workers, key)

    if key == "efficientnet_linear":  # stage 5: float16 embedding, then the saved linear classifier
        encoder = build_encoder("efficientnet_b0", device)
        probe = joblib.load(project_path(MODELS[key][1]) / "probe.joblib")

        def forward(x):
            with torch.autocast(**amp):
                return encoder.embed(x).cpu().numpy().astype(np.float16)
        ids, labels, features = run_images(dataset_args, encoder.transform, encoder.resize, forward, 64, workers, key)
        return ids, labels, probe.decision_function(features.astype(np.float32))

    if key == "streetclip_zero_shot":  # stage 5: float16 image embedding vs country-name text embeddings
        model, tokenizer = load_streetclip(device)
        names = [c["name"] for c in load_config("countries")["countries"]]
        tokens = tokenizer(names, padding=True, return_tensors="pt").to(device)
        text = model.get_text_features(**tokens).float()
        text = text / text.norm(dim=1, keepdim=True)
        scale = float(model.logit_scale.exp())
        transform, resize, _ = preprocessing("streetclip")

        def forward(x):
            with torch.autocast(**amp):
                return model.get_image_features(pixel_values=x).float().cpu().numpy().astype(np.float16)
        ids, labels, features = run_images(dataset_args, transform, resize, forward, 64, workers, key)
        image = torch.from_numpy(features.astype(np.float32)).to(device)
        image = image / image.norm(dim=1, keepdim=True)
        return ids, labels, (scale * image @ text.T).cpu().numpy()

    raise ValueError(key)


def wilson(correct: int, n: int):
    return proportion_confint(correct, n, alpha=0.05, method="wilson")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, choices=["val", "test"])
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS),
                        help="subset, for the validation check only")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    if args.manifest == "test":
        done = list(project_path("outputs/runs").glob("*_final_evaluation_test*"))
        if done:
            raise SystemExit(f"The test set was already evaluated ({done[0].name}); it is used only once.")
        if args.models != list(MODELS):
            raise SystemExit("The test evaluation runs all six pre-declared models at once.")

    data_cfg = load_config("data")
    countries = load_country_codes()
    dataset_args = (project_path(data_cfg["paths"]["manifests_dir"]) / f"{args.manifest}.csv",
                    project_path(data_cfg["paths"]["images_dir"]), countries)
    run_dir = new_run_dir(f"final_evaluation_{args.manifest}")
    print(f"Run: {run_dir.name} | {args.manifest} | models: {', '.join(args.models)}", flush=True)

    predictions, rows, labels_ref, ids_ref = {}, [], None, None
    for key in args.models:
        start = time.time()
        ids, labels, logits = model_logits(key, dataset_args, args.workers)
        torch.cuda.empty_cache()
        if ids_ref is None:
            ids_ref, labels_ref = ids, labels
        assert (ids == ids_ref).all() and (labels == labels_ref).all(), key
        np.savez(run_dir / f"logits_{key}.npz", ids=ids, labels=labels, logits=logits.astype(np.float32))
        predictions[key] = logits.argmax(1)
        metrics = compute_metrics(logits, labels)
        correct = int((predictions[key] == labels).sum())
        low, high = wilson(correct, len(labels))
        recorded = json.load(open(project_path(MODELS[key][1]) / "metrics_val.json"))["accuracy"]
        rows.append({"model": key, "name": MODELS[key][0], **metrics, "ci95_low": low, "ci95_high": high,
                     "correct": correct, "images": len(labels), "val_accuracy_recorded": recorded,
                     "difference_to_val": metrics["accuracy"] - recorded, "minutes": (time.time() - start) / 60})
        print(f"{key}: accuracy {metrics['accuracy']:.4f} [{low:.4f}, {high:.4f}] | top-3 {metrics['top3_accuracy']:.4f} "
              f"| macro-F1 {metrics['macro_f1']:.4f} | recorded validation {recorded:.4f} "
              f"({(metrics['accuracy'] - recorded) * len(labels):+.0f} photos) | {(time.time() - start) / 60:.1f} min",
              flush=True)

    summary = pd.DataFrame(rows)
    summary.to_csv(run_dir / "summary.csv", index=False)
    per_country = pd.DataFrame({key: [(predictions[key][labels_ref == k] == k).mean() for k in range(len(countries))]
                                for key in predictions}, index=countries)
    per_country.round(4).to_csv(run_dir / "per_country.csv", index_label="country")

    pairs = []
    for a, b in PAIRS:
        if a in predictions and b in predictions:
            right_a, right_b = predictions[a] == labels_ref, predictions[b] == labels_ref
            fixed, broken = int((right_a & ~right_b).sum()), int((~right_a & right_b).sum())
            pairs.append({"model": a, "reference": b, "difference": right_a.mean() - right_b.mean(),
                          "fixed": fixed, "broken": broken,
                          "binomial_p": binomtest(fixed, fixed + broken).pvalue if fixed + broken else 1.0})
    pd.DataFrame(pairs).to_csv(run_dir / "pairs.csv", index=False)

    if MAIN in predictions:
        logits_main = np.load(run_dir / f"logits_{MAIN}.npz")["logits"]
        plot_confusion_matrix(logits_main, labels_ref, countries, run_dir / f"confusion_matrix_{MAIN}.png",
                              f"{MODELS[MAIN][0]} — {args.manifest}")
    json.dump({"manifest": args.manifest, "images": int(len(labels_ref)), "main_model": MAIN,
               "models": {k: MODELS[k][0] for k in args.models}, "protocol": "PROJECT.md section 2, 2026-12-22",
               "results": summary.set_index("model")[["accuracy", "ci95_low", "ci95_high", "top3_accuracy",
                                                       "macro_f1"]].to_dict(orient="index"),
               "pairs": pairs},
              open(run_dir / "summary.json", "w"), indent=2, default=float)

    pd.set_option("display.width", 200)
    print("\n" + summary[["model", "accuracy", "ci95_low", "ci95_high", "top3_accuracy", "macro_f1",
                          "val_accuracy_recorded", "difference_to_val"]].round(4).to_string(index=False))
    if pairs:
        print("\n" + pd.DataFrame(pairs).round(4).to_string(index=False))
    print("\nPer country:\n" + (per_country * 100).round(1).to_string())
    print(f"\nResults in {run_dir}", flush=True)


if __name__ == "__main__":
    main()

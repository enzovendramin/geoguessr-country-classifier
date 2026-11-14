"""Train a country classifier and evaluate it on the validation set (never on the test set).

Each epoch: one pass over the training images, then a full evaluation on the validation set.
The weights of the epoch with the best validation accuracy are kept.

Outputs in outputs/runs/<date>_<run name>/:
  config.yaml, history.csv, learning_curves.png, metrics_val.json, per_country_val.csv,
  confusion_matrix_val.png, best_model.pt

Usage:
  python scripts/train.py --train train_p0 --name baseline_cnn_p0
  python scripts/train.py --train train_p1 --name baseline_cnn_p1 --config configs/baseline_cnn.yaml
"""

import argparse
import json
import random
import time
from datetime import date

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from geoguessr_classifier.config import load_config, load_country_codes, project_path
from geoguessr_classifier.data import ManifestDataset, build_transforms
from geoguessr_classifier.metrics import compute_metrics, per_country_accuracy, plot_confusion_matrix, plot_history
from geoguessr_classifier.models import build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def new_run_dir(name: str):
    base = project_path("outputs/runs")
    run_dir, k = base / f"{date.today().isoformat()}_{name}", 2
    while run_dir.exists():
        run_dir, k = base / f"{date.today().isoformat()}_{name}_{k}", k + 1
    run_dir.mkdir(parents=True)
    return run_dir


def train_one_epoch(model, loader, optimizer, scheduler, scaler, loss_fn, device, use_amp):
    model.train()
    total_loss, correct, seen = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(images)
            loss = loss_fn(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        total_loss += loss.item() * len(labels)
        correct += (logits.argmax(1) == labels).sum().item()
        seen += len(labels)
    return total_loss / seen, correct / seen


@torch.no_grad()
def predict(model, loader, device, use_amp):
    """Return (logits, labels) for every image of the loader, as numpy arrays."""
    model.eval()
    all_logits, all_labels = [], []
    for images, labels in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(images.to(device, non_blocking=True))
        all_logits.append(logits.float().cpu())
        all_labels.append(labels)
    return torch.cat(all_logits).numpy(), torch.cat(all_labels).numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True, help="training manifest name, e.g. train_p0")
    parser.add_argument("--name", required=True, help="run name, e.g. baseline_cnn_p0")
    parser.add_argument("--config", default="configs/baseline_cnn.yaml")
    parser.add_argument("--epochs", type=int, help="override the number of epochs")
    parser.add_argument("--workers", type=int, help="override the number of data loading processes")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(project_path(args.config), encoding="utf-8"))
    if args.epochs:
        cfg["training"]["epochs"] = args.epochs
    if args.workers is not None:
        cfg["training"]["num_workers"] = args.workers
    data_cfg = load_config("data")
    countries = load_country_codes()
    tcfg = cfg["training"]
    set_seed(cfg["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = tcfg["mixed_precision"] and device.type == "cuda"
    mdir = project_path(data_cfg["paths"]["manifests_dir"])
    images_dir = project_path(data_cfg["paths"]["images_dir"])

    decode_height = cfg["image"]["resize_height"]
    train_set = ManifestDataset(mdir / f"{args.train}.csv", images_dir, countries,
                                build_transforms(cfg["image"], cfg["augmentation"], train=True), decode_height)
    val_set = ManifestDataset(mdir / "val.csv", images_dir, countries,
                              build_transforms(cfg["image"], cfg["augmentation"], train=False), decode_height)
    loader_args = dict(batch_size=tcfg["batch_size"], num_workers=tcfg["num_workers"],
                       pin_memory=True, persistent_workers=True)
    train_loader = DataLoader(train_set, shuffle=True, drop_last=True, **loader_args)
    val_loader = DataLoader(val_set, shuffle=False, **loader_args)

    model = build_model(cfg["model"], len(countries)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg["learning_rate"], weight_decay=tcfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tcfg["epochs"] * len(train_loader))
    scaler = torch.amp.GradScaler(enabled=use_amp)
    loss_fn = nn.CrossEntropyLoss()

    run_dir = new_run_dir(args.name)
    run_info = {**cfg, "train_manifest": args.train, "train_images": len(train_set),
                "val_images": len(val_set), "parameters": n_params, "device": str(device),
                "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None}
    yaml.safe_dump(run_info, open(run_dir / "config.yaml", "w", encoding="utf-8"), sort_keys=False)
    print(f"Run: {run_dir.name} | train {len(train_set):,} images | val {len(val_set):,} | "
          f"{n_params / 1e6:.2f} M parameters | {device}")

    history, best_acc, start = [], -1.0, time.time()
    for epoch in range(1, tcfg["epochs"] + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, scheduler, scaler,
                                                loss_fn, device, use_amp)
        val_logits, val_labels = predict(model, val_loader, device, use_amp)
        val_loss = float(loss_fn(torch.from_numpy(val_logits), torch.from_numpy(val_labels)))
        val = compute_metrics(val_logits, val_labels)
        history.append({"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_acc,
                        "val_loss": val_loss, "val_accuracy": val["accuracy"],
                        "val_top3_accuracy": val["top3_accuracy"], "val_macro_f1": val["macro_f1"],
                        "seconds": time.time() - t0})
        is_best = val["accuracy"] > best_acc
        if is_best:
            best_acc = val["accuracy"]
            torch.save(model.state_dict(), run_dir / "best_model.pt")
        print(f"epoch {epoch:>2}/{tcfg['epochs']} | train loss {train_loss:.3f} acc {train_acc:.3f} | "
              f"val loss {val_loss:.3f} acc {val['accuracy']:.3f} top3 {val['top3_accuracy']:.3f} "
              f"F1 {val['macro_f1']:.3f} | {time.time() - t0:.0f}s{'  *best*' if is_best else ''}", flush=True)

    history = pd.DataFrame(history)
    history.to_csv(run_dir / "history.csv", index=False)
    plot_history(history, run_dir / "learning_curves.png")

    # Final evaluation of the best epoch on the validation set.
    model.load_state_dict(torch.load(run_dir / "best_model.pt", map_location=device))
    val_logits, val_labels = predict(model, val_loader, device, use_amp)
    best_epoch = int(history.loc[history["val_accuracy"].idxmax(), "epoch"])
    metrics = {**compute_metrics(val_logits, val_labels), "best_epoch": best_epoch,
               "chance_accuracy": 1 / len(countries), "total_minutes": (time.time() - start) / 60}
    json.dump(metrics, open(run_dir / "metrics_val.json", "w"), indent=2)
    per_country = per_country_accuracy(val_logits, val_labels, countries)
    per_country.to_csv(run_dir / "per_country_val.csv", index=False)
    plot_confusion_matrix(val_logits, val_labels, countries, run_dir / "confusion_matrix_val.png",
                          f"{args.name} — validation (best epoch {best_epoch})")

    print(f"\nBest epoch {best_epoch}: val accuracy {metrics['accuracy']:.3f} | top-3 {metrics['top3_accuracy']:.3f} "
          f"| macro-F1 {metrics['macro_f1']:.3f} | chance {metrics['chance_accuracy']:.3f}")
    print(per_country.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"Total time {metrics['total_minutes']:.1f} min | results in {run_dir}")


if __name__ == "__main__":
    main()

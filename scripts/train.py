"""Train a country classifier and evaluate it on the validation set (never on the test set).

Each epoch: one pass over the training images, then a full evaluation on the validation set.
The weights of the epoch with the best validation accuracy are kept.

Outputs in outputs/runs/<date>_<run name>/:
  config.yaml (the configuration actually used, all options spelled out), history.csv (written
  after every epoch), learning_curves.png, metrics_val.json, per_country_val.csv,
  confusion_matrix_val.png, val_logits.npz (scores of the best epoch), best_model.pt
  With --prior-correction, metrics_val.json also holds the prior-corrected metrics and
  per_country_val_prior_corrected.csv is written.

Configuration: a YAML file (default configs/baseline_cnn.yaml). Single options can be changed
from the command line with --set section.option=value (used by the stage 7 ablations); unknown
options are rejected, so config.yaml always describes the run that was actually executed.

Usage:
  python scripts/train.py --train train_p0 --name baseline_cnn_p0
  python scripts/train.py --train train_b_s43 --name cnn_b_s43 --seed 43 --prior-correction
  python scripts/train.py --train train_p1 --name ablation_no_batchnorm --set model.batchnorm=false
"""

import argparse
import json
import random
import time

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from geoguessr_classifier.config import load_config, load_country_codes, new_run_dir, project_path
from geoguessr_classifier.data import ManifestDataset, build_transforms
from geoguessr_classifier.metrics import (compute_metrics, per_country_accuracy, plot_confusion_matrix,
                                          plot_history, prior_correct, train_prior)
from geoguessr_classifier.models import build_model, model_options

# Allowed options per config section ("model" is checked by models.model_options).
ALLOWED_OPTIONS = {
    "image": {"resize_height", "crop_size"},
    "augmentation": {"random_crop", "color_jitter", "horizontal_flip"},
    "training": {"epochs", "batch_size", "learning_rate", "weight_decay", "scheduler",
                 "mixed_precision", "num_workers"},
}
TOP_LEVEL = {"model", "seed", "select_best_by"} | set(ALLOWED_OPTIONS)
SCHEDULERS = {"cosine", "constant", "one_cycle"}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def apply_override(cfg: dict, assignment: str) -> None:
    """Apply one --set option, e.g. 'training.learning_rate=0.003' or 'model.channels=[32,64,128]'."""
    if "=" not in assignment:
        raise ValueError(f"--set expects section.option=value, got {assignment!r}")
    key, value = assignment.split("=", 1)
    *sections, option = key.split(".")
    node = cfg
    for section in sections:
        node = node.setdefault(section, {})
    node[option] = yaml.safe_load(value)  # "0.003" -> float, "false" -> bool, "[32,64]" -> list


def validate_config(cfg: dict) -> dict:
    """Reject unknown options, fill defaults, and return the full configuration."""
    unknown = set(cfg) - TOP_LEVEL
    if unknown:
        raise ValueError(f"unknown config sections: {sorted(unknown)}")
    for section, allowed in ALLOWED_OPTIONS.items():
        unknown = set(cfg.get(section, {})) - allowed
        if unknown:
            raise ValueError(f"unknown options in '{section}': {sorted(unknown)}")
    cfg["model"] = model_options(cfg["model"])
    cfg["training"].setdefault("scheduler", "cosine")
    if cfg["training"]["scheduler"] not in SCHEDULERS:
        raise ValueError(f"scheduler must be one of {sorted(SCHEDULERS)}")
    if cfg.get("select_best_by", "val_accuracy") != "val_accuracy":
        raise ValueError("only select_best_by: val_accuracy is supported")
    return cfg


def build_scheduler(name: str, optimizer, total_steps: int, max_lr: float):
    """Learning-rate schedule, updated after every batch.

    cosine:    starts at the learning rate and decays to zero along a half cosine (baseline).
    constant:  the learning rate never changes.
    one_cycle: "1cycle" policy (Smith & Topin, 2019), a single cycle of cyclical learning rates:
               rises from lr/25 to lr during the first 30% of the steps, then decays to almost
               zero (PyTorch OneCycleLR defaults; it also cycles Adam's beta1 between 0.85 and 0.95).
    """
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    if name == "constant":
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    return torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=max_lr, total_steps=total_steps)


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
    parser.add_argument("--seed", type=int, help="override the training seed (weights, data order, augmentation)")
    parser.add_argument("--set", action="append", default=[], metavar="SECTION.OPTION=VALUE",
                        help="override one config option; can be repeated")
    parser.add_argument("--epochs", type=int, help="override the number of epochs")
    parser.add_argument("--workers", type=int, help="override the number of data loading processes (0 = main process)")
    parser.add_argument("--prior-correction", action="store_true",
                        help="also report validation metrics with the training prior removed")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(project_path(args.config), encoding="utf-8"))
    for assignment in args.set:
        apply_override(cfg, assignment)
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.epochs:
        cfg["training"]["epochs"] = args.epochs
    if args.workers is not None:
        cfg["training"]["num_workers"] = args.workers
    cfg = validate_config(cfg)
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
    workers = tcfg["num_workers"]
    # persistent_workers keeps the loading processes alive between epochs; PyTorch only allows it
    # when there is at least one worker process.
    loader_args = dict(batch_size=tcfg["batch_size"], num_workers=workers,
                       pin_memory=True, persistent_workers=workers > 0)
    train_loader = DataLoader(train_set, shuffle=True, drop_last=True, **loader_args)
    val_loader = DataLoader(val_set, shuffle=False, **loader_args)

    model = build_model(cfg["model"], len(countries)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg["learning_rate"], weight_decay=tcfg["weight_decay"])
    scheduler = build_scheduler(tcfg["scheduler"], optimizer, tcfg["epochs"] * len(train_loader), tcfg["learning_rate"])
    scaler = torch.amp.GradScaler(enabled=use_amp)
    loss_fn = nn.CrossEntropyLoss()

    run_dir = new_run_dir(args.name)
    run_info = {**cfg, "train_manifest": args.train, "train_images": len(train_set),
                "val_images": len(val_set), "overrides": args.set, "parameters": n_params,
                "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None}
    yaml.safe_dump(run_info, open(run_dir / "config.yaml", "w", encoding="utf-8"), sort_keys=False)
    print(f"Run: {run_dir.name} | train {len(train_set):,} images | val {len(val_set):,} | "
          f"{n_params / 1e6:.2f} M parameters | {device} | seed {cfg['seed']} | overrides {args.set or 'none'}")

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
        # Written every epoch, so a job stopped by its time limit still leaves its history.
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        is_best = val["accuracy"] > best_acc
        if is_best:
            best_acc = val["accuracy"]
            torch.save(model.state_dict(), run_dir / "best_model.pt")
        print(f"epoch {epoch:>2}/{tcfg['epochs']} | train loss {train_loss:.3f} acc {train_acc:.3f} | "
              f"val loss {val_loss:.3f} acc {val['accuracy']:.3f} top3 {val['top3_accuracy']:.3f} "
              f"F1 {val['macro_f1']:.3f} | {time.time() - t0:.0f}s{'  *best*' if is_best else ''}", flush=True)

    history = pd.DataFrame(history)
    plot_history(history, run_dir / "learning_curves.png")

    # Final evaluation of the best epoch on the validation set.
    model.load_state_dict(torch.load(run_dir / "best_model.pt", map_location=device))
    val_logits, val_labels = predict(model, val_loader, device, use_amp)
    np.savez(run_dir / "val_logits.npz", ids=np.array(val_set.ids), labels=val_labels, logits=val_logits)
    best_epoch = int(history.loc[history["val_accuracy"].idxmax(), "epoch"])
    metrics = {**compute_metrics(val_logits, val_labels), "best_epoch": best_epoch,
               "chance_accuracy": 1 / len(countries), "total_minutes": (time.time() - start) / 60}
    per_country = per_country_accuracy(val_logits, val_labels, countries)
    per_country.to_csv(run_dir / "per_country_val.csv", index=False)
    plot_confusion_matrix(val_logits, val_labels, countries, run_dir / "confusion_matrix_val.png",
                          f"{args.name} — validation (best epoch {best_epoch})")
    if args.prior_correction:
        prior = train_prior(np.array(train_set.labels), len(countries))
        corrected = prior_correct(val_logits, prior)
        metrics["train_prior"] = dict(zip(countries, prior.round(5).tolist()))
        metrics["prior_corrected"] = compute_metrics(corrected, val_labels)
        per_country_accuracy(corrected, val_labels, countries).to_csv(
            run_dir / "per_country_val_prior_corrected.csv", index=False)
    json.dump(metrics, open(run_dir / "metrics_val.json", "w"), indent=2)

    print(f"\nBest epoch {best_epoch}: val accuracy {metrics['accuracy']:.3f} | top-3 {metrics['top3_accuracy']:.3f} "
          f"| macro-F1 {metrics['macro_f1']:.3f} | chance {metrics['chance_accuracy']:.3f}")
    if args.prior_correction:
        pc = metrics["prior_corrected"]
        print(f"Prior-corrected: val accuracy {pc['accuracy']:.3f} | top-3 {pc['top3_accuracy']:.3f} "
              f"| macro-F1 {pc['macro_f1']:.3f}")
    print(per_country.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"Total time {metrics['total_minutes']:.1f} min | results in {run_dir}")


if __name__ == "__main__":
    main()

"""Stage 8: partial fine-tuning of StreetCLIP (last vision blocks + head), evaluated on validation only.

Model: geoguessr_classifier.finetune.StreetCLIPClassifier. Training: AdamW with one learning rate for
the unfrozen blocks and one for the head, linear warm-up then cosine decay, mixed precision with
gradient scaling (weights in FP32). The validation set is evaluated before training (epoch 0: with
head_init=probe it must give the linear-probe accuracy, which checks the head folding) and after
every epoch; the weights of the best epoch are kept.

Check mode (--check-steps N): the short run decided for stage 8 before any real training. It trains
N steps and reports the peak GPU memory, the speed, which parameters received gradients, whether
the frozen weights stayed identical and the trained ones moved, and whether a reloaded checkpoint
reproduces the same scores. Results in check_report.json.

Outputs in outputs/runs/<date>_<run name>/: config.yaml, trainable_parameters.txt, history.csv
(written after every epoch), learning_curves.png, metrics_val.json, per_country_val.csv,
confusion_matrix_val.png, val_logits.npz, best_trainable.pt (only the trained parameters; load
them on top of the public StreetCLIP weights with load_trainable_state).

Multi-task training (stage 10b): with an "auxiliary" section the model also predicts OSV-5M location
attributes from the photo (auxiliary heads on the embedding, started at zero and trained with the head's
learning rate); loss = country loss + auxiliary.weight x (sum of the auxiliary losses). Only the country
output is evaluated and selects the best epoch; history.csv also records the auxiliary accuracies.

Usage:
  python scripts/finetune_streetclip.py --train train_p1 --name ft_check --check-steps 30 \
      --probe outputs/runs/<probe run>/probe.joblib
  python scripts/finetune_streetclip.py --train train_p2 --name ft_b4_p2 \
      --probe outputs/runs/<probe run>/probe.joblib --set model.unfreeze_blocks=4
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision.transforms import v2

from geoguessr_classifier.auxiliary import WithTargets, encode_targets, multitask_loss
from geoguessr_classifier.config import (apply_override, check_options, load_config, load_country_codes,
                                         new_run_dir, project_path)
from geoguessr_classifier.data import ManifestDataset
from geoguessr_classifier.encoders import CLIP_MEAN, CLIP_STD
from geoguessr_classifier.finetune import build_streetclip_classifier
from geoguessr_classifier.metrics import compute_metrics, per_country_accuracy, plot_confusion_matrix, plot_history

ALLOWED_OPTIONS = {
    "model": {"unfreeze_blocks", "head_init"},
    "image": {"resize", "crop"},
    "augmentation": {"random_crop"},
    "training": {"epochs", "batch_size", "lr_backbone", "lr_head", "weight_decay", "warmup_fraction",
                 "mixed_precision", "num_workers"},
    "auxiliary": {"targets", "weight", "min_count"},
}
TOP_LEVEL = {"seed"}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_transform(cfg: dict, train: bool) -> v2.Compose:
    crop = v2.RandomCrop if (train and cfg["augmentation"]["random_crop"]) else v2.CenterCrop
    return v2.Compose([
        v2.Resize(cfg["image"]["resize"], interpolation=v2.InterpolationMode.BICUBIC),
        crop(cfg["image"]["crop"]),
        v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize(CLIP_MEAN, CLIP_STD),
    ])


def warmup_cosine(optimizer, total_steps: int, warmup_fraction: float):
    """Learning rate factor: linear from 0 to 1 over the warm-up steps, then half cosine down to 0."""
    warmup = max(1, round(warmup_fraction * total_steps))

    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def train_step(model, images, labels, optimizer, scheduler, scaler, loss_fn, use_amp, aux_labels=None,
               aux_weight=None):
    """One optimisation step; returns the country loss and the number of correct country predictions."""
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
        if aux_weight is None:
            logits = model(images)
            loss = country_loss = loss_fn(logits, labels)
        else:
            logits, aux_logits = model(images, with_aux=True)
            loss, country_loss, _ = multitask_loss(logits, aux_logits, labels, aux_labels, aux_weight, loss_fn)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    scheduler.step()
    return country_loss.item(), (logits.argmax(1) == labels).sum().item()


@torch.no_grad()
def predict(model, loader, device, use_amp, with_aux=False):
    """(logits, labels) as numpy arrays; with_aux: also the accuracy of each auxiliary target."""
    model.eval()
    all_logits, all_labels, aux_hits = [], [], 0
    for batch in loader:
        images, labels = batch[0], batch[1]
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            out = model(images.to(device, non_blocking=True), with_aux=with_aux)
        if with_aux:
            out, aux_logits = out
            aux_hits = aux_hits + torch.stack([a.argmax(1).cpu() == batch[2][:, k]
                                               for k, a in enumerate(aux_logits)], 1).sum(0)
        all_logits.append(out.float().cpu())
        all_labels.append(labels)
    logits, labels = torch.cat(all_logits).numpy(), torch.cat(all_labels).numpy()
    if with_aux:
        return logits, labels, (aux_hits / len(labels)).tolist()
    return logits, labels


def check_probe(probe_path, train_manifest: str, mdir) -> None:
    """The probe used to initialise the head must have been trained on images of this training set
    (never on validation): its training ids must be a subset of the fine-tuning training ids."""
    probe_cfg = yaml.safe_load(open(probe_path.parent / "config.yaml", encoding="utf-8"))
    probe_ids = set(pd.read_csv(mdir / f"{probe_cfg['train_manifest']}.csv", usecols=["id"], dtype=str)["id"])
    train_ids = set(pd.read_csv(mdir / f"{train_manifest}.csv", usecols=["id"], dtype=str)["id"])
    if not probe_ids <= train_ids:
        raise ValueError(f"probe trained on {probe_cfg['train_manifest']}, not contained in {train_manifest}")
    print(f"Head initialised from {probe_path.parent.name} (trained on {probe_cfg['train_manifest']}, "
          f"{len(probe_ids):,} images, all in {train_manifest})")


def describe_trainable(model) -> tuple[list[str], int, int]:
    names = [name for name, p in model.named_parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    return names, n_train, n_total


def run_check(model, cfg, train_set, val_set, loader_args, device, use_amp, steps, run_dir, countries):
    """Short verification run (see the module docstring)."""
    tcfg = cfg["training"]
    report = {}
    val_loader = DataLoader(Subset(val_set, range(min(512, len(val_set)))), shuffle=False, **loader_args)
    logits, labels = predict(model, val_loader, device, use_amp)
    report["val_subset_accuracy_before"] = compute_metrics(logits, labels)["accuracy"]
    print(f"Validation subset (512 images) before training: accuracy {report['val_subset_accuracy_before']:.3f}")

    # Watch one frozen tensor (first block), one tensor of the first unfrozen block, and the head.
    names = dict(model.named_parameters())
    frozen_name = "vision.encoder.layers.0.mlp.fc1.weight"
    watched = [frozen_name, f"vision.encoder.layers.{model.split}.mlp.fc1.weight", "head.weight"]
    watched = [n for n in watched if n in names]
    before = {n: names[n].detach().clone() for n in watched}

    optimizer, scheduler = make_optimizer(model, tcfg, steps)
    scaler = torch.amp.GradScaler(enabled=use_amp)
    loss_fn = nn.CrossEntropyLoss()
    train_loader = DataLoader(train_set, shuffle=True, drop_last=True, **loader_args)
    torch.cuda.reset_peak_memory_stats()
    model.train()
    losses, seen, t0, t_first = [], 0, time.time(), None
    for step, (images, labels) in enumerate(train_loader):
        if step == steps:
            break
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        loss, _ = train_step(model, images, labels, optimizer, scheduler, scaler, loss_fn, use_amp)
        losses.append(loss)
        if step == 0:
            received = [n for n, p in model.named_parameters() if p.grad is not None]
            report["parameters_with_gradient"] = len(received)
            report["trainable_parameters_tensors"] = sum(p.requires_grad for p in model.parameters())
            torch.cuda.synchronize()
            t_first = time.time()
        else:
            seen += len(labels)
        print(f"step {step + 1:>3}/{steps} | loss {loss:.3f}", flush=True)
    torch.cuda.synchronize()
    elapsed = time.time() - t_first
    report["images_per_second"] = seen / elapsed  # steps after the first (the first one includes warm-up costs)
    report["estimated_epoch_minutes"] = len(train_set) / report["images_per_second"] / 60
    report["peak_gpu_memory_gb"] = torch.cuda.max_memory_allocated() / 1e9
    report["gpu"] = torch.cuda.get_device_name(0)
    report["gpu_total_memory_gb"] = torch.cuda.get_device_properties(0).total_memory / 1e9
    report["loss_first_steps"] = float(np.mean(losses[:5]))
    report["loss_last_steps"] = float(np.mean(losses[-5:]))
    report["max_abs_change"] = {n: float((names[n].detach() - before[n]).abs().max()) for n in watched}
    report["frozen_unchanged"] = report["max_abs_change"][frozen_name] == 0.0

    # Checkpoint round trip: save the trained parameters, load them into a fresh model, compare scores.
    images, _ = next(iter(val_loader))
    images = images[:8].to(device)
    model.eval()
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
        reference = model(images).float()
    torch.save(model.trainable_state(), run_dir / "check_trainable.pt")
    fresh = build_streetclip_classifier(len(countries), cfg["model"]["unfreeze_blocks"]).to(device)
    fresh.load_trainable_state(torch.load(run_dir / "check_trainable.pt", map_location=device))
    fresh.eval()
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
        reloaded = fresh(images).float()
    report["checkpoint_max_score_difference"] = float((reference - reloaded).abs().max())
    report["checkpoint_size_mb"] = (run_dir / "check_trainable.pt").stat().st_size / 1e6
    del fresh
    (run_dir / "check_trainable.pt").unlink()

    logits, labels = predict(model, val_loader, device, use_amp)
    report["val_subset_accuracy_after"] = compute_metrics(logits, labels)["accuracy"]
    json.dump(report, open(run_dir / "check_report.json", "w"), indent=2)
    print(json.dumps(report, indent=2))


def make_optimizer(model, tcfg, total_steps):
    is_head = lambda n: n.startswith(("head.", "aux_heads."))  # new output layers: head learning rate
    head = [p for n, p in model.named_parameters() if p.requires_grad and is_head(n)]
    backbone = [p for n, p in model.named_parameters() if p.requires_grad and not is_head(n)]
    groups = [{"params": head, "lr": tcfg["lr_head"]}]
    if backbone:
        groups.append({"params": backbone, "lr": tcfg["lr_backbone"]})
    optimizer = torch.optim.AdamW(groups, weight_decay=tcfg["weight_decay"])
    return optimizer, warmup_cosine(optimizer, total_steps, tcfg["warmup_fraction"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True, help="training manifest name, e.g. train_p1")
    parser.add_argument("--name", required=True, help="run name")
    parser.add_argument("--config", default="configs/finetune_streetclip.yaml")
    parser.add_argument("--probe", help="probe.joblib of a linear-probe run (required with head_init=probe)")
    parser.add_argument("--set", action="append", default=[], metavar="SECTION.OPTION=VALUE",
                        help="override one config option; can be repeated")
    parser.add_argument("--workers", type=int, help="override the number of data loading processes")
    parser.add_argument("--check-steps", type=int, help="short verification run of N steps instead of training")
    args = parser.parse_args()
    if args.check_steps is not None and args.check_steps < 6:
        raise SystemExit("--check-steps needs at least 6 steps (speed and loss are averaged over several)")

    cfg = yaml.safe_load(open(project_path(args.config), encoding="utf-8"))
    for assignment in args.set:
        apply_override(cfg, assignment)
    if args.workers is not None:
        cfg["training"]["num_workers"] = args.workers
    check_options(cfg, ALLOWED_OPTIONS, TOP_LEVEL)
    if cfg["model"]["head_init"] not in {"probe", "random"}:
        raise ValueError("model.head_init must be 'probe' or 'random'")
    aux_cfg = cfg.get("auxiliary")
    if aux_cfg:
        if not aux_cfg.get("targets") or "weight" not in aux_cfg:
            raise ValueError("the auxiliary section needs targets and weight")
        aux_cfg.setdefault("min_count", 30)
        if args.check_steps:
            raise SystemExit("--check-steps checks the stage 8 model; run it without the auxiliary section")
    if not torch.cuda.is_available():
        raise SystemExit("fine-tuning needs a GPU")
    tcfg = cfg["training"]
    set_seed(cfg["seed"])

    data_cfg = load_config("data")
    countries = load_country_codes()
    mdir = project_path(data_cfg["paths"]["manifests_dir"])
    images_dir = project_path(data_cfg["paths"]["images_dir"])
    device = torch.device("cuda")
    use_amp = tcfg["mixed_precision"]

    train_set = ManifestDataset(mdir / f"{args.train}.csv", images_dir, countries,
                                build_transform(cfg, train=True), cfg["image"]["resize"])
    val_set = ManifestDataset(mdir / "val.csv", images_dir, countries,
                              build_transform(cfg, train=False), cfg["image"]["resize"])
    aux_classes, aux_weight = [], None
    if aux_cfg:
        train_codes, val_codes, aux_classes = encode_targets(train_set.ids, val_set.ids, aux_cfg["targets"],
                                                             aux_cfg["min_count"])
        train_set, val_set = WithTargets(train_set, train_codes), WithTargets(val_set, val_codes)
        aux_weight = aux_cfg["weight"]
    workers = tcfg["num_workers"]
    loader_args = dict(batch_size=tcfg["batch_size"], num_workers=workers, pin_memory=True,
                       persistent_workers=workers > 0)

    model = build_streetclip_classifier(len(countries), cfg["model"]["unfreeze_blocks"], aux_classes)
    if cfg["model"]["head_init"] == "probe":
        if not args.probe:
            raise SystemExit("--probe is required with model.head_init=probe")
        probe_path = Path(args.probe) if Path(args.probe).is_absolute() else project_path(args.probe)
        check_probe(probe_path, args.train, mdir)
        model.init_head_from_probe(joblib.load(probe_path))
    model = model.to(device)
    names, n_train, n_total = describe_trainable(model)

    run_dir = new_run_dir(args.name)
    run_info = {**cfg, "train_manifest": args.train, "train_images": len(train_set), "val_images": len(val_set),
                "probe": args.probe, "overrides": args.set, "trainable_parameters": n_train,
                "total_parameters": n_total, "check_steps": args.check_steps,
                "auxiliary_classes": dict(zip(aux_cfg["targets"], aux_classes)) if aux_cfg else None,
                "gpu": torch.cuda.get_device_name(0)}
    yaml.safe_dump(run_info, open(run_dir / "config.yaml", "w", encoding="utf-8"), sort_keys=False)
    (run_dir / "trainable_parameters.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    print(f"Run: {run_dir.name} | train {len(train_set):,} | val {len(val_set):,} | trainable "
          f"{n_train / 1e6:.1f} M of {n_total / 1e6:.1f} M parameters ({len(names)} tensors: last "
          f"{cfg['model']['unfreeze_blocks']} blocks + projection + head) | {torch.cuda.get_device_name(0)} | "
          f"overrides {args.set or 'none'}"
          + (f" | auxiliary targets {dict(zip(aux_cfg['targets'], aux_classes))} (classes), weight {aux_weight}"
             if aux_cfg else ""))

    if args.check_steps:
        run_check(model, cfg, train_set, val_set, loader_args, device, use_amp, args.check_steps, run_dir, countries)
        return

    train_loader = DataLoader(train_set, shuffle=True, drop_last=True, **loader_args)
    val_loader = DataLoader(val_set, shuffle=False, **loader_args)
    optimizer, scheduler = make_optimizer(model, tcfg, tcfg["epochs"] * len(train_loader))
    scaler = torch.amp.GradScaler(enabled=use_amp)
    loss_fn = nn.CrossEntropyLoss()

    def evaluate():
        logits, labels, *aux_acc = predict(model, val_loader, device, use_amp, with_aux=bool(aux_cfg))
        loss = float(loss_fn(torch.from_numpy(logits), torch.from_numpy(labels)))
        metrics = compute_metrics(logits, labels)
        metrics["aux"] = dict(zip(aux_cfg["targets"], aux_acc[0])) if aux_cfg else {}
        return logits, labels, loss, metrics

    def aux_columns(val):
        return {f"val_{target}_accuracy": a for target, a in val["aux"].items()}

    def aux_text(val):
        return "".join(f" | {target} {a:.3f}" for target, a in val["aux"].items())

    start = time.time()
    _, _, val_loss, val = evaluate()
    history = [{"epoch": 0, "train_loss": None, "train_accuracy": None, "val_loss": val_loss,
                "val_accuracy": val["accuracy"], "val_top3_accuracy": val["top3_accuracy"],
                "val_macro_f1": val["macro_f1"], **aux_columns(val), "seconds": time.time() - start}]
    best_acc = val["accuracy"]
    torch.save(model.trainable_state(), run_dir / "best_trainable.pt")
    print(f"epoch  0 (before training) | val acc {val['accuracy']:.3f} top3 {val['top3_accuracy']:.3f}", flush=True)

    for epoch in range(1, tcfg["epochs"] + 1):
        t0 = time.time()
        model.train()
        total_loss, correct, seen = 0.0, 0, 0
        for batch in train_loader:
            images, labels = batch[0].to(device, non_blocking=True), batch[1].to(device, non_blocking=True)
            aux_labels = batch[2].to(device, non_blocking=True) if aux_cfg else None
            loss, n_correct = train_step(model, images, labels, optimizer, scheduler, scaler, loss_fn, use_amp,
                                         aux_labels, aux_weight)
            total_loss += loss * len(labels)
            correct += n_correct
            seen += len(labels)
        _, _, val_loss, val = evaluate()
        history.append({"epoch": epoch, "train_loss": total_loss / seen, "train_accuracy": correct / seen,
                        "val_loss": val_loss, "val_accuracy": val["accuracy"],
                        "val_top3_accuracy": val["top3_accuracy"], "val_macro_f1": val["macro_f1"],
                        **aux_columns(val), "seconds": time.time() - t0})
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        is_best = val["accuracy"] > best_acc
        if is_best:
            best_acc = val["accuracy"]
            torch.save(model.trainable_state(), run_dir / "best_trainable.pt")
        print(f"epoch {epoch:>2}/{tcfg['epochs']} | train loss {total_loss / seen:.3f} acc {correct / seen:.3f} | "
              f"val loss {val_loss:.3f} acc {val['accuracy']:.3f} top3 {val['top3_accuracy']:.3f} "
              f"F1 {val['macro_f1']:.3f}{aux_text(val)} | {time.time() - t0:.0f}s{'  *best*' if is_best else ''}",
              flush=True)

    history = pd.DataFrame(history)
    plot_history(history[history["epoch"] > 0], run_dir / "learning_curves.png")
    model.load_trainable_state(torch.load(run_dir / "best_trainable.pt", map_location=device))
    val_logits, val_labels, _, final = evaluate()
    np.savez(run_dir / "val_logits.npz", ids=np.array(val_set.ids), labels=val_labels, logits=val_logits)
    best_epoch = int(history.loc[history["val_accuracy"].idxmax(), "epoch"])
    metrics = {**compute_metrics(val_logits, val_labels), "best_epoch": best_epoch,
               **({"auxiliary_accuracy": final["aux"]} if aux_cfg else {}),
               "accuracy_before_training": float(history.loc[0, "val_accuracy"]),
               "chance_accuracy": 1 / len(countries), "total_minutes": (time.time() - start) / 60}
    json.dump(metrics, open(run_dir / "metrics_val.json", "w"), indent=2)
    per_country = per_country_accuracy(val_logits, val_labels, countries)
    per_country.to_csv(run_dir / "per_country_val.csv", index=False)
    plot_confusion_matrix(val_logits, val_labels, countries, run_dir / "confusion_matrix_val.png",
                          f"{args.name} — validation (best epoch {best_epoch})")
    print(f"\nBest epoch {best_epoch}: val accuracy {metrics['accuracy']:.3f} (before training "
          f"{metrics['accuracy_before_training']:.3f}) | top-3 {metrics['top3_accuracy']:.3f} | "
          f"macro-F1 {metrics['macro_f1']:.3f}")
    print(per_country.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"Total time {metrics['total_minutes']:.1f} min | results in {run_dir}")


if __name__ == "__main__":
    main()

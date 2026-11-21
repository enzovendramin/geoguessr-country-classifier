"""Evaluation metrics: accuracy, top-3 accuracy, macro-F1, per-country accuracy, confusion matrix."""

import matplotlib

matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score


def compute_metrics(logits: np.ndarray, labels: np.ndarray) -> dict:
    """Summary metrics from model scores (n_images x n_classes) and true class indices."""
    predictions = logits.argmax(axis=1)
    top3 = np.argsort(-logits, axis=1)[:, :3]
    return {
        "accuracy": float((predictions == labels).mean()),
        "top3_accuracy": float((top3 == labels[:, None]).any(axis=1).mean()),
        "macro_f1": float(f1_score(labels, predictions, average="macro")),
    }


def train_prior(train_labels: np.ndarray, n_classes: int) -> np.ndarray:
    """Share of each class in the training set actually used (the "train prior")."""
    counts = np.bincount(train_labels, minlength=n_classes)
    if (counts == 0).any():
        raise ValueError("a class has no training image: its prior would be zero")
    return counts / counts.sum()


def prior_correct(logits: np.ndarray, prior: np.ndarray) -> np.ndarray:
    """Remove the training prior from the scores, for evaluation where every class is equally likely.

    A classifier trained with cross-entropy estimates p_train(c|x), proportional to
    p(x|c) * p_train(c). Dividing by p_train(c), i.e. subtracting log p_train(c) from the
    logits, leaves p(x|c), which ranks classes as a model trained with a uniform prior would
    (label-shift correction, Saerens et al., 2002). With a uniform prior nothing changes.
    """
    return logits - np.log(prior)[None, :]


def per_country_accuracy(logits: np.ndarray, labels: np.ndarray, countries: list[str]) -> pd.DataFrame:
    predictions = logits.argmax(axis=1)
    rows = []
    for i, code in enumerate(countries):
        mask = labels == i
        rows.append({"country": code, "images": int(mask.sum()), "accuracy": float((predictions[mask] == i).mean())})
    return pd.DataFrame(rows).sort_values("accuracy", ascending=False)


def driving_side_split(logits: np.ndarray, labels: np.ndarray, sides: list[str]) -> dict:
    """How often the predicted country drives on the same side as the true one, and how the errors
    split between countries of the same and of the other driving side."""
    sides = np.asarray(sides)
    predictions = logits.argmax(axis=1)
    errors = predictions != labels
    same_side = sides[predictions] == sides[labels]
    return {
        "right_side_share": float(same_side.mean()),
        "errors_other_side": int((errors & ~same_side).sum()),
        "errors_same_side": int((errors & same_side).sum()),
    }


def plot_confusion_matrix(logits: np.ndarray, labels: np.ndarray, countries: list[str], path, title: str) -> None:
    """Rows = true country, columns = predicted country; each row sums to 100%."""
    cm = confusion_matrix(labels, logits.argmax(axis=1), labels=range(len(countries)), normalize="true")
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(countries)), countries, rotation=90)
    ax.set_yticks(range(len(countries)), countries)
    ax.set_xlabel("predicted country")
    ax.set_ylabel("true country")
    ax.set_title(title)
    for i in range(len(countries)):
        for j in range(len(countries)):
            if cm[i, j] >= 0.05:
                ax.text(j, i, f"{cm[i, j] * 100:.0f}", ha="center", va="center",
                        color="white" if cm[i, j] > 0.5 else "black", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_history(history: pd.DataFrame, path) -> None:
    """Learning curves: loss and accuracy per epoch, train vs validation."""
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(11, 4))
    ax_loss.plot(history["epoch"], history["train_loss"], label="train")
    ax_loss.plot(history["epoch"], history["val_loss"], label="validation")
    ax_loss.set_xlabel("epoch")
    ax_loss.set_ylabel("loss")
    ax_loss.legend()
    ax_acc.plot(history["epoch"], history["train_accuracy"], label="train")
    ax_acc.plot(history["epoch"], history["val_accuracy"], label="validation")
    ax_acc.set_xlabel("epoch")
    ax_acc.set_ylabel("accuracy")
    ax_acc.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)

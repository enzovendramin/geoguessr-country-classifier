"""Data and figures for the course report (docs/report/), from results already saved; no model is run.

  figures/curves.csv          training curves (accuracy per epoch) of three CNN runs: the baseline (cosine,
                              30 epochs), the one-cycle ablation (30 epochs) and the tuned CNN (one-cycle, no
                              dropout, 60 epochs); training accuracy is measured on the augmented batches of
                              each epoch, validation accuracy after the epoch.
  figures/distance_test.csv   test accuracy of the three StreetCLIP models by distance band to the nearest
                              training photo (scripts/analyze_test_gap.py), test photos only.
  figures/confusion_test.pdf  confusion matrix of the fine-tuned StreetCLIP on the test set (row-normalised, %).
  figures/overview_photo.jpg  the Portuguese test photo of figures/gradcam_examples.jpg (EXAMPLE_ID), centre
                              square of the shorter side (what StreetCLIP sees), for the overview and CNN figures.
  figures/overview_cam.jpg    the fine-tuned StreetCLIP's Grad-CAM on that photo, cropped from gradcam_examples.jpg.
  The overview figure also shows that model's top-3 probabilities on the photo, printed here from the test logits.

Usage:  python scripts/report_figures.py
"""

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "serif"
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import confusion_matrix

from geoguessr_classifier.config import load_country_codes, project_path

RUNS = {"base": "2026-11-14_baseline_cnn_p1", "oc": "2026-11-21_abl_sched_one_cycle",
        "tuned": "2026-11-21_cnn_combined_60ep"}
EXAMPLE_ID = "589603672058275"  # "only StreetCLIP right" example of scripts/qualitative_examples.py
BANDS = ["1-2 km", "2-5 km", "5-10 km", "10-25 km", "25-100 km", "> 100 km"]


def main() -> None:
    out = project_path("docs/report/figures")
    runs = project_path("outputs/runs")

    curves = pd.DataFrame({"epoch": range(1, 61)})
    for key, run in RUNS.items():
        h = pd.read_csv(runs / run / "history.csv")[["epoch", "train_accuracy", "val_accuracy"]]
        h = h.rename(columns={"train_accuracy": f"{key}_train", "val_accuracy": f"{key}_val"})
        curves = curves.merge(h, on="epoch", how="left")
    curves.iloc[:, 1:] = (curves.iloc[:, 1:] * 100).round(2)
    curves.to_csv(out / "curves.csv", index=False, na_rep="nan")

    bands = pd.read_csv(runs / "2026-12-22_test_gap_analysis" / "accuracy_by_distance.csv")
    test = bands[bands["split"] == "test"].pivot(index="band", columns="model", values="accuracy").loc[BANDS]
    test = (test[["streetclip_zero_shot", "streetclip_frozen", "streetclip_ft"]] * 100).round(1)
    test.insert(0, "x", range(1, len(BANDS) + 1))
    test["photos"] = bands[(bands["split"] == "test") & (bands["model"] == "streetclip_ft")].set_index("band").loc[BANDS, "photos"].to_numpy()
    test.to_csv(out / "distance_test.csv", index_label="band")

    codes = load_country_codes()
    z = np.load(runs / "2026-12-22_final_evaluation_test" / "logits_streetclip_ft.npz")
    cm = confusion_matrix(z["labels"], z["logits"].argmax(1), labels=range(len(codes)), normalize="true") * 100
    fig, ax = plt.subplots(figsize=(2.75, 2.6))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(codes)), codes, rotation=90, fontsize=6.5)
    ax.set_yticks(range(len(codes)), codes, fontsize=6.5)
    ax.set_xlabel("predicted country", fontsize=7.5)
    ax.set_ylabel("true country", fontsize=7.5)
    ax.tick_params(length=0, pad=1.5)
    for i in range(len(codes)):
        for j in range(len(codes)):
            if cm[i, j] >= 1.5:
                ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=5.5,
                        color="white" if cm[i, j] > 50 else "black")
    fig.tight_layout(pad=0.2)
    fig.savefig(out / "confusion_test.pdf")
    plt.close(fig)
    im = Image.open(project_path(f"data/images/{EXAMPLE_ID}.jpg")).convert("RGB")
    s0 = min(im.size)
    left, top = (im.width - s0) // 2, (im.height - s0) // 2
    im.crop((left, top, left + s0, top + s0)).resize((300, 300)).save(out / "overview_photo.jpg", quality=90)
    # Panel box (pixels) in the saved Grad-CAM figure: bottom row (fine-tuned StreetCLIP), second column.
    Image.open(out / "gradcam_examples.jpg").crop((355, 402, 628, 675)).save(out / "overview_cam.jpg", quality=90)
    k = list(map(str, z["ids"])).index(EXAMPLE_ID)
    p = np.exp(z["logits"][k] - z["logits"][k].max())
    p /= p.sum()
    print("Example top-3:", [(codes[i], round(float(p[i]), 3)) for i in np.argsort(-p)[:3]])

    print(curves.tail(2).to_string(index=False))
    print(test.to_string())
    print(f"Written to {out}")


if __name__ == "__main__":
    main()

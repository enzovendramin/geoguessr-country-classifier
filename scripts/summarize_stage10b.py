"""Stage 10b summary: does multi-task training (country + climate + land cover) improve the country output?

CNN: 3 runs with the auxiliary heads against 3 runs without them (training seeds 42, 43, 44, same recipe);
the two groups are compared with Welch's t-test on the validation accuracy, and per country.
Fine-tuned StreetCLIP: one run with the auxiliary heads against configuration C, compared photo by photo on
the same 8,000 validation photos (photos fixed and broken, exact binomial test on the discordant photos).

Inputs: val_logits.npz, metrics_val.json and history.csv of the run folders listed below.
Outputs in outputs/runs/<date>_stage10b_summary/: runs.csv, per_country.csv, summary.json.

Usage:  python scripts/summarize_stage10b.py
"""

import json

import numpy as np
import pandas as pd
from scipy.stats import binomtest, ttest_ind

from geoguessr_classifier.config import load_country_codes, new_run_dir, project_path

CNN = {
    "multitask": ["2026-11-22_cnn_multitask_s42", "2026-11-22_cnn_multitask_s43", "2026-11-22_cnn_multitask_s44"],
    "baseline": ["2026-11-21_cnn_combined_60ep", "2026-11-22_cnn_combined_60ep_s43",
                 "2026-11-22_cnn_combined_60ep_s44"],
}
FINETUNED = {"multitask": "2026-11-22_ft_p2_b4_lr3e-5_multitask", "baseline": "2026-11-21_ft_p2_b4_lr3e-5"}
AUX = ["climate", "land_cover"]


def load_run(name: str):
    run_dir = project_path("outputs/runs") / name
    scores = np.load(run_dir / "val_logits.npz")
    metrics = json.loads((run_dir / "metrics_val.json").read_text())
    history = pd.read_csv(run_dir / "history.csv")
    best = history[history["epoch"] == metrics["best_epoch"]].iloc[0]
    aux = {t: float(best[f"val_{t}_accuracy"]) for t in AUX if f"val_{t}_accuracy" in history}
    return scores["ids"], scores["labels"], scores["logits"].argmax(1), metrics, aux


def per_country(labels, predicted, codes):
    return pd.Series([(predicted[labels == k] == k).mean() for k in range(len(codes))], index=codes)


def main() -> None:
    codes = np.array(load_country_codes())
    run_dir = new_run_dir("stage10b_summary")
    reference_ids = None
    rows, countries, correct = [], {}, {}

    for model, groups in (("cnn", CNN), ("finetuned", {g: [r] for g, r in FINETUNED.items()})):
        for group, names in groups.items():
            for name in names:
                ids, labels, predicted, metrics, aux = load_run(name)
                if reference_ids is None:
                    reference_ids, reference_labels = ids, labels
                assert (ids == reference_ids).all() and (labels == reference_labels).all(), name
                rows.append({"model": model, "group": group, "run": name, "accuracy": metrics["accuracy"],
                             "macro_f1": metrics["macro_f1"], "top3_accuracy": metrics["top3_accuracy"],
                             "best_epoch": metrics["best_epoch"], **{f"{t}_accuracy": aux.get(t) for t in AUX}})
                countries[(model, group, name)] = per_country(labels, predicted, codes)
                correct[(model, group, name)] = predicted == labels

    runs = pd.DataFrame(rows)
    runs.to_csv(run_dir / "runs.csv", index=False)
    table = pd.DataFrame(countries).sort_index(axis=1)
    per = pd.DataFrame({f"{m}_{g}": table.loc[:, (m, g)].mean(axis=1) for m, g in
                        [("cnn", "multitask"), ("cnn", "baseline"), ("finetuned", "multitask"),
                         ("finetuned", "baseline")]})
    per["cnn_gain"] = per["cnn_multitask"] - per["cnn_baseline"]
    per["finetuned_gain"] = per["finetuned_multitask"] - per["finetuned_baseline"]
    per.round(4).to_csv(run_dir / "per_country.csv", index_label="country")

    cnn = runs[runs["model"] == "cnn"]
    a, b = (cnn.loc[cnn["group"] == g, "accuracy"].to_numpy() for g in ("multitask", "baseline"))
    welch = ttest_ind(a, b, equal_var=False)
    ft_mt = correct[("finetuned", "multitask", FINETUNED["multitask"])]
    ft_base = correct[("finetuned", "baseline", FINETUNED["baseline"])]
    fixed, broken = int((ft_mt & ~ft_base).sum()), int((~ft_mt & ft_base).sum())
    summary = {
        "cnn": {"multitask_mean": a.mean(), "multitask_std": a.std(ddof=1), "baseline_mean": b.mean(),
                "baseline_std": b.std(ddof=1), "difference": a.mean() - b.mean(),
                "welch_t": welch.statistic, "welch_p": welch.pvalue},
        "finetuned": {"multitask": float(ft_mt.mean()), "baseline": float(ft_base.mean()),
                      "fixed": fixed, "broken": broken,
                      "binomial_p": binomtest(fixed, fixed + broken).pvalue},
    }
    json.dump(summary, open(run_dir / "summary.json", "w"), indent=2, default=float)

    pd.set_option("display.width", 160)
    print(runs.drop(columns="model").round(4).to_string(index=False))
    print(f"\nCNN: multitask {a.mean():.4f} +- {a.std(ddof=1):.4f} | baseline {b.mean():.4f} +- {b.std(ddof=1):.4f} "
          f"| difference {(a.mean() - b.mean()) * 100:+.2f} pts | Welch t {welch.statistic:.2f}, p {welch.pvalue:.3f}")
    print(f"Fine-tuned: multitask {ft_mt.mean():.4f} vs C {ft_base.mean():.4f} | fixed {fixed}, broken {broken}, "
          f"binomial p {summary['finetuned']['binomial_p']:.3f}")
    print("\nPer country (mean over runs):")
    print((per * 100).round(1).sort_values("cnn_gain").to_string())
    print(f"\nResults in {run_dir}")


if __name__ == "__main__":
    main()

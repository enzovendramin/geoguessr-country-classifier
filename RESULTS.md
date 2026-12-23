# GeoGuessr Country Classifier — Results and comments

> **Last update:** 2026-12-22  
> This document records **measurements, experiment results and comments**. Plans, rules and decisions are in [PROJECT.md](PROJECT.md).  
> **Rules:** every result is dated; **validation** and **test** results are always kept separate (the test set is only used for the final evaluation); hypotheses are explicitly marked as such.

## Results panel

All evaluated models. Chance level with 16 countries: 6.25%.

| Date | Run | Model | Training data | Evaluated on | Accuracy | Top-3 | Macro-F1 | Folder |
|---|---|---|---|---|---:|---:|---:|---|
| 2026-11-14 | Smoke test | CNN from scratch (1.18 M) | P0 (3,200), 2 epochs | validation | 13.7% | 31.5% | 0.115 | (disposable) |
| 2026-11-14 | Baseline V0 | CNN from scratch (1.18 M) | P1 (16,000), 30 epochs | validation | **47.8%** | **72.4%** | **0.474** | `outputs/runs/2026-11-14_baseline_cnn_p1/` |
| 2026-11-14 | Stage 5 | Frozen EfficientNet-B0 + linear (C = 0.003) | P1 (16,000) | validation | 45.8% | 71.4% | 0.456 | `outputs/runs/2026-11-14_probe_efficientnet_b0_p1/` |
| 2026-11-14 | Stage 5 | StreetCLIP zero-shot | none | validation | 84.3% | 97.2% | 0.842 | `outputs/runs/2026-11-14_zero_shot_streetclip/` |
| 2026-11-14 | Stage 5 ★ | **Frozen StreetCLIP + linear (C = 0.01)**, main model | P1 (16,000) | validation | **90.7%** | **98.6%** | **0.907** | `outputs/runs/2026-11-14_probe_streetclip_p1/` |
| 2026-11-18 | Stage 6 | StreetCLIP + linear, configuration A (3 draws) | A (16,000, proportional) | validation | 87.9% ± 0.2 | 98.0% | 0.879 | `outputs/stage6/` |
| 2026-11-18 | Stage 6 | StreetCLIP + linear, A + prior correction (3 draws) | A (16,000) | validation | 89.9% ± 0.2 | 98.3% | 0.899 | `outputs/stage6/` |
| 2026-11-18 | Stage 6 | StreetCLIP + linear, configuration B (3 draws) | B (16,000, balanced) | validation | 90.7% ± 0.1 | 98.6% | 0.907 | `outputs/stage6/` |
| 2026-11-18 | Stage 6 | CNN from scratch, configuration A (3 draws) | A (16,000, proportional) | validation | 31.5% ± 1.7 | 57.7% | 0.268 | `outputs/stage6/` |
| 2026-11-18 | Stage 6 | CNN from scratch, A + prior correction (3 draws) | A (16,000) | validation | 41.7% ± 2.1 | 67.8% | 0.408 | `outputs/stage6/` |
| 2026-11-18 | Stage 6 | CNN from scratch, configuration B (3 draws) | B (16,000, balanced) | validation | 47.6% ± 0.7 | 72.5% | 0.473 | `outputs/stage6/` |
| 2026-11-21 | Stage 7 | CNN from scratch, best single change: one-cycle schedule (other 12 ablations in §2.4) | P1 (16,000), 30 epochs | validation | 58.0% | 80.4% | 0.579 | `outputs/runs/2026-11-21_abl_sched_one_cycle/` |
| 2026-11-21 | Stage 7 ★ | **CNN from scratch, one-cycle + dropout 0** (CNN of stages 9–10) | P1 (16,000), 60 epochs | validation | **62.4%** | **83.0%** | **0.624** | `outputs/runs/2026-11-21_cnn_combined_60ep/` |
| 2026-11-21 | Stage 6 | StreetCLIP + linear (C = 0.01), learning curve point | P2 (32,000) | validation | 91.4% | 98.9% | 0.914 | `outputs/runs/2026-11-21_probe_streetclip_dce_p2/` |
| 2026-11-21 | Stage 8 | StreetCLIP fine-tuned, last 4 blocks, learning rate 1e-5 (A) | P2 (32,000), 5 epochs | validation | 93.2% | 99.1% | 0.932 | `outputs/runs/2026-11-21_ft_p2_b4_lr1e-5/` |
| 2026-11-21 | Stage 8 | StreetCLIP fine-tuned, last 6 blocks, learning rate 1e-5 (B) | P2 (32,000), 5 epochs | validation | 93.4% | 99.1% | 0.934 | `outputs/runs/2026-11-21_ft_p2_b6_lr1e-5/` |
| 2026-11-21 | Stage 8 ★ | **StreetCLIP fine-tuned, last 4 blocks, learning rate 3e-5 (C)**, fine-tuned model of stages 9–10 | P2 (32,000), 5 epochs | validation | **93.4%** | **99.1%** | **0.934** | `outputs/runs/2026-11-21_ft_p2_b4_lr3e-5/` |
| 2026-11-22 | Stage 10b | CNN from scratch, one-cycle + dropout 0, 3 training seeds (reference for the multi-task runs) | P1 (16,000), 60 epochs | validation | 62.3% ± 0.3 | 82.7% | 0.623 | `outputs/runs/2026-11-22_stage10b_summary/` |
| 2026-11-22 | Stage 10b | CNN from scratch, same + climate and land cover auxiliary heads, 3 training seeds | P1 (16,000), 60 epochs | validation | 62.5% ± 0.2 | 82.5% | 0.626 | `outputs/runs/2026-11-22_stage10b_summary/` |
| 2026-11-22 | Stage 10b | StreetCLIP fine-tuned (C) + climate and land cover auxiliary heads | P2 (32,000), 5 epochs | validation | 93.2% | 98.9% | 0.932 | `outputs/runs/2026-11-22_ft_p2_b4_lr3e-5_multitask/` |

---

## 1. Data

### 1.1 Country eligibility (2026-11-13)

- `scripts/count_eligible_countries.py` reproduced the earlier analysis: **38 eligible countries** (≥10,000 train and ≥500 test) out of the 225 present in the train split.
- Full counts in `outputs/eligible_countries.csv` and `outputs/country_counts.csv`, with two geographic coverage measures: number of spatial cells (`train_cells`) and share of photos in the busiest cell (`top_cell_share`).
- Highly concentrated countries: PE (26% of the photos in one cell), OM, CL, EC, MA (>14%).

### 1.2 Manifests and train/validation separation (2026-11-13)

- Manifests checked by `scripts/verify_manifests.py`: all checks passed (counts, nesting, no image shared between sets, no train photo closer than 1 km to validation, no shared sequence).
- **Reproducible:** a second generation produced identical files (same hash).
- The OSV-5M rule also holds in our data: no train or validation photo is closer than 1 km to a test photo.
- **Cost of the separation** (photos removed from the available training pool): AR 34%, TR 28%, ZA 27%, NZ 25%, PT 22% … down to US 1%. All 16 countries keep ≥27k available photos (P4 needs 10k).
- **Simulation for a future V2 with the 38 eligible countries:** the loss is almost fixed per country (~7k to 14k photos), whatever its size, and adding countries barely changes the loss of the others (GB lost only 26 more photos because of the Ireland validation images). With sequences + 1 km, 31 of the 38 keep ≥10k photos; MA, BO and PE would not reach P4; TN, VN, EC and OM would not reach it even with sequence exclusion only.

### 1.3 Leakage without separation (2026-11-13)

Measured by drawing the validation set straight from the train split, with no removal:

| Distance to the closest train photo | Share of validation photos |
|---|---:|
| < 50 m | 24% |
| < 100 m | 51% |
| < 500 m | 95% |

And **89%** of the validation photos would have other photos **of the same sequence** in training. Conclusion: the OSV-5M train split contains several photos per sequence (the OSV-5M guarantee only holds between train and test). This justified the separation rule.

### 1.4 Issues found in OSV-5M

- **`drive_side` wrong for the United Kingdom** (2026-11-13): all 137,648 GB photos are labelled right-hand traffic (`0`), in every region (England, Scotland, Wales, Northern Ireland). IE, JP, AU, IN etc. are correct.
- The `thumb_original_url` links in the CSVs are temporary CDN links, probably expired.

### 1.5 Download and images (2026-11-13/14)

- **Index:** all 176,000 manifest images were found in the zips (5 MB index, 58 s). The number of images in the zips matches the CSVs exactly (4,894,684 train; 210,122 test). Training images of any phase are spread over the 98 zips (countries mixed across shards, confirmed for train too).
- **Range-request download:** P0 + validation + test = 19,200 images, 854 MB, ~7.5 min, 0 failures; then the full P1 (16,000). Traffic is practically equal to the image size (877 KB transferred for 874 KB of images in a 20-image test). Speed limited by the connection (~1.4 MB/s).
- **Resolutions:** all 512 px high; main widths 682 (4:3) and 910 (16:9). The 4:3 format is more common in the test set (51%) than in P0 (44%), hence the square crop.
- **Visual quality** (sample of 40 validation photos, counted by eye): ~55–60% reasonably clean; ~25% with the car hood/dashboard or windshield reflections; ~15% with strong defects (sun glare, colour casts, motion blur, **dashcam text overlays** with date/time and sometimes coordinates). Source: Mapillary dashcams and phones behind the windshield. Text overlays are a possible shortcut (dashcam style per country), to check in the heatmaps.

---

## 2. Experiments

### 2.1 Stage 4 — Baseline V0: CNN trained from scratch (2026-11-14)

**Setup** (`configs/baseline_cnn.yaml`): CNN with 4 convolutional blocks (32→64→128→256 filters), global average pooling and a linear layer; 1.18 M parameters. Images resized to 256 px height and cropped to 224×224 (random in training, centered in evaluation); light colour jitter; **no flip**. AdamW, learning rate 0.001 with cosine decay to zero, 30 epochs, batch size 64, mixed precision. Weights of the epoch with the best validation accuracy.

**Smoke test (P0, 2 epochs):** the full pipeline ran and produced all files; validation accuracy 13.7%.

**P1 result** (16,000 training images, 1,000/country; 33.4 min, ~66 s/epoch, GPU at 99%):

| Metric (validation, best epoch = 27) | Value |
|---|---:|
| Accuracy | **47.8%** |
| Top-3 accuracy | **72.4%** |
| Macro-F1 | **0.474** |
| Chance | 6.25% |

The result is above the guess made before training (20–35%).

**Learning curves** (`learning_curves.png`):
- Train and validation move together the whole time (at the end, train 47.5% and validation 47.7%): **no overfitting**.
- Validation is sometimes above train because the train metric is measured with augmentation and dropout on, and averaged over the whole epoch.
- The final plateau comes from the learning rate reaching zero, not from a model limit. **Hypothesis:** the model *underfits* (small and/or under-trained); more epochs, a larger network or more data (P2) should help.

**Per-country accuracy** (`per_country_val.csv`):

| Country | Acc. | Country | Acc. | Country | Acc. | Country | Acc. |
|---|---:|---|---:|---|---:|---|---:|
| ZA | 66% | NZ | 61% | AR | 49% | US | 40% |
| AU | 66% | GB | 49% | CA | 46% | FR | 39% |
| TH | 63% | RU | 49% | TR | 45% | ES | 34% |
| JP | 62% | | | BR | 42% | MX | 33% |
| | | | | | | PT | **24%** |

**Confusion matrix** (`confusion_matrix_val.png`): errors follow geography.
- North America: US → CA 15%, CA → US 16%.
- Latin America: MX, BR and AR are confused with each other (6–11%).
- Iberia and the Mediterranean: PT → ES 14%, FR 10%, TR 10%; ES → PT 11%, TR 11%, FR 10%.
- Cold landscapes: RU → CA 9%.
- Left-hand traffic: NZ → GB 9%, GB → NZ 8%, JP → GB 7%.
- Surprise: AU and NZ are confused only 6% each way; NZ is more often confused with GB.

**Comments and hypotheses:**
- **The 5 best countries are all left-hand-traffic countries outside Europe** (ZA, AU, TH, JP, NZ), and confusions among left-hand-traffic countries suggest that the driving side works as a clue (it narrows 16 options down to 6). Alternative or complementary explanation: distinctive landscapes (arid AU/ZA, tropical TH vegetation, yellow/orange JP markings). **Not proven**; the flip test planned in the extensions would tell.
- **Portugal is the worst (24%)** because of its similarity with ES, FR and TR, not because of missing data (P1 is balanced: 1,000 images per country).
- The baseline does its job: the pipeline is reliable, the errors make sense and there is a reference number (**47.8%**) for the pretrained models.

**Baseline Grad-CAM (2026-11-14)** (`scripts/gradcam_examples.py`; `gradcam_mean.png` and `gradcam_examples.png` in the run folder). Map of the predicted country from the last convolutional block (14×14), on validation:
- **Mean map over the 8,000 images:** importance concentrates on the **lower-central band** (road, markings and shoulder), peaking slightly left of center. By image third: sky/top **20%**, middle **37%**, bottom **43%**. The sky is barely used.
- **Examples (2 per country):** most maps fall on **road markings** (center and side lines), the **tree line/vegetation on the horizon** and **poles**.
- **Possible shortcut:** the two most confident predictions of the sample (RU → RU at 98% and 91%) focus on a **horizontal band at the bottom** that looks like the car dashboard/hood. **Hypothesis:** the model links the visible dashcam/car type to Russia. Small sample (32 images): to be confirmed, e.g. by measuring the importance of the bottom band per country.
- No dashcam text overlay appeared in the sample; that shortcut hypothesis remains open.
- The peak left of center matches the position of the road center line in right-hand-traffic countries (most of the 16). **Hypothesis** to examine with the flip test.
- Limit: at 14×14 resolution the map shows regions, not fine objects (it cannot show that the model "reads" signs).

### 2.2 Stage 5 — Pretrained models (2026-11-14)

**Protocol** (fixed before the results): frozen encoder, embeddings extracted once (`scripts/extract_embeddings.py`), linear classifier (`scripts/train_linear_probe.py`: standardization + multinomial logistic regression, regularization C chosen on validation) trained on P1 (16,000) and evaluated on validation (8,000). Selection rule: highest accuracy; difference < 1 p.p. → the lighter model.

**EfficientNet-B0 (ImageNet) + linear classifier:** 1,280-dimensional embeddings; extraction of the 24,000 images in ~1 min.

| C | Train acc. | Validation acc. |
|---:|---:|---:|
| 0.001 | 57.3% | 44.6% |
| **0.003** | 64.7% | **45.8%** |
| 0.01 | 71.3% | 44.7% |
| 0.03 | 75.8% | 42.4% |
| 0.1 | 79.3% | 40.4% |
| 1 | 83.8% | 37.7% |

Best (C = 0.003): accuracy **45.8%**, top-3 **71.4%**, macro-F1 **0.456**, i.e. **below the baseline trained from scratch (47.8%)**. With less regularization the classifier memorizes the training set (up to 84%) and gets worse on validation. **Interpretation (hypothesis):** ImageNet embeddings describe objects (animals, vehicles, tools), not country clues (vegetation, markings, road style); a small CNN trained for the task extracts more useful clues than a frozen generic encoder. Per country, same order as the baseline: TH/JP/AU/ZA/NZ on top (55–59%), PT/FR/ES at the bottom (32–34%).

**StreetCLIP + linear classifier:** 768-dimensional embeddings (CLIP shared image/text space); extraction at ~28 images/s (24,000 images in ~14 min; 1.7 GB of GPU memory).

| C | Train acc. | Validation acc. |
|---:|---:|---:|
| 0.001 | 91.9% | 90.1% |
| 0.003 | 93.2% | 90.6% |
| **0.01** | 95.4% | **90.7%** |
| 0.03 | 97.1% | 90.4% |
| 0.1 | 98.6% | 89.6% |
| 1 | 99.8% | 88.2% |

Best (C = 0.01): accuracy **90.7%**, top-3 **98.6%**, macro-F1 **0.907**: **+42.9 points over the baseline**. The result is stable over the whole range of C (88–91%).

**StreetCLIP zero-shot** (`scripts/zero_shot_streetclip.py`; no training on our data, labels = country names): accuracy **84.3%**, top-3 **97.2%**, macro-F1 **0.842**. The linear classifier trained on P1 adds +6.4 points (error rate 15.7% → 9.3%, ~40% fewer errors), mainly on the countries where zero-shot is weak: PT 56% → 79%, AR 69% → 89%, ES 67% → 75%.

**Per-country accuracy (StreetCLIP + linear):**

| Country | Acc. | Country | Acc. | Country | Acc. | Country | Acc. |
|---|---:|---|---:|---|---:|---|---:|
| TH | 97% | JP | 96% | CA | 91% | AR | 89% |
| AU | 97% | NZ | 96% | US | 90% | BR | 88% |
| ZA | 96% | RU | 95% | MX | 90% | FR | 88% |
| GB | 96% | | | TR | 89% | PT | 79% |
| | | | | | | ES | **75%** |

**Remaining confusions** (`confusion_matrix_val.png`): almost only between neighbours: **ES ↔ PT** (12% and 11%), **US ↔ CA** (5% and 6%), **FR ↔ ES** (6% each way). The rest of the matrix is nearly diagonal.

**Main model choice (fixed rule):** StreetCLIP + linear (90.7%) vs EfficientNet-B0 + linear (45.8%): a 44.9-point difference, far above the 1-point threshold. **Chosen: StreetCLIP + linear classifier.**

**Caveats and comments:**
- **Possible pretraining overlap:** StreetCLIP's pretraining data is not disclosed. If it includes Mapillary photos, some of our validation (and test) images may have been seen during pretraining, which would inflate the numbers. This cannot be checked. A zero-shot accuracy of 84% is consistent both with a genuinely strong model and with some overlap.
- C and the model were selected on validation, so the validation number is likely slightly optimistic. The test set will give the final value.
- The huge gain of StreetCLIP over EfficientNet shows that **pretraining specific to geolocation** is what matters, not pretraining as such.
- There is still room for improvement on the hard pairs chosen on purpose (ES × PT, US × CA).
- **Capture date check (2026-11-14):** looking for signs of memorization, accuracy was compared by capture year. OSV-5M ends on 2022-12-31, so there are no photos taken after StreetCLIP was released. Before 2022: 90.7% (±0.7, n = 7,521); 2022: 90.2% (±2.7, n = 479). No difference, but **inconclusive** (the pretraining cut-off date is unknown). A definitive test would need new (post-2023) Mapillary photos.

**StreetCLIP heatmaps (2026-11-14)** (Grad-CAM adapted to ViT):
- The first version was almost empty, with isolated dots in the sky. Measured: about **3 tokens per image with a norm 10–20× the median**, in all late layers, a known behaviour of large ViTs (*Vision Transformers Need Registers*, Darcet et al., 2023). They dominated the normalization.
- Fixes: set tokens with norm > 3× the median to zero and smooth the map (Gaussian of ~1 patch). The result shows readable regions.
- The PyTorch version of the model reproduces the scikit-learn classifier (same country on 16/16 images; maximum probability difference 0.3 p.p., due to 16-bit precision). Computing gradients from the last block only reduced GPU memory from 10.2 GB to 1.6 GB.
- **Qualitative impression (hypothesis, few images):** StreetCLIP highlights the **roadside** (vegetation, buildings, poles, walls, horizon) more, while the baseline mostly highlighted the asphalt, markings and hood. To be confirmed quantitatively, e.g. with the mean map per image third used for the baseline.

**Photos from another source (2026-11-15)** (photo mode of the web game, StreetCLIP + linear): 4 Google Street View screenshots, 2 from Japan, 1 from Canada and 1 from South Africa, were all classified correctly. An anecdotal check, not a metric (4 images, chosen by hand), but a first sign that the model is not limited to Mapillary dashcam photos.

### 2.3 Stage 6 — Balancing experiment and learning curve (2026-11-18)

**Setup** (protocol in PROJECT.md §2 and §4): 3 training draws per configuration (sampling seeds 42, 43, 44; seed 42 = the original P1 and `train_exp_a`), validation fixed. StreetCLIP embeddings of all draws extracted on the DCE (RTX 3080 10 GB, ~103 images/s; the seed-42 B draw gives exactly the stage 5 result, 90.7%). Linear classifier as in stage 5, C chosen on validation for every run. Mean ± standard deviation over the 3 draws. Run folders `outputs/runs/2026-11-18_probe_streetclip_dce_*`, summary in `outputs/stage6/`.

**Balancing, StreetCLIP + linear classifier (validation):**

| Configuration | Accuracy | Top-3 | Macro-F1 |
|---|---:|---:|---:|
| A — proportional | 87.9% ± 0.2 | 98.0% | 0.879 ± 0.002 |
| A + prior correction | 89.9% ± 0.2 | 98.3% | 0.899 ± 0.002 |
| B — balanced | **90.7% ± 0.1** | **98.6%** | **0.907 ± 0.001** |

- Training on A costs **2.8 points**. The prior correction recovers **2.0** of them (prior bias); the remaining **0.8** is the cost of seeing fewer images of the rare countries, which no correction can recover.
- The variation between draws (0.1–0.2 points) is much smaller than these differences, so the ranking B > A + correction > A holds for every draw. (The absolute values still carry the ±1.1-point margin of a validation set of 8,000 images; the three configurations are compared on the same images.)

**Per country (accuracy, mean over the 3 draws):**

| | AR | AU | BR | CA | ES | FR | GB | JP | MX | NZ | PT | RU | TH | TR | US | ZA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 78 | 96 | 93 | **72** | 74 | 92 | 95 | 97 | 84 | 91 | **69** | 95 | 96 | 83 | **98** | 94 |
| A + correction | 85 | 96 | 89 | 89 | 72 | 88 | 95 | 96 | 88 | 94 | 77 | 94 | 96 | 89 | 92 | 95 |
| B | 87 | 96 | 89 | 92 | 74 | 88 | 96 | 96 | 89 | 96 | 80 | 94 | 97 | 90 | 90 | 96 |

- The prior mostly acts on the hard pairs: with 42% of the training images from the US, the US reaches 98% but **Canada drops to 72%** (92% in B). The correction brings Canada back to 89%.
- The countries with the fewest images in A gain the most from balancing: AR (231 images in A) 78 → 87%, PT (287) 69 → 80%, TR (244) 83 → 90%. Countries with more images in A than in B (US, FR, BR) lose a few points in B: the trade-off a uniform game wants.

**Learning curve, StreetCLIP + linear classifier (balanced B draws, nested 10 ⊂ 50 ⊂ 200 ⊂ 1,000 images per country):**

| Images per country | 0 (zero-shot) | 10 | 50 | 200 | 1,000 | 2,000 (P2) |
|---|---:|---:|---:|---:|---:|---:|
| Validation accuracy | 84.3% | 82.0% ± 1.7 | 87.3% ± 0.3 | 89.1% ± 0.1 | 90.7% ± 0.1 | 91.4% (1 draw) |

- With only **10 images per country the linear classifier is below zero-shot** (82.0% vs 84.3%), with a large spread between draws: so few examples do not beat the text labels. From 50 images on, training is better than zero-shot.
- Gains shrink but do not stop: +5.3 points from 10 to 50, +1.8 from 50 to 200, +1.6 from 200 to 1,000 (each step ×4–5 images). The curve is still rising at 1,000. **Hypothesis:** larger sets (P2, P3) would add roughly 1–2 points per ×5 images.
- **P2 point (2026-11-21):** with 2,000 images per country (P2, seed-42 queue, contains P1; embeddings extracted on the DCE) the classifier reaches **91.4%** (top-3 98.9%, macro-F1 0.914), +0.7 points over 1,000, with the same C (0.01; training accuracy 94.5%). A single draw, justified by the ± 0.1 spread between draws at 1,000. The gain matches the slope of the previous step (+1.6 points from 200 to 1,000, i.e. ≈ +0.7 per doubling): accuracy grows roughly linearly with the **logarithm** of the number of images. **Extrapolation (hypothesis):** P3 (5,000) ≈ 92.3%, P4 (10,000) ≈ 93%, so each further point costs several times more images. Per country, the largest gains are BR (+3.0), PT (+2.6), FR (+2.0) and TR (+1.6); ES does not improve (74%, still the hardest country); per-country changes below ~3 points are within the noise of 500 images. Run folder `outputs/runs/2026-11-21_probe_streetclip_dce_p2/`.
- In one draw (seed 44, 50 per country) the best C was the smallest of the grid (0.001): the grid edge, with little effect on the curve.
- Chart: `outputs/stage6/learning_curve.png`.

**Balancing, baseline CNN (secondary comparison, validation):** same draws, same configuration as stage 4 (`configs/baseline_cnn.yaml`, 30 epochs), each run uses its sampling seed as training seed; trained on the DCE (RTX 3080, ~15 min per run). Run folders `outputs/runs/2026-11-18_cnn_{a,b}_s{42,43,44}/`. The seed-42 B run gives 47.8%, the same as the stage 4 baseline on the laptop.

| Configuration | Accuracy | Top-3 | Macro-F1 |
|---|---:|---:|---:|
| A — proportional | 31.5% ± 1.7 | 57.7% | 0.268 ± 0.025 |
| A + prior correction | 41.7% ± 2.1 | 67.8% | 0.408 ± 0.022 |
| B — balanced | **47.6% ± 0.7** | **72.5%** | **0.473 ± 0.007** |

Per country (accuracy, mean over the 3 draws):

| | AR | AU | BR | CA | ES | FR | GB | JP | MX | NZ | PT | RU | TH | TR | US | ZA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 5 | 64 | 38 | **0** | 14 | 51 | 36 | 70 | **0** | 7 | **0** | 55 | 40 | 2 | **91** | 29 |
| A + correction | 27 | 66 | 36 | 36 | 32 | 42 | 39 | 65 | 22 | 42 | 15 | 56 | 56 | 27 | 49 | 58 |
| B | 49 | 65 | 38 | 45 | 33 | 36 | 46 | 63 | 34 | 62 | 26 | 50 | 63 | 46 | 40 | 67 |

- Same ranking as StreetCLIP (B > A + correction > A, in every draw), but the effect is **about 6 times larger**: A costs **16.1 points**, the prior correction recovers **10.2**, and **5.9** remain.
- Trained on A, the CNN almost always answers the majority class: the US (42% of the training images) reaches 91%, while Canada, Mexico and Portugal fall to 0% and Argentina, New Zealand and Turkey to 2–7%. The correction removes most of this bias (US 91 → 49%, Canada 0 → 36%).
- **Interpretation (hypothesis):** the remaining 5.9 points (0.8 for StreetCLIP) come from the features. StreetCLIP's features are fixed and were learned beforehand on many countries, so a rare country only needs enough images for the linear layer. The CNN learns its features from the training set itself, and in A the clues of the rare countries are learned from a few hundred images. No correction of the scores can recover that.
- The spread between draws is larger in A (± 1.7–2.1) than in B (± 0.7): with a few hundred images per rare country, the draw matters more.

### 2.4 Stage 7 — CNN ablation study (2026-11-21)

**Setup** (list fixed in PROJECT.md §2): one change at a time with respect to the baseline (`configs/baseline_cnn.yaml`), all on P1 with training seed 42, 30 epochs, one run each, on the DCE (RTX 3080). The reference is the stage 6 run `cnn_b_s42` (same images, same seed). **Random variation:** the 3 B runs of stage 6 differ by ± 0.7 points (standard deviation), so differences below ~1.5 points are not conclusive. Run folders `outputs/runs/2026-11-21_abl_*/`.

| Change (one at a time) | Accuracy | Difference | Top-3 | Macro-F1 | Best epoch | Training accuracy |
|---|---:|---:|---:|---:|---:|---:|
| **Learning rate schedule: one-cycle** (was cosine) | **58.0%** | **+10.2** | **80.4%** | **0.579** | 30 | 65.3% |
| Learning rate 0.0003 (was 0.001) | 52.7% | +4.9 | 76.4% | 0.525 | 30 | 54.5% |
| Dropout 0 (was 0.3) | 50.9% | +3.1 | 74.8% | 0.506 | 30 | 55.4% |
| 5 convolutional blocks (4.72 M parameters) | 50.6% | +2.8 | 74.8% | 0.505 | 29 | 54.9% |
| No colour jitter | 49.7% | +1.8 | 74.0% | 0.494 | 29 | 52.1% |
| Batch size 128 (was 64) | 49.7% | +1.9 | 74.0% | 0.495 | 29 | 50.8% |
| Learning rate 0.003 | 48.0% | +0.2 | 72.6% | 0.477 | 29 | 48.5% |
| *Reference (`cnn_b_s42`)* | *47.8%* | — | *73.1%* | *0.474* | *28* | *47.1%* |
| Constant learning rate | 46.6% | −1.2 | 71.4% | 0.464 | 28 | 49.8% |
| Batch size 32 | 46.1% | −1.7 | 71.1% | 0.456 | 29 | 44.9% |
| Dropout 0.5 | 44.8% | −3.0 | 70.5% | 0.442 | 29 | 42.6% |
| Horizontal flip | 42.6% | −5.2 | 67.4% | 0.419 | 30 | 43.3% |
| 3 convolutional blocks (0.29 M parameters) | 39.1% | −8.8 | 63.8% | 0.376 | 30 | 36.7% |
| No BatchNorm | 9.2% | −38.6 | 23.9% | 0.058 | 30 | 8.3% |

*Training accuracy* is measured during the best epoch, with dropout and augmentation active, so it underestimates the accuracy of the final weights on the training images.

- **The baseline underfits.** Its training accuracy (47%) is the same as on validation and the best epoch is almost always one of the last ones: the model was still improving when training stopped. Consistently, every change that **reduces regularization or speeds up learning helps** (no dropout, more capacity, larger batch, lower noise from colour jitter, one-cycle), and every change that **adds regularization hurts** (dropout 0.5, batch size 32, flip, fewer blocks). Only the one-cycle run starts to show a gap between training and validation (65 vs 58%).
- **One-cycle schedule (+10.2 points)**, the largest effect: the learning rate starts at 1/25 of its maximum, rises to 0.001 during the first 30% of the steps, then decays to almost zero (Smith & Topin, 2019); it also varies Adam's β1 between 0.85 and 0.95. The average learning rate is about the same as with the cosine schedule, so the gain comes from its shape; which part matters (the warm-up or the β1 cycle) was not tested.
- **Learning rate:** 0.0003 is better than 0.001 (+4.9), while 0.003 gives the same as 0.001. **Hypothesis:** together with the one-cycle result (which starts at 0.00004), this suggests that 0.001 is too high at the very start of training; not tested directly.
- **Depth:** 3 blocks (0.29 M parameters) lose 8.8 points, 5 blocks (4.72 M) gain 2.8. This ablation also changes the number of parameters (×0.25 and ×4), so it measures depth and size together.
- **No BatchNorm: training failed.** The loss stayed at ln 16 ≈ 2.773 (a uniform guess among the 16 countries) for 25 epochs and only started to move at the end, when the cosine schedule had brought the learning rate close to zero. So this run does not measure how much BatchNorm helps a working network: it shows that, without it, this architecture does not train at a learning rate of 0.001 (a negative result; a lower learning rate was not tested).
- **No colour jitter:** +1.8 points (borderline) and epochs 22% faster (22.6 vs 29 s): the jitter is computed on the CPU and was the slowest part of the data loading.

**Horizontal flip and the driving-side clue.** The flip mirrors left-hand traffic into right-hand traffic, so it was expected to remove the driving-side clue, but it also acts as a regularizer, which alone hurts this underfitting model. To separate the two effects, the validation errors were split by driving side (our table in `configs/countries.yaml`: 6 left-hand and 10 right-hand countries):

| Model | Accuracy | Predicted country with the right driving side | Errors to the other driving side | Errors to the same driving side |
|---|---:|---:|---:|---:|
| CNN reference (3 seeds) | 46.8–48.2% | 80.7–81.5% | 1,483–1,543 | 2,648–2,713 |
| CNN, dropout 0.5 | 44.8% | 79.8% | 1,617 | 2,799 |
| **CNN, horizontal flip** | 42.6% | **72.7%** | **2,184** | 2,408 |
| CNN, one-cycle | 58.0% | 85.8% | 1,138 | 2,224 |
| StreetCLIP + linear (B, seed 42) | 90.7% | 97.9% | 167 | 573 |

(A random guess would give the right driving side 53% of the time.)

- Dropout 0.5 loses almost as much accuracy as the flip, with the **same split of errors** as the reference. The flip instead increases errors to the other driving side by **45%** (≈ 2,180 vs ≈ 1,520), while errors to the same driving side **decrease**. So the loss comes from the driving-side clue, not from regularization: **the CNN uses the driving side** (or something tied to it, such as the side of the road the camera sees). This is a first stage 9 result; the test-time flip test (flipping only the validation images) is still to do.
- **StreetCLIP has almost solved the driving side:** only 167 of its 8,000 predictions (2.1%) are on the wrong side, and 77% of its errors stay within the same driving side (ES×PT, US×CA, AU×NZ). Consequence for stage 10a: giving StreetCLIP the true driving side as an oracle clue can add **at most 2.1 points**; the clues that could still help are those that separate countries with the same driving side (climate, vegetation, language).

**Closing runs (2026-11-21):** the two changes that helped most without changing the model size, combined (one-cycle schedule + dropout 0), P1, seed 42 (`jobs/stage7_combined.sbatch`; run folders `outputs/runs/2026-11-21_cnn_combined_{30,60}ep/`).

| Run | Accuracy | Top-3 | Macro-F1 | Best epoch | Training accuracy (best epoch) |
|---|---:|---:|---:|---:|---:|
| One-cycle alone, 30 epochs (ablation) | 58.0% | 80.4% | 0.579 | 30 | 65.3% |
| One-cycle + dropout 0, 30 epochs | 59.6% | 80.9% | 0.595 | 28 | 71.8% |
| **One-cycle + dropout 0, 60 epochs** | **62.4%** | **83.0%** | **0.624** | 55 | 91.6% |

- Removing dropout on top of one-cycle adds +1.6 points (borderline, one seed): the two gains do not simply add up (+10.2 and +3.1 separately).
- **60 epochs add +2.8 points, but the model now overfits:** 91.6% on the training images against 62.4% on validation. The baseline went from underfitting (47% / 48%) to a 29-point gap, so with this schedule the CNN is now limited by its 16,000 training images rather than by the training length; regularization or more data (P2) would be the next levers. Not pursued: the CNN is a secondary model.
- Per country (60 epochs): TH, JP, ZA 75–76% at the top; ES 45% and PT 49% at the bottom, the same order as the baseline. The driving side is predicted correctly 87.4% of the time (1,008 errors to the other driving side, 2,002 within the same side).
- **The 60-epoch run (62.4%) is the CNN used in stages 9–10** (rule fixed beforehand: the better closing run). It was chosen on validation with one seed, so its validation accuracy is slightly optimistic.

### 2.5 Stage 8 — StreetCLIP fine-tuning (2026-11-21)

**Code (2026-11-21):** `scripts/finetune_streetclip.py`, model in `src/geoguessr_classifier/finetune.py`, options in `configs/finetune_streetclip.yaml`. Only the StreetCLIP image tower is loaded, in FP32; the last `unfreeze_blocks` of its 24 transformer blocks, the final layer norm, the projection and the classification head are trained, with mixed precision. The frozen blocks run without a backpropagation graph. The head can start from the trained linear classifier (StandardScaler + logistic regression folded into one linear layer). Only the trained parameters are saved.

**Equivalence checks (laptop):** on random inputs, the module's embedding is identical to StreetCLIP's `get_image_features` (maximum difference 0.0), and the folded head reproduces the scikit-learn classifier (maximum score difference 5·10⁻⁷, same predictions).

**Short check run on the laptop** (RTX 3050 6 GB; P1, last 4 blocks, batch size 8, 20 steps; `outputs/runs/2026-11-21_ft_check_laptop/check_report.json`):
- 51.2 M of the 304.3 M parameters are trained (69 tensors), and all 69 receive a gradient;
- a frozen tensor (block 0) is unchanged after training, a tensor of the first unfrozen block (block 20) and the head moved;
- a checkpoint (205 MB) reloaded into a new model gives identical scores (maximum difference 0.0);
- peak GPU memory 2.8 GB at batch size 8; 19 images/s, i.e. ~14 min per P1 epoch on the laptop;
- accuracy on the first 512 validation images: 90.0% before training (the linear-probe accuracy, as expected with the head started from the probe), 88.5% after 20 noisy steps of 8 images (within the ±2.6-point margin of 512 images).

**Check run on the DCE** (job `stage8_check.sbatch`, RTX 3080 10 GB on sh18; P1, last 4 blocks, batch size 32, 30 steps; head started from a probe retrained on the cluster, 90.7% on validation as on the laptop; whole job 1 min 49 s):
- **peak GPU memory 5.9 GB** of 10.3 GB; **77 images/s**, i.e. ~3.5 min per P1 epoch (~7 min per P2 epoch);
- all 69 trainable tensors receive a gradient; the frozen block is unchanged; the checkpoint round trip is exact;
- accuracy on the first 512 validation images: 90.0% before, 93.0% after 30 steps (a first sign, within the ±2.6-point margin).
- Memory model from the two check runs (peak = fixed part + batch size × per-image part): about 1.8 GB fixed and 0.13 GB per image with 4 blocks, i.e. ~0.03 GB per image per unfrozen block. Estimates at batch size 32: 6 blocks ≈ 8.3 GB (fits), 8 blocks ≈ 10.7 GB (does not fit a 10 GB card without a smaller batch or recomputing activations).

**Fine-tuning on P2** (job `stage8_finetune.sbatch`, RTX 3080 10 GB on sh18, whole job 2 h 22; P2 = 2,000 images per country; batch size 32, 5 epochs, warmup + cosine learning rate, head learning rate 1e-4, random 336 px crop; head started from the linear classifier of P2, retrained on the cluster: C = 0.01, 91.4%; best epoch kept):

| Configuration | Unfrozen blocks | Backbone learning rate | Trained parameters | Accuracy | Top-3 | Macro-F1 | Best epoch | Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Linear classifier (starting point) | 0 | — | 12 k | 91.4% | 98.9% | 0.914 | — | seconds |
| A | 4 | 1e-5 | 51.2 M | 93.2% | 99.1% | 0.932 | 5 | 45 min |
| B | 6 | 1e-5 | 76.4 M | 93.4% | 99.1% | 0.934 | 5 | 50 min |
| C ★ | 4 | 3e-5 | 51.2 M | **93.4%** | **99.1%** | **0.934** | 5 | 45 min |

Validation accuracy per epoch (epoch 0 = before training, i.e. the linear classifier):

| Configuration | 0 | 1 | 2 | 3 | 4 | 5 | Training accuracy, epoch 5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 91.4 | 91.0 | 91.2 | 92.4 | 93.0 | 93.2 | 99.5 |
| B | 91.4 | 90.4 | 90.4 | 92.5 | 93.3 | 93.4 | 99.7 |
| C | 91.4 | 89.0 | 90.0 | 91.6 | 93.1 | 93.4 | 99.7 |

- **Fine-tuning adds about 2 points over the linear classifier on the same images** (+1.7 to +2.0). Before training, all three runs give the accuracy of the linear classifier (91.41% vs 91.39% for scikit-learn: 2 images out of 8,000 change with the folded head and mixed precision), which confirms the head initialization on the cluster.
- **The three configurations are tied:** the spread (0.25 points) is below the standard error of one accuracy measured on 8,000 images at 93% (about 0.3 points; one training seed each). In this range, neither the number of unfrozen blocks (4 vs 6) nor the backbone learning rate (1e-5 vs 3e-5) matters; what matters is adapting the encoder at all.
- **Fine-tuning on 2,000 images per country reaches what the linear classifier would need about 5× more images for:** the learning curve extrapolates the linear classifier to ≈ 93% at 10,000 images per country (P4, §2.3; hypothesis, the point was not measured).
- **The best epoch is always the last one,** with validation accuracy still rising, while training accuracy reaches 99.5–99.7%: the model almost memorizes its 32,000 training images and still improves on validation as the learning rate decays. More epochs or more data (P3) might add a little (hypothesis, not tested).
- **Dip at the start:** the validation loss rises at epoch 2 in all three runs (learning rate near its maximum); B and C even fall below the starting point (C: 89.0% after epoch 1) before recovering as the cosine schedule lowers the learning rate. The higher learning rate (C) gives the deepest dip.
- **Per country, the gain comes from the hard countries.** Accuracy (%), the linear classifier vs A / B / C:

| Country | Linear classifier | A | B | C | Mean gain |
|---|---:|---:|---:|---:|---:|
| ES | 74.0 | 81.6 | 81.8 | 83.2 | **+8.2** |
| PT | 81.8 | 87.8 | 86.4 | 88.0 | **+5.6** |
| AR | 89.0 | 93.0 | 94.6 | 95.0 | **+5.2** |
| CA | 91.2 | 94.0 | 95.0 | 94.8 | +3.4 |
| MX | 89.6 | 92.4 | 92.8 | 92.6 | +3.0 |
| US | 90.8 | 91.2 | 91.2 | 89.6 | ≈ 0 |
| FR | 89.6 | 89.6 | 89.2 | 90.0 | ≈ 0 |

  The ES, PT and AR gains repeat in all three runs and are well above the standard error of 500 images per country (about 1.6 points at 85%); the countries already above 96% (TH, AU, ZA, JP, GB) stay where they were.
- **Errors, linear classifier vs C (paired, same 8,000 images):** 689 → 527 errors (−24%); C corrects 310 errors of the linear classifier but makes 148 new ones, so fine-tuning changes many predictions, not only the hard ones. The Spain–Portugal confusion falls from 113 to 71 images (both directions); Canada → US falls from 32 to 17, but US → Canada rises from 23 to 33. Spain–France (54 → 50) and Spain–Turkey (41 → 43) do not change: they remain the main confusions with Spain–Portugal.
- **Choice: configuration C is the fine-tuned model of stages 9–10** (decided 2026-11-21). Since the three are tied, the criterion is cost: C trains as fast as A and needs less memory and a smaller checkpoint than B (205 vs 293 MB), and it has the highest accuracy. It was chosen on validation with one seed, so its validation accuracy is slightly optimistic. The trained parameters (`best_trainable.pt`) stay on the DCE; the laptop copies hold everything else.
- Speed: ~8.5 min per P2 epoch with 4 blocks, ~9.4 min with 6 blocks (training and validation together; ~75 training images/s with 4 blocks, as in the check run).

### 2.6 Stage 9 — Which clues each model uses (2026-11-22)

**Code (2026-11-21; protocol in PROJECT.md §6.3):** `configs/clue_study.yaml` (run folders of the three models, segmentation model, the 9 clue groups), `src/geoguessr_classifier/clue_models.py` (the three models behind one interface, each with its own preprocessing; the frozen StreetCLIP is the stage 8 model with the P2 linear classifier folded into its head), `scripts/flip_test.py` (9.1), `scripts/segment_images.py` (9.2), `scripts/extract_embeddings.py` extended to the CNN (256 numbers after pooling) and the fine-tuned StreetCLIP (768), job `stage9_flip_segment.sbatch`.

**Laptop checks:**
- **Loading:** the CNN embeddings of validation followed by its final layer give 62.39%, its recorded accuracy. The fine-tuned loading path was checked with a checkpoint holding the *untrained* weights (pretrained blocks + head folded from the linear classifier): it reproduces the frozen model exactly (maximum logit difference 0.0 on 16 photos). The real C checkpoint is only on the DCE.
- **Flip test, quick run** (first 20 photos of each country, 320 photos; not a result, the whole set runs on the DCE): CNN 60.3% → 46.3% on flipped photos, errors to the other driving side 46 → 104, 43% of predictions changed; frozen StreetCLIP 89.7% → 88.7%, errors to the other side 7 → 5, 2.5% of predictions changed.
- **Segmentation** (Mask2Former Swin-L, Mapillary Vistas; first 2 photos of each country). The model's image processor squashes photos into 384 × 384 squares, so the script resizes them itself with the aspect ratio kept. Input height 1024 vs 512 (photos are 512 px high): 95.3% of pixels get the same class (lowest photo 80.4%); thin objects benefit from 1024 (signs found in 6 vs 4 of the 32 photos), so **1024 is used**. 0.7 photos/s at batch size 1 on the laptop GPU, 3.9 GB of GPU memory (1.6 photos/s and 2.4 GB at 512). Visual check of 16 photos: roads, lane markings (white and yellow), poles, fences, sky and the camera car's hood are well delimited; one error: a dark dashboard seen through the windscreen is labelled as a vehicle instead of the camera car, so the camera car group misses part of the dashboards (limitation to keep in mind in 9.3). In these 32 photos the camera car is visible in 21 and covers 8.3% of the square the StreetCLIP models see on average.
- License: the model card gives "other"; the Mapillary Vistas training data are for non-commercial research use (CC BY-NC-SA), which a course project respects.

**9.1 Flip test (DCE, job 208412 on sh00, RTX 3080; whole validation set, 8,000 photos; run folder `outputs/runs/2026-11-21_flip_test/`):** on the original photos each model gives exactly its recorded accuracy.

| Model | Accuracy original → flipped | Right driving side predicted | Errors to the other side | Errors to the same side | Predictions changed |
|---|---:|---:|---:|---:|---:|
| CNN (60 epochs) | 62.4% → 45.7% | 87.4% → 67.9% | 1,008 → 2,567 | 2,002 → 1,779 | 43.1% |
| Frozen StreetCLIP + linear (P2) | 91.4% → 90.9% | 98.2% → 97.8% | 141 → 180 | 546 → 551 | 4.3% |
| Fine-tuned StreetCLIP (C) | 93.4% → 93.0% | 98.5% → 98.0% | 122 → 160 | 405 → 402 | 3.2% |

- **The CNN depends heavily on left/right asymmetries:** flipping costs it 16.7 points and multiplies its errors to countries with the other driving side by 2.5, confirming the training-flip ablation of stage 7 (§2.4) with a direct test-time measurement.
- **Both StreetCLIP models are almost insensitive to the flip** (−0.5 and −0.4 points; 3–4% of predictions change), although they get the driving side right 98% of the time. They must therefore recognise the countries from clues that a mirror does not change (vegetation, buildings, road surface, colours...), and the driving side is redundant for them. Hypothesis to check: CLIP-type pretraining with mirrored images would make the features nearly mirror-invariant.
- **Per country** (accuracy drop in points, CNN): TH 28.4, FR 27.4, GB 24.6, US 22.8, CA 21.8, NZ 21.8, JP 19.6, ES 17.8, AU 14.4, BR 14.2, MX 12.6, PT 12.4, ZA 10.6, AR 10.0, RU 7.8, TR 1.0. Left-hand (TH, GB, NZ) and right-hand countries (FR, US, CA) lose alike: the CNN depends on left/right asymmetries in general (side of the road seen by the camera, position of the centre line...), not only on recognising the driving side. For both StreetCLIP models every country changes by at most 2 points, within the noise of 500 photos.
- Embeddings for probing extracted in the same job (CNN: 1,400 images/s; fine-tuned StreetCLIP: 103 images/s). Segmentation of the 8,000 photos: 33.7 min (4.0 photos/s, 4.8 GB of GPU memory at batch size 1), masks 72 MB. Copied to the laptop on 2026-11-22 (flip test run, embeddings, segmentation with masks).

**9.2 Segmentation of the validation set:** the 32 example photos of the whole run (all from the US) are well segmented, including traffic signs, lane markings, hoods and vehicles. Mean share of the square the StreetCLIP models see: sky 34.9%, vegetation and terrain 26.7%, road 22.3%, buildings 6.7%, camera car 5.5%, vehicles 1.5%, lane markings 1.1%, poles 0.7%, signs 0.4%. Per country:
- **Russia shows the camera car most:** 13.7% of the square on average (twice the next country, NZ 7.5%), visible (> 0.5%) in 59% of its photos (JP 28%, AU 31%). This supports the dashboard shortcut suspected from the stage 5 Grad-CAM; the occlusion of the camera car group tests it.
- Japan has the most lane markings (2.2%), buildings (11.6%), poles (1.3%) and visible signs (52% of photos); Australia the most vegetation (35.5%) and road (28.1%) and the fewest signs (24% of photos).
- **Bug found and fixed (2026-11-22):** 12 of the 8,000 photos are not 512 px high landscape photos (portrait 512 × 972, 512 × 682, ...; two tiny ones, 160 × 120 and 144 × 176). The models resize the *shorter* side and crop a centred square, but the stage 9 code took the photo's height as the side of that square. The first occlusion run (job 208430) stopped on one of these photos, and the Grad-CAM and segmentation shares of these photos used a wrong region. Fixed with one function for the model's view square (`occlusion.view_box`), checked on the 12 photos; the segmentation shares were recomputed from the masks (7 photos change), and the occlusion and Grad-CAM runs are redone (job 208502). The two tiny photos' controls are up to 4 points smaller than their group (the 16-pixel block grid does not fit them exactly).

**Occlusion and Grad-CAM code, laptop checks (2026-11-21)** — `src/geoguessr_classifier/occlusion.py`, `scripts/occlusion_test.py` (9.3), `scripts/gradcam_groups.py` (9.4; the StreetCLIP Grad-CAM reaches the fine-tuned model through a small adapter), job `stage9_occlusion_gradcam.sbatch`. Fill colour: mean colour of the 8,000 validation photos, RGB (109, 120, 121). Checked on the 32 segmented photos above (2 per country; with 32 photos the margin is about ±15 points, so the numbers below only check the code and the method):
- The group and control versions look as intended (rendered for two photos); areas match (e.g. road 46.7% of the square vs 46.7% for its control). When a group covers more than half of the square, the control is smaller (sky 50.8% vs 49.2%: not enough pixels outside the sky).
- **Problem with the control for large groups.** For a large group the area-matched control must paint about the same area *outside* the group, i.e. most of the rest of the photo: frozen StreetCLIP keeps 87.5% with the sky hidden but 37.5% with its control (CNN: 53.1% vs 15.6%). The "effect" (control minus group) then only says that the rest of the photo matters more than the sky. With the control blocks placed anywhere in the square instead (group included), large controls still destroy the photo because many scattered grey blocks are themselves very disruptive (CNN: 3.1% with the sky control). For the small groups (lane markings, poles, signs, vehicles, camera car) both kinds of control give identical numbers.
- Consequence (decided 2026-11-21, PROJECT.md §6.3): the main measure becomes the **accuracy drop when the group is hidden**, compared between groups together with their area; the control is the reference for small groups only. The scripts report all three numbers (drop of the group, drop of the control, their difference).
- Raw drops on these 32 photos (indicative only): frozen StreetCLIP 90.6% → vegetation hidden 65.6%, buildings 78.1%, road 84.4%, sky 87.5%, camera car 90.6%; CNN 62.5% → vegetation 31.2%, road 37.5%, sky 53.1%, camera car 53.1%.
- Grad-CAM shares on the same photos (heatmap share / area share): CNN lane markings 2.5, road 1.4, camera car 1.4, sky 0.5; frozen StreetCLIP vegetation 1.6, buildings 1.5, poles 1.6, sky 0.6, camera car 0.5. Both models recover their recorded accuracy on these photos (62.5% and 90.6%, as in the occlusion run).
- Speed on the laptop: 32 photos × 19 versions in 0.5 min for StreetCLIP; the whole set on the DCE is estimated at about 1 h for the three models.

**9.3 Occlusion (DCE, job 208502 on sh18, RTX 3080, 1 h for the three models; whole validation set, 8,000 photos × 19 versions; run folder `outputs/runs/2026-11-22_occlusion_test/`):** each group is painted with the fill colour in the square the model sees, and the accuracy drop is measured on the photos where the group is present (> 0.5% of the square). Drops in percentage points; in brackets, the drop with the area-matched control (same area of 16-pixel blocks outside the group), the reference for the small groups only (see the laptop checks above).

| Group | Area when present | Photos with the group | CNN | Frozen StreetCLIP | Fine-tuned StreetCLIP |
|---|---:|---:|---:|---:|---:|
| Lane markings | 1.9% | 54.9% | **14.8** (2.2) | 4.9 (5.4) | 4.7 (4.2) |
| Road | 23.3% | 95.6% | 22.5 | 9.4 | 8.0 |
| Vegetation and terrain | 27.3% | 97.7% | **31.3** | **29.5** | **20.9** |
| Sky | 36.7% | 95.0% | 14.7 | 6.2 | 4.4 |
| Buildings | 9.8% | 67.6% | 7.7 (10.7) | 8.9 (7.2) | 6.2 (5.3) |
| Poles | 1.5% | 39.4% | 1.1 (1.6) | 4.2 (2.4) | 2.3 (2.9) |
| Signs | 2.1% | 16.1% | 0.7 (3.0) | 3.9 (4.1) | 1.7 (4.0) |
| Vehicles | 4.7% | 31.7% | 3.8 (6.9) | 2.6 (4.5) | 1.1 (3.4) |
| Camera car | 12.3% | 44.9% | 8.4 (23.2) | 2.8 (9.9) | 2.3 (7.3) |

- **Vegetation and terrain is the clue the StreetCLIP models need most.** The three large groups have similar areas, yet hiding vegetation and terrain costs the frozen model 29.5 points, against 9.4 for the road and 6.2 for the sky (which is larger). It breaks 34% of its correct predictions on these photos (fine-tuned: 24%). This matches the probing (9.5): their embeddings describe the landscape.
- **Lane markings are the CNN's specific clue.** Hiding 1.9% of the square breaks 27.5% of its correct predictions, against 2.2 points for the same area elsewhere. A paired comparison on the same 4,393 photos gives 790 photos wrong only with the markings hidden and 238 wrong only with the control (+12.6 points, binomial test p ≈ 10⁻⁶⁹). The lost predictions go mainly to JP, BR and US. With the flip test (9.1), this shows that the CNN reads the road layout: markings and left/right asymmetries.
- **The StreetCLIP models need no single small clue.** For lane markings, signs and vehicles, the drop equals or is below the control's. Poles and buildings matter a little for the frozen model (+1.8 points over the control each, p = 0.0002 and 0.0008), and this vanishes after fine-tuning (−0.6 and +0.9 points). The clues they look at (9.4) are redundant: when one is hidden, the others are enough.
- **The camera car shortcut exists only in the CNN.** For Russian photos with the camera car visible (295 of 500), the CNN falls from 76.6% to 59.0% when it is hidden, and the lost predictions spread over TR, CA, FR, AR and ES. Its Russian photos without the camera car reach only 52.7%. Mexico loses as much (10.6 points over all its photos). The StreetCLIP models lose 1.3–1.4 points on the same Russian photos. Those photos are also easier for them (96.9% vs 90.2% without the camera car, frozen model), so the difference lies in the photos themselves (region, camera), not in the hood.
- **Fine-tuning lowers the dependence on every group** (vegetation 29.5 → 20.9 points, road 9.4 → 8.0, sky 6.2 → 4.4, buildings 8.9 → 6.2): the 2 points gained in stage 8 come with a model more robust to hidden regions.
- **Per country (largest drops, all photos of the country):**
  - Vegetation, frozen StreetCLIP: US 54.2, MX 48.8, AR 47.6, AU 47.2; the smallest are BR 3.4, CA 7.6 and JP 9.2.
  - Road, frozen StreetCLIP: MX 25.8, AR 21.0, ES 17.0, TR 16.6 (road surface and its colour).
  - Lane markings, CNN: TH 17.6, NZ 14.0, CA 12.4, FR 12.2, GB 12.0.
  - Buildings: ES 13.6 points for the fine-tuned model.
- **Limitation: the grey fill pushes the CNN towards Portugal and Turkey.** With the sky hidden, 20.2% of its predictions become PT (6.2% expected). With the vegetation hidden, 24.5% become TR and 19.0% PT. With the scattered blocks of the large controls, up to 42% become TR. Its drops for the large groups therefore mix the loss of the clue with this bias; in Portugal, hiding the sky even *raises* its accuracy by 17.8 points. The small-group results do not suffer from it (the control has the same grey area, and the lost lane-marking predictions do not go to PT or TR). The StreetCLIP models shift much less (at most 15% of predictions to one country, BR with the vegetation hidden).
- The areas are measured on the StreetCLIP square; the CNN sees 87.5% of it (centre crop), so it sees slightly less of the bottom groups (camera car: 3.8% of its view vs 5.5%).

**9.4 Grad-CAM per clue group (same job, 4–5 min per model; run folder `outputs/runs/2026-11-22_gradcam_groups/`):** share of the heatmap of the predicted country on each group, divided by the group's share of the model's square ("enrichment": above 1, the model looks at the group more than its size explains). This run replaces the first one (job 208430) after the view-square fix: the numbers noted from the first run change by at most 0.01.

| Group | CNN | Frozen StreetCLIP | Fine-tuned StreetCLIP |
|---|---:|---:|---:|
| Lane markings | **2.41** | 1.45 | 1.63 |
| Road | 1.39 | 0.97 | 1.03 |
| Vegetation and terrain | 1.10 | 1.55 | 1.57 |
| Sky | 0.52 | 0.54 | 0.47 |
| Buildings | 1.25 | 1.65 | 1.79 |
| Poles | 1.27 | **1.93** | **2.09** |
| Signs | 1.08 | 1.79 | 1.74 |
| Vehicles | 1.21 | 1.04 | 0.96 |
| Camera car | 1.29 | 0.33 | 0.20 |

- **Where the models look agrees with occlusion for the main clues:** the CNN looks most at the lane markings, and the StreetCLIP models look at vegetation (41–42% of the heatmap for 27% of the area). All three look little at the sky. The StreetCLIP models avoid the camera car, and fine-tuning reduces it further (0.33 → 0.20).
- **Looking is not needing:** the StreetCLIP models look at poles, signs and buildings 1.7–2.1 times more than their size, but hiding any one of them costs about as much as its area-matched control (at most 1.8 points more; 9.3), although buildings cost up to 8.9 points in absolute terms. They are consulted, but each can be replaced by the other clues. Grad-CAM shows where the gradient is strong; occlusion measures what the decision needs.

**9.5 Probing of the embeddings (laptop, 2026-11-22; `scripts/probe_embeddings.py`, run folder `outputs/runs/2026-11-22_probing/`):** a linear classifier (standardisation + logistic regression, C chosen on a held-out 20% of P2, then refitted on all of P2) predicts an OSV-5M attribute from each model's embedding of P2; evaluated on validation. Values with fewer than 30 P2 photos are merged into one class. Baselines that only know the country: the most frequent value overall, and the most frequent value of the photo's **true country** (what perfect country recognition alone gives).

| Attribute | Majority | True country | CNN (256) | Frozen StreetCLIP (768) | Fine-tuned StreetCLIP (768) |
|---|---:|---:|---:|---:|---:|
| Climate zone (21 classes) | 22.4% | 60.0% | 46.4% | **70.7%** | **70.9%** |
| Land cover (10 classes) | 34.6% | 39.6% | 50.2% | **63.1%** | **62.9%** |

- **The StreetCLIP embeddings describe the place, not only the country:** they predict the climate zone 10.7–10.9 points and the land cover 23.3–23.5 points better than the true country alone, so they carry information that varies *within* countries (vegetation, terrain, landscape type).
- **The CNN encodes land cover** (+10.7 over the true country) but less climate than the true country gives, because its country recognition is weak: with its own predicted country the baseline is 44.6% (climate), and its probe adds only +1.8. Part of the gap may come from the smaller embedding (256 vs 768 numbers).
- **Fine-tuning neither removes nor adds this information** (70.7 → 70.9%, 63.1 → 62.9%): training the last 4 blocks for countries kept the description of the place.
- Macro-F1 is much lower (StreetCLIP: 0.51–0.52 climate, 0.32–0.35 land cover): the rare classes are poorly predicted. These attributes come from maps at the photo's coordinates (not from the photo), so part of the label may not be visible at all; probe accuracies are lower bounds of what is visible.

**Stage 9 summary — what each model uses:**
- **CNN (62.4%):** the road layout. It relies on lane markings (occlusion +12.6 points beyond the control, Grad-CAM 2.41) and on left/right asymmetries (flip −16.7 points), and on the camera car for Russia and Mexico. It is fragile to any grey patch, which pushes it towards Portugal and Turkey. Its embedding encodes land cover but less climate than its country recognition gives.
- **Frozen StreetCLIP + linear (91.4%):** the landscape. Vegetation and terrain is the clue it needs most (−29.5 points when hidden), and its embedding describes climate and land cover beyond the country. It looks at poles, signs and buildings, but each is redundant. It is insensitive to the mirror and ignores the camera car.
- **Fine-tuned StreetCLIP (93.4%):** the same clues with less dependence on each (vegetation −20.9 points; poles and buildings no longer matter alone), the same place information in its embedding, and even less attention on the camera car.
- The dashboard shortcut suspected in stage 5 (§4) exists, but only in the CNN; the driving side is used by the CNN and redundant for StreetCLIP.


### 2.7 Stage 10 — Clue injection (2026-11-22)

**10a Oracle clues (laptop, 2026-11-22; `scripts/oracle_clues.py`, run folder `outputs/runs/2026-11-22_oracle_clues/`):** the true value of a location attribute (one-hot) is appended to the model's embedding, and the linear classifier of the probing (standardisation + logistic regression, C chosen on a held-out 20%) is trained with and without it, then evaluated on the 8,000 validation photos. This is an upper bound on what a perfect detector of the clue could add, not a usable model.
- **Training photos:** the classifier is trained only on photos the model never saw: the CNN's on the 16,000 P2 photos outside P1 (its training set), frozen StreetCLIP's on all of P2 (32,000).
- **Attributes:** driving side from our country table; climate and land cover from the OSV-5M columns, with values that have fewer than 30 training photos merged.

| Classifier input | CNN | Frozen StreetCLIP |
|---|---:|---:|
| Image only | 63.0% | 91.4% |
| + driving side | 68.7% (+5.7) | 92.3% (+0.9) |
| + climate zone | 76.3% (+13.3) | 93.4% (+2.0) |
| + land cover | 65.1% (+2.1) | 91.6% (+0.2) |
| + all three | **82.9% (+19.9)** | **94.3% (+2.9)** |

Without the image, the attributes alone give: driving side 12.5% (it only splits the countries into 6 and 10), climate 38.5%, land cover 15.5%, all three 62.9%.

- **The hypothesis holds: a clue helps where the model has not learned it.** All three attributes add 19.9 points to the CNN but 2.9 to StreetCLIP. Image-only, the CNN's classifier (63.0%) matches its own output layer (62.4%). The three attributes alone (62.9%) are as good as the CNN's image, and the two together reach 82.9%: they carry largely different information.
- **Climate is the most useful clue:** +13.3 for the CNN and +2.0 for StreetCLIP (221 photos fixed, 58 broken). This holds even though StreetCLIP's embedding already predicts the climate zone 10.7 points better than the country alone (§2.6, 9.5). Part of the gain is the attribute giving the country away: climate alone gives 38.5%.
- **Driving side adds 0.9 points to StreetCLIP** (82 photos fixed, 10 broken), below the 2.1-point ceiling measured in stage 7 (§2.4); it adds 5.7 to the CNN.
- **Land cover adds almost nothing to StreetCLIP** (+0.2): its embedding already encodes it (probe 63.1% vs 39.6% for the country alone, §2.6).
- **Per country:**
  - StreetCLIP, all three attributes: the largest gains are on the countries with the most errors: PT +7.4 (climate alone +7.6, ES only +3.2), MX +6.0, AR +5.0, ES +4.6, TR +3.4; the countries above 96% gain at most 1.6.
  - CNN: PT +30.2, MX +29.8, FR +25.8; driving side helps it most in GB (+15.2), JP (+10.2) and TH (+9.6), three left-hand countries.
- **For scale,** the climate oracle adds as much to StreetCLIP as fine-tuning did (+2.0, stage 8). With all three true attributes the frozen model reaches 94.3%, above the fine-tuned C (93.4%), but only with information from the location.
- The fine-tuned C is left out (protocol): it was trained on all of P2, and no other labelled photos it never saw exist apart from validation.


**10b Multi-task code and laptop checks (2026-11-22):**
- **Code:**
  - `src/geoguessr_classifier/auxiliary.py`: reading and encoding of the attributes, dataset with the auxiliary targets, multi-task loss;
  - an optional `auxiliary` section in `scripts/train.py` and `scripts/finetune_streetclip.py`, which adds auxiliary heads on the CNN's 256 pooled numbers and on StreetCLIP's 768-number embedding;
  - job `stage10_multitask.sbatch`.
- **Attributes on the cluster:** the cluster has no raw OSV-5M CSV, so `scripts/export_location_attributes.py` writes the attributes of the P2 and validation photos to `data/manifests/location_attributes.csv` (40,000 photos, 1 MB; the values are identical to the raw CSV, checked).
- **The StreetCLIP auxiliary heads start at zero:** at first they send no gradient into the pretrained blocks, in the spirit of LP-FT. They are trained with the head's learning rate.
- **Without the auxiliary section both scripts behave as before:** the stage 9 CNN checkpoint loads unchanged, and a 1-epoch CNN run without the section trains normally.
- **CNN, 2 epochs on P0 with the auxiliary heads:** validation accuracy climate 21.5% → 23.7%, land cover 34.9% → 39.6%. The history, config and prior correction are written correctly.
- **Fine-tuning, 1 epoch on P0** (batch size 8 for the 6 GB laptop GPU; random country head, because the P2 probe is not contained in P0):
  - before training, the zero heads give the same output for every photo;
  - after one epoch: climate 58.0%, land cover 49.1%, country 86.3%;
  - the 4 auxiliary tensors are trained, and the checkpoint is written and reloaded.
- On P0 the targets have 16 (climate) and 8 (land cover) classes; more values pass the 30-photo threshold on P1 and P2.

**10b Multi-task results (DCE job 208605, RTX 3090, 3 h 06 min, 2026-11-22; comparison `scripts/summarize_stage10b.py`, run folder `outputs/runs/2026-11-22_stage10b_summary/`):** loss = country + 0.5 × (climate + land cover) during training; only the country output is evaluated and selects the best epoch. The CNN targets have 19 (climate) and 10 (land cover) classes on P1, the fine-tuning targets 21 and 10 on P2.

| Model | Without auxiliary heads | With auxiliary heads | Difference |
|---|---:|---:|---:|
| CNN, training seeds 42 / 43 / 44 | 62.4 / 61.9 / 62.5% (mean 62.3%) | 62.6 / 62.4 / 62.7% (mean 62.5%) | +0.3 (Welch's t-test p = 0.21) |
| Fine-tuned StreetCLIP, configuration C (1 run) | 93.4% | 93.2% | −0.2 (137 photos fixed, 155 broken; binomial p = 0.32) |

- **Multi-task training does not change the country accuracy of either model.** The CNN difference is within the noise between training seeds (the 3 runs without auxiliary heads already span 0.6 points), and on the fine-tuned model the paired test is far from significant. Macro-F1 and top-3 move as little (CNN macro-F1 0.623 → 0.626, top-3 82.7% → 82.5%; fine-tuned top-3 99.1% → 98.9%).
- **The auxiliary heads do learn their targets** (validation accuracy at the best epoch):
  - fine-tuned StreetCLIP: climate 73.4%, land cover 64.4%, against 70.9% and 62.9% for a linear probe of C's embedding (§2.6, 9.5; same classes). Training for the attributes made the embedding describe them a little better, without helping the country;
  - CNN: climate 49.5%, land cover 53.7% (the 3 seeds within 0.9 points); the probe of the CNN without auxiliary heads gave 46.4% and 50.2% (on P2 with 21 climate classes, so only roughly comparable).
- **Small regularising effect on the CNN:** with the auxiliary heads it fits its training photos slightly less (training accuracy at epoch 60: 90.8–91.6% vs 92.5–92.6%) and its validation loss is lower (1.284–1.288 vs 1.310–1.314), but the accuracy does not move. The fine-tuned model's training curves are almost identical to C's (validation loss 0.272 vs 0.251 at epoch 5).
- **Per country, no difference stands out from the noise** (500 photos per country: standard error about 2 points per run):
  - CNN (mean of 3 runs): the largest differences are ES +3.2, TR +2.2, CA −1.9 and RU −1.9; for ES the seeds overlap (49.2–51.8% vs 45.2–49.4%).
  - Fine-tuned StreetCLIP: PT +2.4, CA −2.4, AR −2.0, FR −2.0. The Spain–Portugal errors change direction (ES→PT 32 → 39, PT→ES 39 → 29), but their total stays (71 → 68).
- **Interpretation (hypothesis):** the oracle of 10a helps because it gives the classifier the true value at the photo's location, which the photo shows only partly. Multi-task training can only teach what the photo shows, and much of that repeats the country: the true country alone already predicts the climate zone at 60.0% (§2.6, 9.5). StreetCLIP's embedding already described climate and land cover beyond the country before multi-task training, so the extra supervision had little left to add; the CNN's heads stay weak (49.5% climate), so they pass little useful signal to its features.


**10c OCR coverage check (laptop, 2026-11-22; `scripts/ocr_coverage.py`, run folder `outputs/runs/2026-11-22_ocr_coverage/`):** EasyOCR 1.7.2 reads the 1,000 Spanish and Portuguese validation photos, enlarged 2x before detection, at 3.3 photos/s on the laptop GPU.
- **Rules fixed before the results:** a readable word has at least 4 letters and confidence ≥ 0.5; continue only if at least 20 of the 71 ES/PT photos confused by C have readable text.
- **Installation:** EasyOCR is installed in the project environment. It also installs `opencv-python-headless` 5.1 next to the existing `opencv-python` 4.12; the project does not use OpenCV.
- **Result: not feasible with these images.** Readable text appears in 1.4% of the Spanish and 3.0% of the Portuguese photos (some detection at all in 14% and 13%), and in **1 of the 71** confused photos. The decision rule gives "not feasible", so the language clue stops here.
- **Checked by eye:**
  - The readable words are real: place names (Salamir, Vallvidrera, Cáceres, Porto, Beja) and shop signs.
  - The OCR misses some text, for example a shop name ("Lamons") on one of the photos with the largest sign area.
  - Looking at the 71 confused photos myself, at most 2–4 show text a person could read, so the threshold stays far away whatever the OCR's recall.
- **The only confused photo with text is in Galician** ("Benvidos ó Noso Mundo"): a Spanish photo predicted as Portuguese. Galician is close to Portuguese, so a language clue would probably have pushed this photo the wrong way.
- **The ES→PT confusions concentrate near Portugal:**
  - 11 of the 32 Spanish photos predicted as Portuguese are in Galicia (34%, against 8% of all Spanish photos), plus 4 in neighbouring Asturias and 2 in Extremadura.
  - Their median longitude is −6.6°, against −3.7° for all Spanish photos; Catalonia (73 photos) has no such confusion.
  - The PT→ES confusions are spread over Portugal (33% north of 41°N, as for all Portuguese photos).
  - Many confused photos also carry little information (mostly sky, blurred, a boat's wake).
- **Dashcam overlay text:** a camera's own text (read as "HIC OFF NU" / "HIC OFF HDR", an HDR setting) appears in 9 Portuguese photos and 1 Spanish photo. It is a possible photographer shortcut (§4), too rare here to matter for the ES/PT pair.

**Stage 10 summary — does injecting a clue help?**
- **Given as an input (oracle), yes, where the model has not learned it** (10a): the true driving side, climate and land cover add 19.9 points to the CNN and 2.9 to frozen StreetCLIP; climate is the most useful. This is an upper bound that uses the photo's location, not a usable model.
- **Learned from the photos during training (multi-task), no** (10b): climate and land cover heads change neither the CNN (+0.3, within the seed noise) nor the fine-tuned StreetCLIP (−0.2, not significant).
- **Detected in the photos (OCR language for Spain × Portugal): not feasible** (10c): readable text in 1 of the 71 photos C confuses; these confusions concentrate in Galicia, whose language is close to Portuguese anyway.
- **With stage 9:** StreetCLIP already relies on the landscape and already encodes climate and land cover beyond the country, so in these experiments a clue adds information only when it comes from outside the photo. None of the clues tested that can be read from the photo improves it.


### 2.8 Final evaluation on the test set (2026-12-22)

**TEST SET — used once.** Protocol fixed before the run (PROJECT.md §2, 2026-12-22): six pre-declared models, none retrained or changed afterwards; main model declared beforehand: fine-tuned StreetCLIP C (the selection rule: highest validation accuracy, +2.0 points over the frozen model). Script `scripts/evaluate_test.py`; run folders `outputs/runs/2026-12-22_final_evaluation_test/` and, with the same code and environment, `outputs/runs/2026-12-22_final_evaluation_val/`. All on the laptop GPU (RTX 3050). Test set: 8,000 photos from the official OSV-5M test split, 500 per country, never looked at before.

**Check on validation first:** the same script on the validation photos reproduces the recorded accuracies: exactly for the three CNN/EfficientNet models; within 1–2 photos for the three StreetCLIP models (zero-shot +1, frozen +2, fine-tuned −2), all on photos whose two best scores are tied (margin 0.000–0.031, against a median margin of 3.3–10.6). Cause: half-precision rounding on a different GPU and software build (technical notes, §3); the weights are the same (embeddings of November and today: cosine similarity ≥ 0.999993).

| Model | Validation | **Test** (95% Wilson interval) | Test − validation | Test top-3 | Test macro-F1 |
|---|---:|---:|---:|---:|---:|
| CNN from scratch, baseline V0 (P1) | 47.8% | **45.9%** [44.8, 46.9] | −2.0 | 71.6% | 0.449 |
| CNN from scratch, final (one-cycle, no dropout, 60 epochs, P1) | 62.4% | **61.0%** [59.9, 62.1] | −1.4 | 81.9% | 0.606 |
| Frozen EfficientNet-B0 + linear (P1) | 45.8% | **42.5%** [41.4, 43.6] | −3.3 | 67.7% | 0.415 |
| StreetCLIP zero-shot | 84.3% | **83.1%** [82.2, 83.9] | −1.3 | 96.4% | 0.830 |
| Frozen StreetCLIP + linear (P2) | 91.4% | **87.7%** [87.0, 88.4] | −3.7 | 98.1% | 0.877 |
| **Fine-tuned StreetCLIP, C (P2), main model** | **93.4%** | **90.3%** [89.6, 90.9] | **−3.2** | **98.4%** | **0.902** |

Paired comparisons on the same 8,000 test photos (exact binomial test on the photos where the two models differ):

| Model vs reference | Test difference | Photos fixed / broken | p | Validation difference |
|---|---:|---:|---:|---:|
| Fine-tuned C vs frozen StreetCLIP | +2.6 | 412 / 208 | < 10⁻⁶ | +2.0 |
| Frozen StreetCLIP vs zero-shot | +4.6 | 675 / 304 | < 10⁻⁶ | +7.1 |
| StreetCLIP zero-shot vs EfficientNet | +40.6 | 3,616 / 370 | < 10⁻⁶ | +38.6 |
| CNN final vs CNN V0 | +15.1 | 1,711 / 500 | < 10⁻⁶ | +14.6 |

Test accuracy per country (%):

| Country | CNN V0 | CNN final | EfficientNet | Zero-shot | Frozen | **C** |
|---|---:|---:|---:|---:|---:|---:|
| US | 39.4 | 45.8 | 34.6 | 81.2 | 84.8 | 84.2 |
| CA | 55.2 | 74.2 | 59.2 | 91.2 | 90.2 | 95.4 |
| MX | 26.6 | 47.6 | 26.4 | 92.2 | 88.2 | 89.8 |
| BR | 36.8 | 56.2 | 35.4 | 82.6 | 82.6 | 85.6 |
| AR | 18.4 | 36.8 | 19.8 | 74.2 | 74.2 | 81.4 |
| GB | 46.2 | 68.8 | 51.2 | 85.4 | 95.2 | 96.2 |
| FR | 34.4 | 52.6 | 27.2 | 81.8 | 81.6 | 83.8 |
| ES | 38.8 | 48.6 | 32.2 | 64.2 | 74.8 | 80.2 |
| PT | 21.4 | 44.6 | 27.4 | 58.8 | 76.6 | 83.6 |
| RU | 32.0 | 48.4 | 33.2 | 75.6 | 88.8 | 87.8 |
| TR | 40.6 | 61.6 | 38.2 | 90.8 | 89.2 | 93.6 |
| JP | 56.0 | 74.0 | 51.8 | 95.4 | 95.4 | 95.6 |
| TH | 68.4 | 82.0 | 65.2 | 84.2 | 94.2 | 96.8 |
| AU | 75.4 | 82.0 | 71.4 | 96.8 | 96.8 | 97.2 |
| NZ | 75.0 | 78.0 | 60.2 | 89.2 | 95.6 | 97.0 |
| ZA | 69.0 | 74.6 | 46.4 | 85.4 | 95.0 | 95.8 |

- **The ranking of the six models and every conclusion of the comparisons hold on the test set:** fine-tuning beats the frozen model (+2.6, larger than on validation), domain-specific pretraining beats ImageNet features by about 40 points, and the stage 7 changes add 15 points to the CNN. The main model C reaches **90.3%** (top-3 98.4%).
- **Every model is lower on test than on validation, by 1.3 to 3.7 points**, more than the uncertainty of either number (±0.6–1.1): validation was optimistic, as expected since every model choice was made on it, and possibly from a difference between the two sets (next point).
- **The models trained on our photos lose more than the one that was not** (zero-shot −1.3; frozen −3.7, C −3.2, EfficientNet −3.3), so the gain of training on our data shrinks from +7.1 (validation) to +4.6 (frozen vs zero-shot). The clearest case is **Argentina**: zero-shot 69.0% → 74.2% (higher on test), frozen 89.0% → 74.2%, C 95.0% → 81.4%. Russia drops for the CNN (66.8% → 48.4%), which used the camera car as a shortcut there (§2.6). Hypothesis: our validation was drawn from the official *train* split like our training set, so it may be closer to the training photos than the test set, which was built separately; tested below.

**Why test is lower than validation (analysis after the final evaluation, 2026-12-22; `scripts/analyze_test_gap.py`, run folder `outputs/runs/2026-12-22_test_gap_analysis/`):** no model run or changed; the manifests and the saved scores only.
- **The validation photos are much closer to the training photos than the test photos.** Distance to the nearest P2 training photo of the same country (every photo of both sets is at least 1 km away, by construction): median **3.1 km** on validation against **13.0 km** on test; within 5 km for 66% of the validation photos against 21% of the test photos; within 25 km for 95% against 69%. It holds in every country, most in Russia (median 3.9 → 49.3 km), the US, Brazil, Australia, Canada and Argentina (1.5 → 19.4 km). No sequence is shared with the training photos in either set.
- **The regions differ in the same way:** the share of photos in regions holding at least 1% of the country's training photos is 99% (validation) vs 75% (test) for Argentina, whose test photos come much less from Buenos Aires (40% → 18%) and more from La Pampa and Corrientes; Russia 84% vs 40%, Thailand 75% vs 55%, Brazil 97% vs 71%.
- **The gain of training on our photos shrinks with the distance to them** (validation and test pooled, 16,000 photos): the zero-shot model, which never saw them, stays at 82–87% in every distance band, while the frozen StreetCLIP + linear gains +9.0 points over it at 1–2 km, +4.6 at 10–25 km, +3.2 at 25–100 km and −1.8 beyond 100 km; the fine-tuned C +11.6, +6.8, +5.4 and +1.0. Part of what the trained models learn is the appearance of the places in the training set, which helps on photos taken nearby.
- **Share of the gap due to distance:** re-weighting the validation accuracy by distance band to the test photos' distance profile lowers it by 2.2 points for C (of its 3.1-point gap), 1.0 for frozen StreetCLIP (of 3.7), 2.2 for the final CNN (of 1.4) and 2.0 for EfficientNet (of 3.3), and raises it by 0.8 for zero-shot (its gap is −1.3). So distance explains most of the gap of the fine-tuned model and of the CNNs; the rest (about 1–3 points, also for zero-shot) comes from other differences between the two sets (e.g. regions, photographers, image quality). Rough estimate: the band "> 100 km" holds only 18 validation photos, and bands mix countries.
- **Not checked:** whether validation shares photographers with the training photos (the `creator_id` column is only in the raw OSV-5M CSVs, deleted after stage 10).
- **Consequence:** a validation set drawn from the same split as the training set, even with a 1 km buffer and no shared sequence, overestimates the accuracy of models trained on it by about 3 points; the test split of OSV-5M is the right reference. The ranking of the models and the size of the gains between them hold on test.


**Control experiment (2026-12-22): original CLIP for the pretraining comparison.** EfficientNet-B0 vs StreetCLIP changes size, architecture and pretraining at once. The original CLIP ViT-L/14 at 336 px (`openai/clip-vit-large-patch14-336`, StreetCLIP's starting point) was evaluated with exactly the StreetCLIP stage 5 pipeline (float16 embeddings, plain country names, same linear classifier and C grid), on **validation only** (it was not among the six models declared for the test run). Training set P1, because the 16,000 photos of P2 outside P1 are only on the cluster (unreachable by SSH on 2026-12-22); the StreetCLIP reference on P1 is the stage 5 run. Run folders `outputs/runs/2026-12-22_zero_shot_clip_l14/`, `outputs/runs/2026-12-22_probe_clip_l14_p1/`.

| Validation | Original CLIP ViT-L/14 | StreetCLIP | Paired comparison (photos right only for CLIP / only for StreetCLIP) |
|---|---:|---:|---|
| Zero-shot | 84.6% | 84.3% | 322 / 300, exact binomial p = 0.40 |
| Frozen + linear (P1, C = 0.01 for both) | 90.5% | 90.7% | 187 / 202, p = 0.48 |

- **StreetCLIP's geolocation pretraining adds nothing measurable at the level of these 16 countries.** The two models make different errors (about 200–300 photos each way) but reach the same accuracy. This is consistent with the small country-level zero-shot gains over CLIP reported by the StreetCLIP authors (+1.3 points on IM2GPS3K, +3.0 on IM2GPS).
- **Consequence for the interpretation of stage 5:** the large gap between EfficientNet-B0 (45.8%) and StreetCLIP (90.7%) comes from CLIP's large-scale image–text pretraining and the model size, not from the geolocation-specific step. Only StreetCLIP was fine-tuned (stage 8); whether the original CLIP would gain as much from fine-tuning is untested.
- Per country (linear, P1), the original CLIP is weakest on ES (74.0%) and PT (81.2%), like StreetCLIP.
- Code: `clip_l14` encoder option in `src/geoguessr_classifier/encoders.py`, `scripts/extract_embeddings.py` and `scripts/zero_shot_streetclip.py --encoder clip_l14`.

---

## 3. Technical notes

- **Memory on Windows (2026-11-14):** each DataLoader worker process loads its own copy of PyTorch (~2 GB committed; the main process commits ~5.8 GB). With 8 training + 8 validation workers the Windows commit limit was exceeded (`RuntimeError: bad allocation`). Fix: 2 workers per loader. The Windows page file is system-managed and grows during training (from 8.7 to 9.5 GB).
- **JPEG decoding at half resolution** (Pillow *draft mode*): 855 vs 433 images/s per process, with no effect on the result, since images are resized to 256 px height anyway.
- With these changes, training became GPU-bound (99% usage) instead of limited by image loading.
- **Duplicate StreetCLIP download avoided (2026-11-14):** the repository only has `pytorch_model.bin`; when loading, `transformers` 4.57 looked for a *safetensors* version in an automatic (unofficial) pull request on the Hub and started downloading another 1.7 GB. Fix: `from_pretrained(..., use_safetensors=False)`, which loads the official file safely (`weights_only`). The TensorFlow import (installed globally, unused) is also disabled (`USE_TF=0`).

- **DCE setup (2026-11-18):** environment of 7.5 GB (PyTorch 2.11 for CUDA 12.8); 32,000 images (P1, validation, test) downloaded on the cluster in 9.8 min, 0 failures, all verified; StreetCLIP weights cached. Smoke test (baseline CNN, 2 epochs on P0) on an RTX 3090: 11–13 s per epoch vs 24 s on the laptop, with 6 data loading workers (Linux has no Windows memory limit issue); validation accuracy 13.2% (13.7% on the laptop; small difference from random variation). Whole job: 50 s.

- **Stage 6 on the DCE (2026-11-18):** download of the 36,123 new training images in 15 min, all verified; the 6 training draws built on the cluster are identical to the laptop ones (same md5 once line endings are ignored: manifests written on Windows end lines with `\r\n`). The first GPU job stopped without any error message at epoch 30 of its second CNN run (`cnn_a_s42`), after the embeddings and `cnn_b_s42` had finished. The failure came inside the training loop, which A and B share, so a code error is unlikely; the most consistent explanation (hypothesis) is a temporary failure writing to the network home directory. The jobs were made resumable (finished embeddings and runs are skipped) and the 5 missing runs were submitted again; this second job finished without errors in 1 h 14.
- **Stage 7 queue (2026-11-21):** the ablation job, submitted to the night partition (`gpu_prod_night`), did not start for 3 days: the partition stayed closed (`DOWN`) the whole time, outside its documented schedule (evenings and weekends), with no reason given in the DCE documentation. It was changed to accept either the night or the long GPU partition (`gpu_prod_long`), whichever has a free node first.
- **GPU models on the DCE (2026-11-21):** the `sh` nodes are not all RTX 3090: every stage 6 and 7 GPU job ran on an **RTX 3080 with 10 GB** (sh00 and sh19), while the smoke test had an RTX 3090 with 24 GB (sh21). Slurm has no GPU-type feature to request, only node names. Consequence for stage 8: the fine-tuning job must fit in 10 GB of GPU memory (or target known RTX 3090 nodes by name). The P2 download (11,382 images, 523 MB) took 3.9 min with 0 failures; the P2 embeddings 5.0 min (106 images/s).
- **Final evaluation environment (2026-12-22):** the DCE SSH gateway (`dce.metz.centralesupelec.fr`, 193.48.224.124) stopped answering on every port, while the rest of the DCE network and its web portal (Open OnDemand, 193.48.224.125) still worked; the fine-tuned C checkpoint (`best_trainable.pt`, 204,765,665 bytes) was downloaded through the portal. The Hugging Face cache had been removed from the laptop, so the StreetCLIP weights (same repository and weight file as in November) were downloaded again.
- **Half-precision reproducibility (2026-12-22):** StreetCLIP runs in float16 on the GPU. Recomputed on the laptop, its embeddings match those of November to cosine similarity ≥ 0.999993, but 1–4 validation photos per StreetCLIP model change their prediction, all with the two best scores tied (margin ≤ 0.031). Different GPUs (the November numbers of the P2 models come from an RTX 3080 on the DCE) and software builds choose different arithmetic kernels that round differently; bit-identical results across machines are not guaranteed in half precision. Effect: at most 2 photos (0.03 points) on a model's accuracy, far below the 95% interval (±0.6).

## 4. Points for the final analysis

- Check the driving-side hypothesis (flip test) and whether dashcam text overlays act as a shortcut. Dashcam overlays (2026-11-22, §2.7, 10c): one camera's text appears in 9 Portuguese and 1 Spanish validation photos; its effect was not measured. Partly answered on 2026-11-21 (§2.4): training with flipped images moves the CNN's errors to the other driving side, and StreetCLIP gets the driving side right in 97.9% of its predictions; the test-time flip test is still to do. Answered in §2.6 (stage 9): the CNN depends on left/right asymmetries, StreetCLIP is insensitive to the mirror.
- Check the possible dashboard/hood shortcut (seen in the Grad-CAM of very confident Russia predictions). Answered in §2.6: it exists in the CNN only (Russian photos with the camera car 76.6% → 59.0% when it is hidden); the StreetCLIP models ignore it.
- Gain from pretraining: baseline 47.8% → EfficientNet (ImageNet) 45.8% → StreetCLIP zero-shot 84.3% → StreetCLIP + linear 90.7%. Discuss domain-specific pretraining and the possible pretraining-overlap caveat.
- Follow Portugal and the ES/PT/FR/TR group in the next models. Fine-tuning (§2.5) cuts the Spain–Portugal confusion by a third, but Spain–France and Spain–Turkey do not change. Stage 10 (§2.7): neither multi-task training nor a language clue reduces these confusions.
- The baseline underfits: note that it was not optimized on purpose, being only the educational baseline.

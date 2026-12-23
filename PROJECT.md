# GeoGuessr Country Classifier — Plans and decisions

> **Status:** stages 0–10 and final test evaluation done. Main model: **frozen StreetCLIP + linear classifier** (90.7% validation accuracy on P1, 91.4% on P2); fine-tuned StreetCLIP (configuration C, last 4 blocks): 93.4% on P2  
> **Last update:** 2026-12-22  
> **Next step:** the report (§7); final test results in RESULTS.md §2.8 (C: 90.3% on test).  
> This document records **plans, rules and decisions**. Measurements, results and comments are in [RESULTS.md](RESULTS.md).

## 1. Overview

Build a computer vision model that **identifies the country of a static street-level image**, and use it in a GeoGuessr-like game to compare human and model guesses.

V1 aims at a **reproducible and incremental** project: it works with a small subset of images and can grow to more data without redesigning the pipeline.

### In scope (V1)

- Classification among a closed set of **16 countries**.
- Training and evaluation on **OpenStreetView-5M (OSV-5M)** images.
- A simple game with static images.
- A controlled comparison between a training distribution proportional to the original one and a balanced one.
- Progressive growth of the number of images per country.

### Out of scope (V1)

- Predicting latitude and longitude.
- Moving between images; 360° panoramas.
- Explicit recognition of language, signs, poles or other clues.
- Autonomous agents and integration with online GeoGuessr games.
- Training large models from scratch.

## 2. Decisions

| Area | Decision | Status |
|---|---|---|
| Dataset | OSV-5M | Decided for V1 |
| Image quality | Use OSV-5M **without a quality filter** (many dashcam photos with car hood, reflections or overlaid text; see results §1.5). An automatic CLIP-based filter was considered and not adopted | 2026-11-14 |
| Task | Multiclass country classification from one image | Decided |
| Number of countries | 16 in V1, chosen among the eligible ones | Decided |
| Country list | US, CA, MX, BR, AR, GB, FR, ES, PT, RU, TR, JP, TH, AU, NZ, ZA (`configs/countries.yaml`; see 3.1) | 2026-11-13 |
| Country eligibility | ≥10,000 images in the official train split **and** ≥500 in the official test split | Decided; 38 eligible (results §1.1) |
| Training cap | 10,000 images per country | Upper limit, not a download target |
| Sampling inside a country | Simple random sampling with a fixed seed (natural photo distribution, no geographic re-weighting) | 2026-11-13; re-weighting may be revisited |
| Validation | 500 images/country from the official train split; every train image closer than 1 km to a validation image, or sharing its Mapillary sequence, is removed from training (same rules as OSV-5M between train and test) | 2026-11-13 |
| Sequences | The OSV-5M train split has several photos per sequence; no per-sequence cap inside training, but no sequence is shared between train and validation | 2026-11-13 (results §1.3) |
| Experiment A | Proportional to the original train frequency, with a floor of 200/country (not triggered: minimum = 231, AR) | 2026-11-13 |
| Train/test | Keep the official splits; never train on test images | Decided |
| Hardware | Local: RTX 3050 Laptop 6 GB, 16 GB RAM, ~17 GB free disk. **DCE** (Slurm cluster): `sh` nodes with an RTX 3080 10 GB or an RTX 3090 24 GB depending on the node, not selectable by type (`gpu_prod_long`, up to 48 h; stages 6–7 ran on RTX 3080 nodes), `dani` RTX 5080 16 GB and `tx` RTX 2080 Ti 11 GB (`gpu_prod_night`, up to 12 h); 30 GB RAM per node. Setup in `jobs/` | DCE access since 2026-11-18 |
| DCE workflow | Code through the private GitHub repository (read-only deploy key on the cluster); environment in `~/venvs/geoguessr`; images downloaded on the cluster with the same scripts; heavy runs as `sbatch` jobs, results copied back to the laptop for documentation and the game. GPU jobs list both `gpu_prod_long` and `gpu_prod_night` and start on the first free node (the night partition stayed closed from 18 to 21/11) | 2026-11-18, partitions 2026-11-21 |
| Image download | Remote partial reads of the Hugging Face zips (*HTTP range requests*), one request per image. See 3.5 | Since 2026-11-13 |
| Local storage | Keep images + manifests (+ code in git). Raw CSVs and the index can be deleted once **all** manifests are generated and verified | Decided |
| Preprocessing | Resize to 256 px height and crop 224×224 (random in training, centered in evaluation), which removes the 4:3 vs 16:9 shortcut. **Never flip horizontally** (it would invert the driving side and mirror text) | 2026-11-13 |
| Epoch selection | Keep the weights of the epoch with the best validation accuracy | 2026-11-13 |
| Top-3 metric | Report top-3 accuracy | Decided |
| Development focus | Build and improve one main model, not an exhaustive architecture benchmark. The from-scratch baseline will not be optimized | Decided |
| Web game — architecture | Predictions and heatmaps **pre-computed** by `scripts/export_game_predictions.py`; a **FastAPI** server only serves data; page in **plain HTML/CSS/JavaScript**; map with **Leaflet** + OpenStreetMap. Code in `webapp/` | 2026-11-14 |
| Web game — rules | **10-round** games; a country is drawn uniformly, then one of its images; buttons with **country names**; after each guess: answer, model ranking, heatmap and **map of the actual location** | 2026-11-14 |
| Web game — presentation | English page, light background, model **top-10** ranking. The player sees the **whole photo**, while the model only sees the central square (49–66% of the width): the human vs model comparison is not based on equal information | 2026-11-14 |
| Web game — photo mode | "Try your own photo": upload any image and get the model's top-10 and heatmap. The model runs live in the server, loaded in the background when the screen opens. Results on such photos are examples, not metrics | Adopted 2026-11-15 |
| Web game — images | **Validation** images during development; **test** images only at the end (`GAME_SPLIT=test`), so that the test set is never looked at | 2026-11-14 |
| Stage 5 — selection rule | Fixed **before** the results: highest **validation accuracy**; if the difference is < 1 percentage point (margin of error ±1.1 p.p.), pick the **lighter** model | 2026-11-14 |
| Stage 5 — protocol | Training on **P1** (same as the baseline); frozen encoder, embeddings extracted once, no augmentation; each model's standard preprocessing with a centered square crop (EfficientNet 224 px, StreetCLIP 336 px); linear classifier regularization chosen on validation; zero-shot with country names as labels | 2026-11-14 |
| **Main model** | **Frozen StreetCLIP + linear classifier** (C = 0.01), chosen by the fixed rule: 90.7% vs 45.8% for EfficientNet-B0 (results §2.2) | 2026-11-14 |
| StreetCLIP heatmap | **Grad-CAM adapted to ViT**: 24×24 patch tokens entering the last block; high-norm tokens (norm > 3× median) set to zero; Gaussian smoothing of ~1 patch. `ViTGradCAM` in `src/geoguessr_classifier/gradcam.py` | 2026-11-14 |
| StreetCLIP — accepted caveats | License **CC BY-NC 4.0** (non-commercial use: fine for the course and a free site). Pretraining data **not disclosed** (1.1 M street photos, 101 countries): possible overlap with Mapillary/OSV-5M, impossible to check; reported as a caveat | 2026-11-14 |
| Fresh test set | A test on new (post-2023) Mapillary photos, to rule out pretraining overlap, is **postponed** | 2026-11-14 |
| Fine-tuning | If fine-tuning is done, it will be on **StreetCLIP** (the best model) only, starting with its last blocks | 2026-11-14 |
| Project scope | Individual project. Deliverables (31/12/2026): PDF report of 6–8 pages + references, written in **English** at the end, and a link to the code | 2026-11-15 |
| Work plan | Continue without waiting for DCE access. Two tracks: (1) **own CNN** for a hyperparameter/ablation study; (2) **StreetCLIP fine-tuning** (last blocks locally; full fine-tuning only if DCE access is granted) for performance and model adaptation | 2026-11-15 |
| Clue study | **Mandatory** stages 9 (which clues each model uses) and 10 (clue injection). Clue list and methods in §6.3 | 2026-11-15 |
| OSV-5M auxiliary columns | `drive_side`, `climate`, `soil`, `land_cover`, `road_index`, `dist_sea` describe the **location**, not the photo. Never a model input in evaluation (leakage). Allowed uses: oracle upper bound (declared as such), auxiliary training targets (multi-task), probing of embeddings, per-group analysis. `drive_side` replaced by our own table (wrong for GB) | 2026-11-15 |
| Stage 6 — models | **StreetCLIP + linear classifier** (main model) and the **baseline CNN** as a secondary comparison: with a frozen encoder only the decision boundary sees the imbalance, while a CNN trained from scratch also learns its features from it | 2026-11-18 |
| Stage 6 — repetitions | **Split seed** (42: test, validation and the leakage-free training queue of `train_master.csv`) kept apart from the **sampling seed** (which training images a repetition uses). 3 sampling seeds (42, 43, 44); seed 42 = the original `train_p1` / `train_exp_a`. A and B of one seed come from the same shuffled queue. Each CNN run uses its sampling seed as training seed. Results reported as mean and standard deviation over the 3 seeds. Script: `scripts/build_sample_manifests.py` | 2026-11-18 |
| Stage 6 — prior correction | An evaluation option of the same model A (same chosen C or epoch): `log` of the class shares **actually used in that training run** subtracted from the scores | 2026-11-18 |
| Stage 6 — learning curve | StreetCLIP + linear classifier; in each of the 3 B draws, a fixed random order per country gives nested sets **10 ⊂ 50 ⊂ 200 ⊂ 1,000** per country (one full curve per seed); C chosen on validation for every size and draw with the same grid; scaler fitted on that training set only; mean and standard deviation per size; zero-shot as the 0-image reference | 2026-11-18 |
| Stage 7 — ablation list | One change at a time with respect to the baseline (P1, training seed 42): dropout 0 and 0.5; no BatchNorm; no colour jitter; horizontal flip on (deliberate exception, to measure the cost of losing the driving-side clue); learning rate 0.0003 and 0.003; batch size 32 and 128 (learning rate unchanged); constant learning rate and one-cycle (cyclical) schedule; 3 and 5 convolutional blocks. One run each (13); random variation estimated from the 3 B runs of stage 6 | 2026-11-18 |
| Stage 7 — closing runs | The two changes that helped most without changing the model size, combined: one-cycle schedule + dropout 0, for 30 and 60 epochs (P1, seed 42). The better run is the CNN used in stages 9–10. Chosen on validation with one seed, so its result is slightly optimistic. **Result: 60 epochs, 62.4%** (`outputs/runs/2026-11-21_cnn_combined_60ep/`) | 2026-11-21 |
| Learning curve — P2 | The curve was still rising at 1,000 images per country, so (rule in §4) StreetCLIP + linear classifier is also trained on **P2** (2,000 per country). A single draw (seed 42, contains P1): at 1,000 the spread between draws was only ± 0.1 points. P3 not planned for now. The stage 8 training set size is chosen after this point. **Result: 91.4%** (+0.7 over 1,000, about +0.7 per doubling of the data) | 2026-11-21 |
| CNN configuration | Every model and training option is in the YAML config (`model.channels`, `model.dropout`, `model.batchnorm`, `training.scheduler`, ...); unknown options are rejected; single options can be changed with `--set` and the full configuration actually used is saved with each run | 2026-11-18 |
| Stage 8 — approach | Separate fine-tuning script reusing the dataset, metrics and run folders; trainable parameters kept in FP32 with mixed precision (autocast + gradient scaling); start by unfreezing the last vision blocks + classification head, logging which parameters receive gradients; a short run first to check weight updates, memory and checkpoint loading, before comparing configurations | 2026-11-18 |
| Stage 8 — configurations | P2 (2,000 per country); head started from the linear probe of P2 (LP-FT), compared with that probe (91.4%); batch size 32, 5 epochs, AdamW (head 1e-4), warm-up + cosine, best epoch kept. A: last 4 blocks, backbone learning rate 1e-5; B: last 6 blocks, 1e-5; C: last 4 blocks, 3e-5. 8 blocks left out: they do not fit a 10 GB GPU at batch size 32 (`jobs/stage8_finetune.sbatch`). **Result:** A 93.2%, B 93.4%, C 93.4%, tied (spread 0.25 points, below the 0.3-point standard error of the validation accuracy). **C is the fine-tuned model of stages 9–10:** as fast as A, less memory and a smaller checkpoint than B, highest accuracy; chosen on validation with one seed, so slightly optimistic (`outputs/runs/2026-11-21_ft_p2_b4_lr3e-5/`) | 2026-11-21 |
| Stage 9 — protocol | Three models (CNN 60 epochs, frozen StreetCLIP + P2 linear classifier, fine-tuned C), validation only. Segmentation with Mask2Former trained on Mapillary Vistas (not SegFormer-Cityscapes); occlusion with grey fill and an area-matched control in random blocks; 9 category groups; probing of climate and land cover against a country-only baseline, not of the driving side; photos from another source optional. Heavy steps on the DCE, analysis on the laptop. Details in §6.3 | 2026-11-21 |
| Stage 9 — closing | Stage 9 closed after 9.1–9.5; the optional test on photos from another source is left out (the main questions are answered and the time goes to stage 10). Results in RESULTS.md §2.6 | 2026-11-22 |
| Stage 10 — protocol | **10a oracle:** true driving side, climate, land cover (each alone and all three) concatenated (one-hot) to the embedding of the CNN and of frozen StreetCLIP; linear classifier as in the probing, compared with the same classifier without the attribute on the same validation photos; reference "attribute alone, without the photo". The classifier is trained only on photos the model never saw: the 16,000 P2 photos outside P1 for the CNN, all of P2 for frozen StreetCLIP; fine-tuned C left out (it was trained on all of P2). **10b multi-task:** auxiliary heads for climate and land cover (not driving side, a function of the country), loss = country + 0.5 × (climate + land cover), weight fixed in advance; CNN (P1, 60 epochs) 3 runs with auxiliary heads and 2 new runs without (one exists), and one fine-tuning run with C's configuration + auxiliary heads; DCE, about 3.5 h of GPU. Frozen StreetCLIP left out (frozen features: auxiliary heads cannot change the country head). **10c OCR:** first a coverage check with EasyOCR on the 1,000 ES/PT validation photos; continue only if readable text appears in at least 20 of the 71 ES/PT photos that C confuses, otherwise documented as not feasible. Order: 10a, then 10b on the DCE with the 10c check on the laptop | 2026-11-22 |
| Final evaluation — protocol | Six pre-declared models on the 8,000 test photos, evaluated once, none changed afterwards: CNN V0, CNN final, frozen EfficientNet-B0 + linear, StreetCLIP zero-shot, frozen StreetCLIP + linear (P2), fine-tuned StreetCLIP C. **Main model: C** (selection rule, +2.0 points over the frozen model on validation), declared before the run. Metrics: accuracy with 95% Wilson interval, top-3, macro-F1, per country, confusion matrix of C, paired exact binomial tests (C vs frozen, frozen vs zero-shot, zero-shot vs EfficientNet, CNN final vs V0), test − validation difference. The script is checked first on validation (must reproduce the recorded accuracies) and refuses a second test run. The game switches to test photos with the final CNN and frozen StreetCLIP (P2) | 2026-12-22 |
| Documentation | Two documents: this one (plans and decisions) and `RESULTS.md` (results and comments). Joint analysis at the end of the project | 2026-11-14 |
| Repository | Private GitHub repository `geoguessr-country-classifier`; all content in English | 2026-11-14 |

## 3. Data plan

### 3.1 Country selection

1. Read the official OSV-5M metadata.
2. Keep countries with **at least 10,000 train and 500 test images**.
3. Choose **16 countries** among the eligible ones, for geographic diversity and some visual similarity between classes.
4. Fix the list in a configuration file and do not change it during the main comparison.

**Final list (2026-11-13):**

| Country | Region | Driving side | Role in the selection | Train | Test |
|---|---|---|---|---:|---:|
| US — United States | North America | right | Reference; hard pair with CA | 1,218,664 | 23,875 |
| CA — Canada | North America | right | Hard pair with US | 84,299 | 9,580 |
| MX — Mexico | Latin America | right | Spanish in the Americas | 53,468 | 4,759 |
| BR — Brazil | South America | right | Portuguese in the Americas; language pair with PT | 140,599 | 10,425 |
| AR — Argentina | South America | right | Neighbour of BR with another language | 41,581 | 4,260 |
| GB — United Kingdom | Europe | left | Left-hand traffic in Europe | 137,648 | 1,491 |
| FR — France | Europe | right | Western Europe, very good coverage | 242,074 | 2,047 |
| ES — Spain | Europe | right | Hard pair with PT | 96,508 | 2,470 |
| PT — Portugal | Europe | right | Hard pair with ES | 51,551 | 689 |
| RU — Russia | Europe/Asia | right | Cyrillic script; varied landscapes | 222,351 | 14,984 |
| TR — Turkey | Europe/Asia | right | Only Middle East country | 43,877 | 3,537 |
| JP — Japan | Asia | left | Japanese script | 209,205 | 2,128 |
| TH — Thailand | Southeast Asia | left | Thai script | 74,763 | 2,682 |
| AU — Australia | Oceania | left | Hard pair with NZ | 162,138 | 11,052 |
| NZ — New Zealand | Oceania | left | Hard pair with AU | 45,530 | 2,653 |
| ZA — South Africa | Africa | left | Only African country | 53,443 | 2,969 |

Criteria: all continents; visually hard pairs (US×CA, ES×PT, AU×NZ); different scripts (Latin, Cyrillic, Japanese, Thai); 6 left-hand-traffic countries for the driving-side study. All have ≥41k train images (room for P4 + validation) and low concentration (≤8% of the images in the busiest cell).

Eligible countries left out because of data limits: OM, EC, VN, TN (close to the 10,000 minimum, no room for P4 + validation); PE, CL, MA, OM, EC (>14% of the images in a single cell). Poland was replaced by New Zealand to reduce the weight of Europe and create the AU×NZ pair. More countries are a possible V2.

### 3.2 Nested training subsets

Larger sets **contain** the smaller ones, with a fixed selection and seed.

| Phase | Images/country | Total (16 countries) | Purpose |
|---|---:|---:|---|
| P0 | 200 | 3,200 | Pipeline smoke test |
| P1 | 1,000 | 16,000 | First balancing comparison |
| P2 | 2,000 | 32,000 | First main experiment |
| P3 (optional) | 5,000 | 80,000 | Learning curve |
| P4 (optional) | 10,000 | 160,000 | Planned maximum |

Do **not** download 160k images upfront: generate manifests (ids and metadata) first, then download only what each phase needs.

### 3.3 Validation and test

- **Fixed test set:** 500 images per country from the official test split (**8,000 images**), drawn with a fixed seed.
- **Validation:** 500 images per country (8,000 in total), drawn from the official train split with the natural distribution, to mimic the test set.
- **Separation (2026-11-13):** after drawing the validation set, every train image closer than **1 km** to any validation image (of any country, because of borders) and every image of the **same Mapillary sequence** as a validation image is removed from training. These are the rules OSV-5M applied between train and test. Reason: without them, half of the validation images would have a train photo closer than 100 m (results §1.3). Measured cost and V2 simulation in results §1.2.
- The 10,000 images/country cap refers to training images, on top of validation.
- Never use the test set to choose hyperparameters, the balancing strategy or the countries.
- Always evaluate on the **same images** so that results are comparable.
- In the game, draw countries uniformly, then an image of that country; never give geographic metadata to the model.

Tools: `scripts/build_manifests.py` (build) and `scripts/verify_manifests.py` (check).

### 3.4 Diversity and redundancy

- V1 uses simple random sampling inside each country, so areas with more photos (e.g. São Paulo) appear more often. Geographic re-weighting (e.g. weights proportional to the square root of the cell size) is a possible future experiment.
- Manifests keep the image id, country, latitude/longitude, split, sampling seed and data origin.
- Useful CSV columns: `quadtree_10_1000` (spatial cell), `sequence` and `creator_id` (groups that can cause leakage) and `drive_side` (for **analysis** only, never as a model input).
- **Do not use the OSV-5M `drive_side` column** (wrong for GB; results §1.4). For driving-side analyses use our own table in `configs/countries.yaml`.

### 3.5 Getting the images

- On Hugging Face the images are stored in zips: **98 train shards** (~2.5 GB each, ~246 GB in total) and **5 test shards** (~9.4 GB). The full dataset (~259 GB) does not fit on the local disk. The zips are uncompressed and countries are mixed across shards.
- **Method:** *HTTP range requests* (requests for only a byte range of a file), reading only the images listed in the manifests.
- Flow: (1) index once the central directory (the table of contents at the end of each zip) of every shard, giving `id → (shard, offset, size)` (`scripts/build_shard_index.py`); (2) download only the ids of each phase, with parallel requests (`scripts/download_images.py`); (3) verify (`scripts/verify_images.py`). The CDN address of each zip is resolved once and reused.
- Risks: server rate limits, per-request latency and the need for internet at each phase. Mitigation: retries with growing waits and resumable downloads.
- Downloading whole zips (~246 GB of traffic for P2) was ruled out on 2026-11-13.
- Estimated space: P0 ≈ 140 MB, P1 ≈ 700 MB, P2 ≈ 1.4 GB, P4 ≈ 7 GB, validation and test ≈ 350 MB each.
- License: CC BY-SA 4.0 (Mapillary images).

**Storage policy:**

| Item | Keep? | Why |
|---|---|---|
| Downloaded images | Yes | Essential data |
| Manifests (`data/manifests/`) | **Yes, required** | They record split, phase, coordinates, cell and seed; without them there is no reproducibility and a risk of mixing test into training |
| Code and configuration | Yes (git) | Everything can be rebuilt from scratch |
| Raw `train.csv` / `test.csv` (~3 GB) | Yes **until stage 10**; afterwards no. **Deleted 2026-11-22** after stage 10 | The OSV-5M auxiliary columns (`climate`, `land_cover`, ...) needed by stages 9–10 are only in these files, not in the manifests; for the P2 and validation photos they are kept in `data/manifests/location_attributes.csv`. Identical to the Hugging Face files (checked); can be downloaded again (needed only to rebuild the manifests from scratch) |
| `id → shard` index | Optional | Rebuilt in minutes |

## 4. Balancing experiment

**Question:** does balancing the countries in training improve the classifier for a game where all 16 countries are equally likely?

| Configuration | Train images | Distribution | Comparison condition |
|---|---:|---|---|
| A — Proportional | 16,000 | Roughly proportional to the original frequency of the 16 countries | Same classes and same budget of 16,000 images |
| A + prior correction | 16,000 (same model as A) | Proportional, but `log(train_prior)` is subtracted from the logits at inference | No retraining; separates the effect of the prior from the effect of learning |
| B — Balanced | 16,000 | 1,000 images per country | Same model, protocol and evaluation |

*Train prior* = share of each country in the training set. A model trained with an uneven prior tends to favour frequent countries on ambiguous images, which hurts in a uniform game. All models trained up to stage 5 use P1 (1,000 per country), i.e. configuration **B**.

**Prior correction (formalized).** A classifier trained with cross-entropy estimates $p_\text{train}(c \mid x) \propto p(x \mid c)\, p_\text{train}(c)$. The appearance of each country, $p(x \mid c)$, is the same in training and in the game; only the prior changes. For a uniform game the scores become $s'_c = s_c - \log p_\text{train}(c)$, with no retraining (label-shift correction, Saerens et al., 2002). Comparing A, A + correction and B separates two effects of training on A: the **prior bias** (A → A + correction) and the **fewer examples of rare countries** (A + correction → B), which no correction can recover.

**Protocol (2026-11-18):** both StreetCLIP + linear classifier (main) and the baseline CNN (secondary); 3 repetitions that change only the training draw (sampling seeds 42, 43, 44; validation and test fixed); mean and standard deviation over the repetitions. Details in §2.

**Rule for configuration A (2026-11-13):** allocation proportional to each country's frequency in the original train split, with a floor of 200 per country. A country below the floor gets 200 and the rest is redistributed proportionally among the others; rounding uses the largest-remainder method so that the total is exactly 16,000. With the current countries the floor is not triggered:

| US | FR | RU | JP | AU | BR | GB | ES | CA | TH | ZA | MX | PT | NZ | TR | AR |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6,776 | 1,346 | 1,236 | 1,163 | 901 | 782 | 765 | 537 | 469 | 416 | 297 | 297 | 287 | 253 | 244 | 231 |

The images of A are the start of the same shuffled queue used for the P phases, so A and P share images.

A learning curve on smaller balanced sets (10, 50, 200, 1,000 images/country, StreetCLIP + linear classifier) is part of stage 6; larger sets (2k, 5k, 10k) only if the curve is still rising at 1,000. **Do not confuse** the gain from more data with the gain from balancing.

**Hypothesis (not a result):** balanced training may improve per-country metrics when the game is also uniform across countries.

## 5. Metrics

- **Accuracy** on the balanced test set (main metric).
- **Top-3 accuracy** (true country among the 3 most likely; useful for the game and for confusions between neighbours).
- **Macro-F1** and **per-country accuracy** (so weak classes are not hidden).
- **Confusion matrix** (geographic confusions).
- Practical cost: preprocessing, embedding extraction and training time; size of downloaded data.

Validation and test results are kept separate in `RESULTS.md`; the test set is used only for the final evaluation.

## 6. Model and interface

The main goal is to **build and improve a country recognition model**, not an extensive architecture comparison.

- **V0 — educational baseline:** small CNN implemented and trained from scratch to validate the whole pipeline (done; will not be optimized).
- **Main model selection:** a few pretrained candidates (EfficientNet-B0 and StreetCLIP), compared on the same validation set; one is chosen (done: StreetCLIP).
- **Improving the chosen model:** larger data subsets, fine-tuning, balancing and per-country error analysis.
- **GPU:** CentraleSupélec DCE resources, if access is granted.

*Frozen encoder* means using fixed pretrained weights and training only the classifier; *fine-tuning* means updating some or all encoder weights.

### 6.1 Visual interpretability

Show a **heatmap of the regions that influenced the prediction** and check whether they match useful geographic clues (signs, road markings, vegetation, etc.).

- Grad-CAM for CNNs; Grad-CAM adapted to ViT for StreetCLIP (done).
- Look at correct and wrong examples, including confusions between similar countries.
- **Interpretation caveat:** heatmaps approximate attribution; a highlighted region does not prove causality or that the model understands the clue.

### 6.2 Typical player clues

Three groups of clues: **language/script on signs**, **driving side** and **sun position**. Two questions:

1. **Implicit learning:** does the model already use these clues? Check with error analysis, attributions and controlled tests (e.g. masking signs or flipping images).
2. **Explicit clues:** feed attributes detected by auxiliary modules, when the image really allows it, and measure the validation gain with a comparable ablation.

A single photo may not reveal the language, driving side or hemisphere reliably. Sun position may require camera orientation, time and context; never use true coordinates or other metadata that leak the answer.

**Status:** now mandatory (stages 9 and 10, plan in §6.3). A negative result is also informative: explicit clues may not help an encoder that already learned them.

### 6.3 Clue study plan (stages 9 and 10)

Clue list inspired by player guides (e.g. Plonk It). Main tool: a pretrained **semantic segmentation** model for street scenes, which labels every pixel (road, building, vegetation, pole, traffic sign, sky, car, ...): **Mask2Former (Swin-L) trained on Mapillary Vistas** (`facebook/mask2former-swin-large-mapillary-vistas-semantic`, 65 classes; decided 2026-11-21). Vistas photos come from Mapillary, like OSV-5M, and its classes include lane markings, utility poles, traffic signs and the camera car ("Ego Vehicle", "Car Mount"); SegFormer-Cityscapes (first idea) has 19 classes from German cities only, without lane markings or camera car. **Category occlusion**: replace all pixels of one category and measure the accuracy drop, per model and per country. This gives a causal measure of each clue type, unlike heatmaps.

| Clue | Stage 9 — is it used? | Stage 10 — does injecting it help? | Feasibility |
|---|---|---|---|
| Language and script | Signs and billboards occluded (no text detector in stage 9) | OCR + language identification, mainly for ES × PT (the hardest pair) | **Not feasible** (2026-11-22): readable text in 1.4% (ES) and 3.0% (PT) of the photos, 1 of the 71 ES/PT photos confused by C (RESULTS §2.7) |
| Driving side | Flip test; probing of embeddings | Oracle input (our country table) | Easy. Oracle (2026-11-22): +5.7 points (CNN), +0.9 (frozen StreetCLIP) |
| Road signs | Segmentation category "traffic sign" occluded | — | Via segmentation |
| Poles and bollards | Vistas "Pole", "Utility Pole", "Street Light" (no bollard class) | — | Poles yes, bollards no |
| Vehicle plates | Too small at 512 px; only indirectly through the "car" category | — | Indirect only |
| Vegetation and climate | Categories "vegetation", "terrain"; probing for `climate`, `land_cover` | Oracle input; multi-task targets (`climate`, `land_cover`) | Good. Oracle climate (2026-11-22): +13.3 points (CNN), +2.0 (frozen StreetCLIP); multi-task: no gain (RESULTS §2.7) |
| Architecture | Category "building" occluded | — | Via segmentation |
| Sun position | — | — | Out of scope: needs camera heading and time (heading not in OSV-5M); unreliable from one photo |
| Camera car | Analogue in this dataset: dashcam hood/dashboard. Vistas "Ego Vehicle" and "Car Mount" classes occluded | — | Via segmentation |

**Stage 9 — which clues each model uses** (protocol decided 2026-11-21). Models: the CNN of stage 7 (one-cycle, no dropout, 60 epochs), frozen StreetCLIP + the linear classifier of P2 (same training images as the fine-tuned model, and its starting point) and fine-tuned StreetCLIP C. All tests on the 8,000 validation images; each model keeps its own preprocessing, and the change (flip, occlusion) is applied to the full photo before it.
- **9.1 Flip test:** validation photos flipped horizontally; accuracy drop and errors moved to countries with the other driving side, per model. The flip also mirrors text, so the drop is an upper bound on the use of the driving side.
- **9.2 Segmentation** of the validation photos (once), checked visually on examples; per-country statistics of the categories (e.g. how often the camera car is visible).
- **9.3 Category occlusion:** 9 groups of Vistas classes — lane markings; road and sidewalk; vegetation and terrain; sky; buildings; poles; signs and billboards; vehicles; camera car. The group's pixels are painted with the mean colour of the validation photos (RGB 109, 120, 121). **Area-matched control:** the same number of pixels is painted in random 16 × 16 blocks outside the group. **Main measure (revised 2026-11-21 after the laptop check, results §2.6):** the accuracy drop when the group is hidden, compared between groups together with each group's area. The control's drop is the reference only for small groups (lane markings, poles, signs, vehicles, camera car); for large groups (sky, road, vegetation) an equal area elsewhere removes most of the rest of the photo, so "drop of the group minus drop of the control" is not meaningful there. Results per model and per country.
- **9.4 Quantitative Grad-CAM:** share of each model's heatmap on each group divided by the group's share of the area (above 1: more attention than its size).
- **9.5 Probing of embeddings:** a linear classifier predicts `climate` and `land_cover` (OSV-5M columns) from each model's embedding; it must beat a baseline that only uses the country (the most common value of the predicted country). Driving side is not probed: it is a function of the country, and the flip test covers it.
- Photos from another source: optional, decided at the end.

**Stage 10 — clue injection:**
- **10a — oracle clues:** true driving side, climate, land cover concatenated to the classifier input (one-hot, each alone and all three; CNN and frozen StreetCLIP; classifier trained on photos the model never saw; reference: the attribute alone, without the photo). An upper bound on the possible gain, never a deployable model. Hypothesis: large gain for the baseline CNN, small for StreetCLIP (its remaining confusions are pairs with the same driving side; measured 2026-11-21: the true driving side can fix at most 2.1% of StreetCLIP's predictions, results §2.4). **Done 2026-11-22: hypothesis confirmed** (all three attributes: +19.9 points for the CNN, +2.9 for frozen StreetCLIP).
- **10b — multi-task learning:** predict country + climate + land cover from the photo during training (loss = country + 0.5 × (climate + land cover), weight fixed in advance); only the photo at evaluation. CNN: 3 runs with auxiliary heads, 2 new runs without; fine-tuned StreetCLIP: one run with C's configuration. Driving side is not an auxiliary target (it is a function of the country), and frozen StreetCLIP is left out (frozen features). **Done 2026-11-22: no gain** (CNN +0.3 points over 3 seeds each, within the seed noise; fine-tuned StreetCLIP −0.2, not significant).
- **10c — detected clue:** OCR-based language for ES × PT, only if the coverage check shows enough readable text (EasyOCR on the 1,000 ES/PT validation photos; threshold: readable text in at least 20 of the 71 ES/PT photos that C confuses); otherwise documented as not feasible with these images. **Done 2026-11-22: not feasible** (1 of the 71 confused photos has readable text).

Rule: no clue may come from photo metadata at evaluation (coordinates, OSV-5M columns); only oracle experiments use true values, and they are labelled as such.

## 7. Execution order

Stages 0–5 ran on the local machine (RTX 3050). Since 2026-11-18 GPU training and large downloads run on the DCE as `sbatch` jobs (`jobs/`), while light work (linear classifiers, summaries, documentation, web game) stays on the laptop. Results of each stage are in `RESULTS.md`.

- [x] **Stage 0 — Structure:** git repository, Python environment, folders, `requirements.txt`, `.gitignore`. *Done when:* working environment and first commit. **Done 2026-11-13.** The `.venv` reuses the globally installed libraries (`--system-site-packages`) to save disk space; a CUDA `torchvision` is installed inside it because the global one was CPU-only. Check: `scripts/check_environment.py`.
- [x] **Stage 1 — Countries:** `scripts/count_eligible_countries.py` reproduces the eligible countries; the 16 are fixed in `configs/countries.yaml`. **Done 2026-11-13.**
- [x] **Stage 2 — Manifests:** simple random sampling with a fixed seed, validation separated by the 1 km zone and sequences, nested P0–P4, fixed test set and `train_exp_a`. *Done when:* the check script finds no duplicates or leakage, and nesting and counts are correct. **Done 2026-11-13.**
- [x] **Stage 3 — Index and download:** `scripts/build_shard_index.py`, `scripts/download_images.py` and `scripts/verify_images.py`; P0 + validation + test, then P1. *Done when:* every image opens without error. **Done 2026-11-13** (P1 on 2026-11-14).
- [x] **Stage 4 — Baseline V0:** CNN from scratch (`scripts/train.py`, `configs/baseline_cnn.yaml`); P0 (smoke test), then P1. **Done 2026-11-14.** 2 data loading workers per loader because of Windows memory limits (results §3).
- [x] **Stage 5 — Main model:** frozen-encoder embeddings (EfficientNet-B0, StreetCLIP) + linear probe; StreetCLIP zero-shot as a reference. **Done 2026-11-14:** StreetCLIP + linear classifier chosen (`scripts/extract_embeddings.py`, `scripts/train_linear_probe.py`, `scripts/zero_shot_streetclip.py`).
- [x] **Web game:** `webapp/`, built before stage 5 and extended with each new model (only a new export is needed). **Done 2026-11-14**, with the baseline and StreetCLIP (default).
- [x] **Heatmaps** for the selected model: Grad-CAM for CNNs and Grad-CAM adapted to ViT for StreetCLIP. **Done 2026-11-14.**
- [x] **Stage 6 — Balancing:** A, A + prior correction and B, 3 sampling seeds, StreetCLIP + linear classifier and baseline CNN; plus a learning curve on StreetCLIP embeddings (10/50/200/1,000 images per country). **Done 2026-11-18/21** (results §2.3): `scripts/build_sample_manifests.py`, `scripts/train_linear_probe.py` (`--per-country`, `--prior-correction`), `scripts/train.py` (`--seed`, `--prior-correction`), `scripts/summarize_stage6.py`, jobs `stage6_download.sbatch` and `stage6_gpu.sbatch`. P2 point (2,000 per country) done 2026-11-21: 91.4% (jobs `stage6_p2_download.sbatch`, `stage6_p2_embeddings.sbatch`).
- [x] **Stage 7 — CNN ablation study:** one change at a time on the baseline; list fixed 2026-11-18 (§2). **Done 2026-11-21** (results §2.4): options in `configs/baseline_cnn.yaml`, `--set` in `scripts/train.py`, job `stage7_ablations.sbatch`. Closing runs (one-cycle + dropout 0, job `stage7_combined.sbatch`) done 2026-11-21: 59.6% (30 epochs) and 62.4% (60 epochs, the CNN of stages 9–10).
- [x] **Stage 8 — StreetCLIP fine-tuning:** last blocks first (2–3 configurations: number of blocks, learning rate), on the DCE; full fine-tuning if useful. Approach in §2; configurations decided after the short check run. Code ready 2026-11-21 (`scripts/finetune_streetclip.py`, `src/geoguessr_classifier/finetune.py`, `configs/finetune_streetclip.yaml`); check run passed on the laptop; DCE check passed (5.9 GB, 77 images/s on an RTX 3080). **Done 2026-11-21** (results §2.5, job `stage8_finetune.sbatch`): A 93.2%, B 93.4%, C 93.4% on P2 vs 91.4% for the linear classifier; C kept. Full fine-tuning not attempted: it does not fit a 10 GB GPU at batch size 32, and 4 vs 6 blocks made no difference.
- [x] **Stage 9 — Which clues each model uses (mandatory):** quantitative Grad-CAM comparison, category occlusion with semantic segmentation, flip test, probing of embeddings, small set of photos from another source (see §6.3). 9.1–9.5 done on 2026-11-22 (RESULTS.md §2.6); photos from another source left out (optional, decided 2026-11-22).
- [x] **Stage 10 — Clue injection (mandatory):** 10a oracle clues, 10b multi-task learning, 10c OCR language clue if feasible (see §6.3). **Done 2026-11-22** (RESULTS.md §2.7): 10a `scripts/oracle_clues.py`; 10b `src/geoguessr_classifier/auxiliary.py`, the `auxiliary` section of `scripts/train.py` and `scripts/finetune_streetclip.py`, job `stage10_multitask.sbatch`, `scripts/summarize_stage10b.py`; 10c `scripts/ocr_coverage.py` (not feasible).
- [x] Final evaluation on the test set; switch the game to test images. **Done 2026-12-22** (RESULTS.md §2.8, `scripts/evaluate_test.py`): C 90.3% on test (93.4% on validation); ranking of the six models unchanged; all models 1.3–3.7 points lower than on validation.
- [ ] Report (English, 6–8 pages): related work (~5 papers, including published OSV-5M/StreetCLIP results), formalized approach, experiments, conclusion.

**Indicative calendar:** 15/11–29/11 stage 6 and stage 7 (CNN ablations) · 30/11–13/12 stage 8 (StreetCLIP fine-tuning) and stage 9 · 14/12–20/12 stage 10, final test evaluation, related work, figures · 21/12–31/12 report writing and submission. Before submission: give the professor access to the repository (collaborator or public).

## 8. Open questions

1. ~~Which 16 countries?~~ Resolved 2026-11-13 (see 3.1).
2. ~~Which spatial diversity rule for sampling?~~ Simple random sampling in V1 (2026-11-13).
3. ~~Validation size and spatial separation?~~ 500/country, 1 km zone + sequences (2026-11-13).
4. ~~Minimum per country in the proportional experiment A?~~ Floor of 200 (2026-11-13).
5. After the first experiments, is it worth increasing the number of images per country? Partly answered 2026-11-21: the learning curve was still rising at 1,000, so P2 is added for StreetCLIP + linear classifier; larger sets depend on the P2 result. 2026-11-21: P2 adds +0.7 points (91.4%) and fine-tuning on P2 reaches 93.4%, about what the linear classifier would need 10,000 images per country for (extrapolation); P3 not planned, stages 9–10 have priority.
6. ~~Which heatmap technique fits the chosen model?~~ Grad-CAM adapted to ViT, with high-norm tokens removed and smoothing (2026-11-14).
7. ~~How to measure whether clues are learned implicitly before adding them explicitly?~~ Category occlusion with semantic segmentation, flip test and probing of embeddings (stage 9, §6.3). Sun position left out (2026-11-15).

## 9. References

- [OSV-5M — project page](https://osv5m.github.io/)
- [OSV-5M — dataset on Hugging Face](https://huggingface.co/datasets/osv5m/osv5m)
- [StreetCLIP — model on Hugging Face](https://huggingface.co/geolocal/StreetCLIP)
- Local metadata: `data/raw/train.csv` and `data/raw/test.csv` (large files, not in git).
- Earlier preliminary analysis (files not in git): `osv5m_distribuicao_por_pais.csv`, `osv5m_paises_com_1000_treino_100_teste.csv` and a chart of the 25 largest countries.

Check the license and attribution requirements of the dataset and images before publishing the application.

## 10. Decision history

| Date | Change |
|---|---|
| 2026-11-13 | V1 plan: country classification, 16 classes, OSV-5M, from 200 to 10,000 images per country. |
| 2026-11-13 | Model plan: own CNN first, short selection of pretrained candidates, then focus on the chosen model; DCE access requested. Heatmaps and player clues added as extensions. |
| 2026-11-13 | Top-3 accuracy added. OSV-5M download format checked; remote partial reads of the zips chosen (section 3.5). Local hardware recorded. |
| 2026-11-13 | Countries found to be mixed across shards. Download method and storage policy defined. "A + prior correction" arm with 3 seeds added. Section 7 rewritten as stages 0–6. |
| 2026-11-13 | Stage 0 done: git repository, folders, `.venv`, `configs/data.yaml`, environment check (GPU ok). CSVs moved to `data/raw/`. |
| 2026-11-13 | Stage 1 done: 38 eligible countries reproduced; 16 fixed in `configs/countries.yaml` (PL replaced by NZ). Error found in the OSV-5M `drive_side` column for GB. |
| 2026-11-13 | Stage 2 done: simple random sampling inside each country; validation of 500/country with 1 km zone and sequence exclusion; floor of 200 in experiment A. Manifests generated, verified and reproducible. |
| 2026-11-13 | Stage 3 done: `id → shard` index and range-request download of P0 + validation + test (19,200 images, 854 MB, 0 failures). |
| 2026-11-13 | Whole-zip download mode removed (never used). |
| 2026-11-14 | OSV-5M kept without a quality filter. Baseline preprocessing defined (224×224, square crop, no flip, best epoch on validation). Stage 4 done (baseline 47.8% on validation). |
| 2026-11-14 | Documentation split into plans/decisions (this file) and results/comments (`RESULTS.md`). |
| 2026-11-14 | Grad-CAM on the baseline. Web game built before stage 5: FastAPI + plain JavaScript + Leaflet, pre-computed predictions, 10 rounds, country names, map of the actual location, validation images. |
| 2026-11-14 | Stage 5 done: EfficientNet-B0 + linear 45.8%, StreetCLIP zero-shot 84.3%, StreetCLIP + linear 90.7% (validation). Main model: StreetCLIP + linear. Rule and protocol fixed before the results. |
| 2026-11-14 | StreetCLIP + linear added to the game (default model), with Grad-CAM adapted to ViT. |
| 2026-11-14 | Fresh post-2023 test postponed. Fine-tuning, if any, only on StreetCLIP. Repository renamed `geoguessr-country-classifier`, all content in English, private GitHub repository. |
| 2026-11-15 | Photo mode added to the web game ("Try your own photo"), tested and adopted. |
| 2026-11-15 | Course requirements reviewed. Individual project, report in English at the end. Work continues without waiting for DCE, on two tracks (CNN ablation study and StreetCLIP fine-tuning). Stages 7–9 and an indicative calendar added. |
| 2026-11-15 | Clue study made mandatory: stage 9 (which clues each model uses) and stage 10 (clue injection), with a clue list and methods (§6.3). Policy for the OSV-5M auxiliary columns defined. |
| 2026-11-18 | DCE access set up: code, environment, images (P1, validation, test) and StreetCLIP weights on the cluster; end-to-end smoke test passed. |
| 2026-11-18 | Stage 6 protocol fixed (both models, split seed vs sampling seed, 3 draws, prior correction as an evaluation option, nested learning curve); stage 7 ablation list fixed; stage 8 approach defined. CNN options moved into the config, unknown options rejected; linear-probe runs no longer overwrite each other and check the embedding ids. Raw CSVs kept until stage 10. |
| 2026-11-21 | Stages 6 and 7 done (results §2.3–2.4). Project reviewed: one week ahead of the calendar. Added before stage 8: closing CNN runs (one-cycle + dropout 0, 30 and 60 epochs; the better one is the CNN of stages 9–10) and the P2 point of the learning curve (the curve was still rising). GPU jobs now accept both GPU partitions. |
| 2026-11-21 | P2 point: 91.4% (StreetCLIP + linear). Closing CNN runs: 62.4% with one-cycle + dropout 0 for 60 epochs, chosen as the CNN of stages 9–10. DCE `sh` nodes found to be partly RTX 3080 10 GB (stages 6–7 ran on them): stage 8 must fit in 10 GB. |
| 2026-11-21 | Stage 8 done: StreetCLIP fine-tuned on P2 with the head started from the linear classifier; A (4 blocks, 1e-5) 93.2%, B (6 blocks, 1e-5) 93.4%, C (4 blocks, 3e-5) 93.4%, tied; C chosen as the fine-tuned model of stages 9–10. Largest gains on ES (+8), PT (+6) and AR (+5). Checkpoints stay on the DCE. |
| 2026-11-21 | Stage 9 protocol fixed (§6.3): Mask2Former-Vistas segmentation instead of SegFormer-Cityscapes, grey occlusion with an area-matched control, 9 category groups, probing of climate and land cover only, photos from another source optional. |
| 2026-11-21 | Occlusion measure revised after the laptop check: main measure = accuracy drop when the group is hidden, read with the group's area; the area-matched control only as a reference for small groups (for large groups it removes most of the rest of the photo). |
| 2026-11-22 | Stage 9 done (results §2.6): the CNN relies on lane markings, left/right asymmetries and the camera car (Russia, Mexico); both StreetCLIP models rely mostly on vegetation and terrain, are insensitive to the mirror, ignore the camera car and describe climate and land cover beyond the country; fine-tuning lowers the dependence on every group. Photos from another source left out. |
| 2026-11-22 | Stage 10 protocol fixed: 10a oracle clues for the CNN and frozen StreetCLIP (classifier trained on unseen photos), 10b multi-task with climate and land cover (CNN, 3 + 2 runs; one fine-tuning run), 10c starts with an OCR coverage check on ES/PT. |
| 2026-11-22 | 10a done: the oracle attributes add +19.9 points to the CNN and +2.9 to frozen StreetCLIP (climate is the most useful). 10c not feasible: readable text in 1 of the 71 ES/PT photos confused by C. 10b code ready and checked on the laptop; climate and land cover exported for the cluster (`data/manifests/location_attributes.csv`). |
| 2026-11-22 | 10b done (DCE job 208605): multi-task training with climate and land cover changes neither the CNN (62.3% → 62.5%, 3 seeds each, within the seed noise) nor the fine-tuned StreetCLIP (93.4% → 93.2%, p = 0.32). Stage 10 done. Raw OSV-5M CSVs deleted from the laptop (storage policy, §3.5). |
| 2026-12-22 | Final evaluation on the test set (protocol above, run once): C 90.3% [89.6, 90.9], frozen StreetCLIP 87.7%, zero-shot 83.1%, CNN final 61.0%, CNN V0 45.9%, EfficientNet 42.5%; ranking unchanged, all 1.3–3.7 points below validation, largest drops for the models trained on our photos (Argentina). DCE SSH gateway down: C checkpoint downloaded through the web portal; StreetCLIP weights downloaded again. |
| 2026-12-22 | Validation → test gap analysis (`scripts/analyze_test_gap.py`, no model changed): validation photos are much closer to the training photos than test photos (median 3.1 vs 13.0 km; same regions 99% vs 75% in Argentina); the gain of the trained StreetCLIP models over zero-shot falls with that distance (C: +11.6 points at 1–2 km, +1.0 beyond 100 km); distance explains about 2 of C's 3.1-point gap. |
| 2026-12-22 | Control experiment: original CLIP ViT-L/14 on validation (zero-shot 84.6%, linear on P1 90.5%) = StreetCLIP (84.3%, 90.7%; p = 0.40, 0.48): StreetCLIP's geolocation pretraining adds nothing measurable on these 16 countries. |

---

**Maintenance rule:** after each decision, update **Decisions**, **Open questions** and **Decision history** here. After each measurement or experiment, add the dated result to `RESULTS.md` (panel + stage section). Hypotheses stay explicitly marked as hypotheses.

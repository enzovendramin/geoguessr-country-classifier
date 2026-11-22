"""Stage 10c, coverage check: how many Spanish and Portuguese validation photos contain readable text?

A language clue (Spanish vs Portuguese, the hardest pair) is only worth building if enough photos show
readable text, above all among the photos the fine-tuned StreetCLIP (C) confuses between the two countries.
EasyOCR (text detection + recognition, Latin alphabet with the Spanish and Portuguese character sets)
reads every ES and PT validation photo, enlarged 2x before detection (mag_ratio) because text is small in
512-pixel photos.

Rules fixed before the results (PROJECT.md section 2):
  readable word   recognised text with at least 4 letters, confidence >= 0.5;
  readable photo  at least one readable word;
  decision        continue to the language clue only if at least 20 of the ES/PT photos confused by C
                  have readable text; otherwise the clue is documented as not feasible with these images.

Inputs: data/manifests/val.csv, the photos, C's validation scores (flip test run, original photos).
Outputs in outputs/runs/<date>_<name>/: photos.csv (one row per photo: words, confidence, C's prediction),
summary.json, confused_words.png (crops of the readable words of the confused photos, to check them by eye).

Usage:  python scripts/ocr_coverage.py
"""

import argparse
import json
import re
import time

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from geoguessr_classifier.config import load_config, load_country_codes, new_run_dir, project_path

MIN_LETTERS, MIN_CONFIDENCE, THRESHOLD = 4, 0.5, 20


def letters(text: str) -> int:
    return len(re.findall(r"[^\W\d_]", text))


def contact_sheet(rows, images_dir, out, max_crops: int = 80):
    """Crops of the readable words (with the recognised text under each), at most max_crops."""
    crops = []
    for row in rows:
        with Image.open(images_dir / f"{row['id']}.jpg") as image:
            photo = image.convert("RGB")
        for box, text, conf in row["readable"]:
            xs, ys = [p[0] for p in box], [p[1] for p in box]
            crop = photo.crop((max(0, min(xs) - 4), max(0, min(ys) - 4), max(xs) + 4, max(ys) + 4))
            scale = 48 / max(crop.height, 1)
            crop = crop.resize((max(1, min(360, round(crop.width * scale))), 48))
            crops.append((crop, f"{row['country']}->{row['predicted']}: {text} ({conf:.2f})"))
            if len(crops) == max_crops:
                break
        if len(crops) == max_crops:
            break
    if not crops:
        return
    cols, cell_w, cell_h = 4, 370, 74
    sheet = Image.new("RGB", (cols * cell_w, ((len(crops) - 1) // cols + 1) * cell_h), "white")
    draw = ImageDraw.Draw(sheet)
    for k, (crop, label) in enumerate(crops):
        x, y = (k % cols) * cell_w + 5, (k // cols) * cell_h + 4
        sheet.paste(crop, (x, y))
        draw.text((x, y + 52), label[:60], fill="black")
    sheet.save(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--countries", nargs=2, default=["ES", "PT"])
    parser.add_argument("--scores", default="outputs/runs/2026-11-21_flip_test/logits_streetclip_ft.npz",
                        help="C's validation scores (flip test run: 'original' = unmodified photos)")
    parser.add_argument("--mag-ratio", type=float, default=2.0)
    parser.add_argument("--limit", type=int, default=None, help="only the first N photos (code check)")
    parser.add_argument("--name", default="ocr_coverage")
    args = parser.parse_args()

    import easyocr

    data_cfg = load_config("data")
    codes = np.array(load_country_codes())
    images_dir = project_path(data_cfg["paths"]["images_dir"])
    val = pd.read_csv(project_path(data_cfg["paths"]["manifests_dir"]) / "val.csv", usecols=["id", "country"],
                      dtype=str)
    scores = np.load(project_path(args.scores))
    predicted = pd.Series(codes[scores["original"].argmax(1)], index=scores["ids"].astype(str))
    photos = val[val["country"].isin(args.countries)].reset_index(drop=True)
    if args.limit:
        photos = photos.head(args.limit)
    photos["predicted"] = predicted.loc[photos["id"]].to_numpy()
    a, b = args.countries
    photos["confused"] = ((photos["country"] == a) & (photos["predicted"] == b)) | \
                         ((photos["country"] == b) & (photos["predicted"] == a))

    run_dir = new_run_dir(args.name)
    reader = easyocr.Reader(["es", "pt"], gpu=True, verbose=False)
    print(f"Run: {run_dir.name} | {len(photos)} photos ({a}, {b}), {int(photos['confused'].sum())} confused by C | "
          f"readable word: >= {MIN_LETTERS} letters, confidence >= {MIN_CONFIDENCE}", flush=True)

    rows, start = [], time.time()
    for k, photo in photos.iterrows():
        detections = reader.readtext(str(images_dir / f"{photo['id']}.jpg"), mag_ratio=args.mag_ratio)
        readable = [(box, text, float(conf)) for box, text, conf in detections
                    if letters(text) >= MIN_LETTERS and conf >= MIN_CONFIDENCE]
        rows.append({**photo.to_dict(), "detections": len(detections), "readable_words": len(readable),
                     "words": " | ".join(t for _, t, _ in readable),
                     "max_confidence": max((c for _, _, c in readable), default=np.nan), "readable": readable})
        if (k + 1) % 100 == 0:
            print(f"  {k + 1} photos, {(k + 1) / (time.time() - start):.1f} photos/s", flush=True)

    table = pd.DataFrame(rows)
    table.drop(columns="readable").to_csv(run_dir / "photos.csv", index=False)
    has_text = table["readable_words"] > 0
    confused = table["confused"]
    summary = {
        "photos": len(table), "seconds": time.time() - start, "mag_ratio": args.mag_ratio,
        "min_letters": MIN_LETTERS, "min_confidence": MIN_CONFIDENCE, "threshold_confused_with_text": THRESHOLD,
        "share_with_readable_text": {c: float(has_text[table["country"] == c].mean()) for c in args.countries},
        "confused_by_C": int(confused.sum()), "confused_with_readable_text": int((has_text & confused).sum()),
    }
    summary["decision"] = ("continue" if summary["confused_with_readable_text"] >= THRESHOLD
                           else "not feasible with these images")
    json.dump(summary, open(run_dir / "summary.json", "w"), indent=2)
    contact_sheet(table[has_text & confused].to_dict("records"), images_dir, run_dir / "confused_words.png")
    print(json.dumps(summary, indent=2))
    print(f"Results in {run_dir}", flush=True)


if __name__ == "__main__":
    main()

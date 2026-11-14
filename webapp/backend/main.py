"""Web game server (FastAPI).

Game mode: serves data pre-computed by scripts/export_game_predictions.py (the game images, each
model's probabilities and heatmaps), plus the frontend files. No model runs for the game.
"Your photo" mode: runs a model on an uploaded photo. The model is loaded on first use only
(a few seconds; StreetCLIP needs ~1.7 GB of GPU memory).

Run from the project root:
    python webapp/backend/main.py
then open http://127.0.0.1:8000 (interactive API documentation at http://127.0.0.1:8000/docs).

The game uses validation images during development. Only for the final evaluation:
    set GAME_SPLIT=test   (Windows)   /   export GAME_SPLIT=test   (Linux/macOS)
"""

import base64
import io
import json
import os
import random
import threading
from pathlib import Path

import numpy as np
import uvicorn
import yaml
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from matplotlib import colormaps
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel

from geoguessr_classifier.config import load_config, project_path

SPLIT = os.environ.get("GAME_SPLIT", "val")
ROUNDS = 10
TOP_K = 10                  # number of countries of the model ranking shown after each guess
HEATMAP_SIZE = 336          # pixels of the heatmap image sent to the browser
HEATMAP_OPACITY = 0.6       # maximum opacity of the colours, reached where importance is highest
MAX_UPLOAD_MB = 20
GAME_DIR = project_path("outputs/game")
RUNS_DIR = project_path("outputs/runs")
IMAGES_DIR = project_path(load_config("data")["paths"]["images_dir"])
FRONTEND_DIR = Path(__file__).resolve().parents[1] / "frontend"
JET = (colormaps["jet"](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)  # 0 = blue, 255 = red


def load_game_data():
    countries = [{"code": c["code"], "name": c["name"]} for c in load_config("countries")["countries"]]
    images = {img["id"]: img for img in json.load(open(GAME_DIR / SPLIT / "images.json", encoding="utf-8"))}
    ids_by_country = {}
    for img in images.values():
        ids_by_country.setdefault(img["country"], []).append(img["id"])

    models = {}
    for entry in json.load(open(GAME_DIR / "models.json", encoding="utf-8")):
        if SPLIT not in entry["splits"]:
            continue
        folder = GAME_DIR / SPLIT / entry["key"]
        predictions = json.load(open(folder / "predictions.json"))
        models[entry["key"]] = {
            **entry,
            # The model can run on uploaded photos only if its training run is available locally.
            "live": (RUNS_DIR / entry["run"] / "config.yaml").exists(),
            "countries": predictions["countries"],
            "row": {image_id: i for i, image_id in enumerate(predictions["ids"])},
            "probabilities": np.array(predictions["probabilities"], dtype=np.float32),
            "heatmaps": np.load(folder / "heatmaps.npy"),
        }
    return countries, images, ids_by_country, models


COUNTRIES, IMAGES, IDS_BY_COUNTRY, MODELS = load_game_data()
app = FastAPI(title="GeoGuessr Country Classifier", description=f"Game API (images: {SPLIT} split)")


class AnswerRequest(BaseModel):
    image_id: str
    model: str


def check_image(image_id: str) -> dict:
    if image_id not in IMAGES:
        raise HTTPException(status_code=404, detail="unknown image")
    return IMAGES[image_id]


def check_model(key: str) -> dict:
    if key not in MODELS:
        raise HTTPException(status_code=404, detail="unknown model")
    return MODELS[key]


@app.get("/api/config")
def get_config():
    """Countries, available models and game settings."""
    models = [{"key": m["key"], "name": m["name"], "val_accuracy": m["val_accuracy"], "heatmap": m["heatmap"],
               "live": m["live"]}
              for m in sorted(MODELS.values(), key=lambda m: -m["val_accuracy"])]  # best model first
    return {"split": SPLIT, "rounds": ROUNDS, "countries": COUNTRIES, "models": models}


@app.get("/api/new-game")
def new_game():
    """Image ids for one game: each round draws a country uniformly, then one of its images."""
    chosen = set()
    while len(chosen) < ROUNDS:
        country = random.choice(list(IDS_BY_COUNTRY))
        chosen.add(random.choice(IDS_BY_COUNTRY[country]))
    rounds = list(chosen)
    random.shuffle(rounds)
    return {"rounds": rounds}


@app.get("/api/images/{image_id}")
def get_image(image_id: str):
    check_image(image_id)
    return FileResponse(IMAGES_DIR / f"{image_id}.jpg", media_type="image/jpeg")


@app.post("/api/answer")
def answer(request: AnswerRequest):
    """Reveal the true country and the model's guess. Called only after the player guessed."""
    image = check_image(request.image_id)
    model = check_model(request.model)
    probs = model["probabilities"][model["row"][request.image_id]]
    ranking = np.argsort(-probs)[:TOP_K]
    return {
        "country": image["country"],
        "latitude": image["latitude"],
        "longitude": image["longitude"],
        "place": image["place"],
        "model_guess": model["countries"][int(ranking[0])],
        "model_ranking": [{"code": model["countries"][int(i)], "probability": round(float(probs[i]), 4)}
                          for i in ranking],
    }


def render_heatmap(photo: Image.Image, heat: np.ndarray, crop_fraction: float) -> bytes:
    """PNG of the square the model sees, with the heatmap on top (blue = ignored, red = important).

    heat: uint8 map at the model's native resolution (e.g. 14 x 14 or 24 x 24).
    """
    side = round(min(photo.size) * crop_fraction)
    left, top = (photo.width - side) // 2, (photo.height - side) // 2
    square = photo.crop((left, top, left + side, top + side)).resize((HEATMAP_SIZE, HEATMAP_SIZE))
    heat_image = Image.fromarray(JET[heat]).resize((HEATMAP_SIZE, HEATMAP_SIZE), Image.BILINEAR)
    # Colour only where the model looked: opacity grows with importance, so ignored regions
    # keep the original photo instead of being covered in blue.
    mask = Image.fromarray((heat.astype(np.float32) * HEATMAP_OPACITY).astype(np.uint8))
    mask = mask.resize((HEATMAP_SIZE, HEATMAP_SIZE), Image.BILINEAR)
    buffer = io.BytesIO()
    Image.composite(heat_image, square, mask).save(buffer, format="PNG")
    return buffer.getvalue()


@app.get("/api/heatmaps/{model_key}/{image_id}.png")
def get_heatmap(model_key: str, image_id: str):
    check_image(image_id)
    model = check_model(model_key)
    with Image.open(IMAGES_DIR / f"{image_id}.jpg") as photo:
        photo = photo.convert("RGB")
    png = render_heatmap(photo, model["heatmaps"][model["row"][image_id]], model.get("crop_fraction", 1.0))
    return Response(png, media_type="image/png")


# ---------- "Your photo" mode: the model runs on an uploaded image ----------

LIVE_MODELS = {}                 # model key -> loaded explainer, filled on first use
GPU_LOCK = threading.Lock()      # one model load / prediction at a time


def get_live_model(key: str) -> dict:
    model = check_model(key)
    if not model["live"]:
        raise HTTPException(status_code=400, detail="this model cannot run on uploaded photos")
    with GPU_LOCK:
        if key not in LIVE_MODELS:
            import torch  # imported here so that game-only use stays light
            from geoguessr_classifier.explain import load_explainer
            run_dir = RUNS_DIR / model["run"]
            cfg = yaml.safe_load(open(run_dir / "config.yaml", encoding="utf-8"))
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            LIVE_MODELS[key] = {"explainer": load_explainer(cfg, run_dir, len(COUNTRIES), device), "device": device}
    return LIVE_MODELS[key]


def read_photo(data: bytes) -> Image.Image:
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"photo larger than {MAX_UPLOAD_MB} MB")
    try:
        photo = Image.open(io.BytesIO(data))
        photo = ImageOps.exif_transpose(photo)  # phone photos: apply the stored rotation
        return photo.convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="the file is not a readable image")


@app.post("/api/load-model/{model_key}")
def load_model(model_key: str):
    """Load a model for photo mode ahead of time (called when the photo screen opens)."""
    get_live_model(model_key)
    return {"ready": True}


@app.post("/api/predict")
def predict(model: str = Form(...), file: UploadFile = File(...)):
    """Run a model on an uploaded photo: top-10 countries and heatmap (as a data URL)."""
    photo = read_photo(file.file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1))
    live = get_live_model(model)
    explainer = live["explainer"]
    with GPU_LOCK:
        batch = explainer["transform"](photo)[None].to(live["device"])
        heatmaps, logits = explainer["cam"](batch)
    probs = logits.softmax(dim=1)[0].cpu().numpy()
    heat = (heatmaps[0].cpu().numpy() * 255).round().astype(np.uint8)
    codes = [c["code"] for c in COUNTRIES]
    ranking = np.argsort(-probs)[:TOP_K]
    png = render_heatmap(photo, heat, explainer["crop_fraction"])
    return {
        "model_guess": codes[int(ranking[0])],
        "model_ranking": [{"code": codes[int(i)], "probability": round(float(probs[i]), 4)} for i in ranking],
        "heatmap": "data:image/png;base64," + base64.b64encode(png).decode("ascii"),
    }


# The frontend (index.html, app.js, style.css) is served last, so /api/* routes take priority.
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")


if __name__ == "__main__":
    print(f"Game images: {SPLIT} split | models: {', '.join(MODELS) or 'none'}")
    uvicorn.run(app, host="127.0.0.1", port=8000)

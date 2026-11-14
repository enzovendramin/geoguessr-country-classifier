"""Web game server (FastAPI).

It only serves data pre-computed by scripts/export_game_predictions.py (no model runs here):
the game images, each model's probabilities and its heatmaps, plus the frontend files.

Run from the project root:
    python webapp/backend/main.py
then open http://127.0.0.1:8000 (interactive API documentation at http://127.0.0.1:8000/docs).

The game uses validation images during development. Only for the final evaluation:
    set GAME_SPLIT=test   (Windows)   /   export GAME_SPLIT=test   (Linux/macOS)
"""

import io
import json
import os
import random
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from matplotlib import colormaps
from PIL import Image
from pydantic import BaseModel

from geoguessr_classifier.config import load_config, project_path

SPLIT = os.environ.get("GAME_SPLIT", "val")
ROUNDS = 10
TOP_K = 10                  # number of countries of the model ranking shown after each guess
HEATMAP_SIZE = 336          # pixels of the heatmap image sent to the browser
HEATMAP_OPACITY = 0.6       # maximum opacity of the colours, reached where importance is highest
GAME_DIR = project_path("outputs/game")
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
    models = [{"key": m["key"], "name": m["name"], "val_accuracy": m["val_accuracy"], "heatmap": m["heatmap"]}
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


@app.get("/api/heatmaps/{model_key}/{image_id}.png")
def get_heatmap(model_key: str, image_id: str):
    """The square the model sees, with its heatmap on top (blue = ignored, red = important)."""
    check_image(image_id)
    model = check_model(model_key)
    with Image.open(IMAGES_DIR / f"{image_id}.jpg") as photo:
        photo = photo.convert("RGB")
    side = round(min(photo.size) * model.get("crop_fraction", 1.0))
    left, top = (photo.width - side) // 2, (photo.height - side) // 2
    square = photo.crop((left, top, left + side, top + side)).resize((HEATMAP_SIZE, HEATMAP_SIZE))
    heat = model["heatmaps"][model["row"][image_id]]
    heat_image = Image.fromarray(JET[heat]).resize((HEATMAP_SIZE, HEATMAP_SIZE), Image.BILINEAR)
    # Colour only where the model looked: opacity grows with importance, so ignored regions
    # keep the original photo instead of being covered in blue.
    mask = Image.fromarray((heat.astype(np.float32) * HEATMAP_OPACITY).astype(np.uint8))
    mask = mask.resize((HEATMAP_SIZE, HEATMAP_SIZE), Image.BILINEAR)
    buffer = io.BytesIO()
    Image.composite(heat_image, square, mask).save(buffer, format="PNG")
    return Response(buffer.getvalue(), media_type="image/png")


# The frontend (index.html, app.js, style.css) is served last, so /api/* routes take priority.
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")


if __name__ == "__main__":
    print(f"Game images: {SPLIT} split | models: {', '.join(MODELS) or 'none'}")
    uvicorn.run(app, host="127.0.0.1", port=8000)

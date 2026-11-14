# Web game — GeoGuessr Country Classifier

10-round games: the player guesses the country of a street photo and compares with the model's guess, its probabilities, its heatmap (where it looked) and the actual location on a map.

## How it works

```
scripts/export_game_predictions.py  →  outputs/game/   →  webapp/backend (FastAPI)  →  webapp/frontend (browser)
   (runs each model once,               (probabilities,       (only reads and              (HTML/CSS/JavaScript:
    outside the site)                    heatmaps, images)     serves the data)             game logic)
```

No model runs for the game: everything is pre-computed, so the server is light and fast.

**Your photo mode** ("Try your own photo" on the start page): upload any image and the model returns its top-10 countries and heatmap. Here the model does run inside the server: it is loaded in the background when the photo screen opens (up to a minute the first time; StreetCLIP needs ~1.7 GB of GPU memory). Only models whose training run is available in `outputs/runs/` can be used. Photos are processed in memory and not stored.

## Run

From the project root, with `.venv` activated:

```bash
# 1. Pre-compute the predictions of a model (once per model)
python scripts/export_game_predictions.py --run outputs/runs/2026-11-14_baseline_cnn_p1 --key baseline_cnn --name "Baseline CNN (from scratch)"
python scripts/export_game_predictions.py --run outputs/runs/2026-11-14_probe_streetclip_p1 --key streetclip_probe --name "StreetCLIP + linear probe"

# 2. Start the server
python webapp/backend/main.py
```

Open http://127.0.0.1:8000. Interactive API documentation: http://127.0.0.1:8000/docs. Stop with `Ctrl+C`.

**Game images:** during development the game uses the **validation** set. The test set is kept for the final evaluation (export with `--split test` and start the server with `GAME_SPLIT=test`).

## Adding a model

Run step 1 with another `--run`, `--key` and `--name`. The model appears in the game menu; nothing else changes.

## Files

| File | Role |
|---|---|
| `backend/main.py` | FastAPI server: game routes `/api/config`, `/api/new-game`, `/api/images/{id}`, `/api/answer`, `/api/heatmaps/{model}/{id}.png`; photo mode routes `/api/load-model/{model}`, `/api/predict`; and the page files |
| `frontend/index.html` | Page structure (start, game and end screens) |
| `frontend/app.js` | Game logic (rounds, score, API calls, map) |
| `frontend/style.css` | Styles |
| `frontend/vendor/leaflet/` | Leaflet 1.9.4 map library (BSD-2 license), OpenStreetMap tiles |

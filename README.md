# Satellite land-cover classifier (web demo)

## Files
- `train.py` – trains MobileNetV2, saves `satellite_model.keras` and `.tflite` (run in Colab)
- `compare_models.py` – trains 4 models on the same split, writes `results.json` (run in Colab)
- `app.py` + `static/index.html` – the web app

## Run the web app (Windows)
1. Put `satellite_model.keras` (and optionally `results.json`) next to `app.py`.
2. `uv pip install -r requirements.txt`
3. `.venv\Scripts\python.exe app.py`, then open http://127.0.0.1:5000

## Features
- Single tile: class, confidence bars, adjustable "unsure" threshold, Grad-CAM heatmap
- Scene map: split a larger image into an n x n grid and map land cover per cell
- Compare models tab: reads `results.json`
- Paste images with Ctrl+V, session history, CSV export

## Model comparison (Colab)
```
!DATA_DIR=data python compare_models.py
!SEEDS=1,2,3 DATA_DIR=data python compare_models.py   # optional: mean +/- std over 3 runs
```
Class order must match training: cloudy, desert, green_area, water.

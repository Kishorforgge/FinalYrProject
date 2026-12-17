import base64
import io
import json
import os
import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image

# Alphabetical order = order used by image_dataset_from_directory
CLASSES = ["cloudy", "desert", "green_area", "water"]
MODEL_PATH = "satellite_model.keras"

app = Flask(__name__, static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB uploads
model = None
try:
    import tensorflow as tf
    model = tf.keras.models.load_model(MODEL_PATH)
except Exception as e:
    print(f"Model not loaded ({e}). Save your trained model as {MODEL_PATH}.")


def read_image():
    """Return (PIL image, error response) from the uploaded form file."""
    if model is None:
        return None, (jsonify(error=f"Model file '{MODEL_PATH}' not found. Train and save it first."), 503)
    file = request.files.get("image")
    if not file:
        return None, (jsonify(error="No image received."), 400)
    try:
        return Image.open(io.BytesIO(file.read())).convert("RGB"), None
    except Exception:
        return None, (jsonify(error="That file is not a readable image."), 400)


@app.get("/")
def index():
    return send_from_directory("static", "index.html")


@app.post("/predict")
def predict():
    img, err = read_image()
    if err:
        return err
    # Model includes preprocess_input inside, so send raw 0-255 pixels
    x = np.expand_dims(np.asarray(img.resize((224, 224)), dtype="float32"), 0)
    probs = model.predict(x, verbose=0)[0]
    return jsonify(
        label=CLASSES[int(np.argmax(probs))],
        scores={c: float(p) for c, p in zip(CLASSES, probs)},
    )


@app.post("/predict_grid")
def predict_grid():
    """Split a larger image into n x n tiles and classify each tile."""
    img, err = read_image()
    if err:
        return err
    try:
        n = max(2, min(6, int(request.form.get("grid", 3))))
    except ValueError:
        n = 3
    w, h = img.size
    tiles = []
    for r in range(n):
        for c in range(n):
            box = (c * w // n, r * h // n, (c + 1) * w // n, (r + 1) * h // n)
            tiles.append(np.asarray(img.crop(box).resize((224, 224)), dtype="float32"))
    probs = model.predict(np.stack(tiles), verbose=0)
    idx = np.argmax(probs, axis=1)
    return jsonify(
        grid=n,
        tiles=[{"label": CLASSES[int(i)], "conf": float(p[int(i)])} for i, p in zip(idx, probs)],
        summary={c: float(np.mean(idx == k)) for k, c in enumerate(CLASSES)},
    )


def gradcam_overlay(arr):
    """Grad-CAM for the predicted class. Returns an RGBA heatmap PNG (224x224) as a data URL."""
    layers = [l for l in model.layers if not isinstance(l, tf.keras.layers.InputLayer)]
    bi = next(i for i, l in enumerate(layers) if l.name.startswith("mobilenetv2"))
    x = tf.convert_to_tensor(arr[None])
    with tf.GradientTape() as tape:
        h = x
        for l in layers[:bi]:
            h = l(h, training=False)
        fmap = layers[bi](h, training=False)
        tape.watch(fmap)
        p = fmap
        for l in layers[bi + 1:]:
            p = l(p, training=False)
        k = int(tf.argmax(p[0]))
        score = p[:, k]
    grads = tape.gradient(score, fmap)
    w = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(fmap * w, axis=-1))[0].numpy()
    cam = cam / (cam.max() + 1e-8)
    cam = np.asarray(Image.fromarray((cam * 255).astype("uint8")).resize((224, 224), Image.BICUBIC), dtype="float32") / 255
    r = np.clip(1.5 - np.abs(4 * cam - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * cam - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * cam - 1), 0, 1)
    rgba = np.stack([r, g, b, np.clip(cam * 1.1, 0, 1) * 0.85], axis=-1)
    buf = io.BytesIO()
    Image.fromarray((rgba * 255).astype("uint8"), "RGBA").save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(), CLASSES[k]


@app.post("/gradcam")
def gradcam():
    img, err = read_image()
    if err:
        return err
    try:
        arr = np.asarray(img.resize((224, 224)), dtype="float32")
        url, label = gradcam_overlay(arr)
        return jsonify(heatmap=url, label=label)
    except Exception as e:
        return jsonify(error=f"Could not build the heatmap: {e}"), 500


@app.get("/api/results")
def results():
    """Model comparison numbers written by compare_models.py."""
    if not os.path.exists("results.json"):
        return jsonify(error="results.json not found"), 404
    with open("results.json") as f:
        return jsonify(json.load(f))


if __name__ == "__main__":
    app.run(debug=True)

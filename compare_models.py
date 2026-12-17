"""
Compare several models on the SAME split and write results.json for the web app.
Run in Colab (GPU):   !DATA_DIR=data python compare_models.py
Optional:  SEEDS=1,2,3 (repeat training, report mean and std)   EPOCHS=8
"""
import os, glob, json, time, random
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, recall_score

IMG, BATCH, SPLIT_SEED = (224, 224), 32, 42
EPOCHS = int(os.environ.get("EPOCHS", "8"))
SEEDS = [int(s) for s in os.environ.get("SEEDS", "42").split(",")]
CLASSES = ["cloudy", "desert", "green_area", "water"]

DATA_DIR = os.environ.get("DATA_DIR", "")
if not DATA_DIR:
    import kagglehub
    DATA_DIR = kagglehub.dataset_download("mahmoudreda55/satellite-image-classification")

paths, labels = [], []
for idx, c in enumerate(CLASSES):
    files = [f for f in glob.glob(os.path.join(DATA_DIR, "**", c, "*"), recursive=True)
             if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    paths += files; labels += [idx] * len(files)
paths, labels = np.array(paths), np.array(labels)
p_train, p_tmp, y_train, y_tmp = train_test_split(paths, labels, test_size=0.2, stratify=labels, random_state=SPLIT_SEED)
p_val, p_test, y_val, y_test = train_test_split(p_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=SPLIT_SEED)
print("train/val/test:", len(p_train), len(p_val), len(p_test))

def load(path, label):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    return tf.image.resize(img, IMG), label

def make_ds(p, y, train=False, seed=0):
    ds = tf.data.Dataset.from_tensor_slices((p, y))
    if train:
        ds = ds.shuffle(len(p), seed=seed)
    return ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH).prefetch(tf.data.AUTOTUNE)

val_ds, test_ds = make_ds(p_val, y_val), make_ds(p_test, y_test)
sample = next(iter(test_ds))[0].numpy()[:30]          # images for the CPU timing test

L = tf.keras.layers
def augment():
    return tf.keras.Sequential([L.RandomFlip("horizontal_and_vertical"), L.RandomRotation(0.1), L.RandomZoom(0.1)])

def transfer(base_fn, pre_fn):
    def build():
        base = base_fn(input_shape=IMG + (3,), include_top=False, weights="imagenet")
        base.trainable = False
        inp = tf.keras.Input(IMG + (3,))
        x = augment()(inp)
        x = L.Lambda(pre_fn)(x)
        x = base(x, training=False)
        x = L.GlobalAveragePooling2D()(x)
        x = L.Dropout(0.2)(x)
        return tf.keras.Model(inp, L.Dense(len(CLASSES), activation="softmax")(x))
    return build

def small_cnn():
    inp = tf.keras.Input(IMG + (3,))
    x = augment()(inp)
    x = L.Rescaling(1 / 255)(x)
    for f in (32, 64, 128):
        x = L.Conv2D(f, 3, activation="relu", padding="same")(x)
        x = L.MaxPooling2D()(x)
    x = L.GlobalAveragePooling2D()(x)
    x = L.Dense(64, activation="relu")(x)
    x = L.Dropout(0.3)(x)
    return tf.keras.Model(inp, L.Dense(len(CLASSES), activation="softmax")(x))

A = tf.keras.applications
MODELS = {
    "Small CNN (from scratch)": (small_cnn, 15),
    "MobileNetV2": (transfer(A.MobileNetV2, A.mobilenet_v2.preprocess_input), EPOCHS),
    "ResNet50": (transfer(A.ResNet50, A.resnet50.preprocess_input), EPOCHS),
    "EfficientNetB0": (transfer(A.EfficientNetB0, A.efficientnet.preprocess_input), EPOCHS),
}

def tflite_stats(model):
    tfl = tf.lite.TFLiteConverter.from_keras_model(model)
    tfl.optimizations = [tf.lite.Optimize.DEFAULT]
    blob = tfl.convert()
    it = tf.lite.Interpreter(model_content=blob)
    it.allocate_tensors()
    inp = it.get_input_details()[0]["index"]
    def once(x):
        it.set_tensor(inp, x[None].astype("float32")); it.invoke()
    for x in sample[:3]:
        once(x)                                        # warm-up
    t = time.time()
    for x in sample:
        once(x)
    return len(blob) / 1e6, (time.time() - t) / len(sample) * 1000

results = []
for name, (build, epochs) in MODELS.items():
    print(f"\n===== {name} =====")
    accs, f1s, recs, secs = [], [], [], []
    for seed in SEEDS:
        random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)
        model = build()
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        t = time.time()
        model.fit(make_ds(p_train, y_train, True, seed), validation_data=val_ds, epochs=epochs, verbose=2,
                  callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True, monitor="val_loss")])
        secs.append(time.time() - t)
        pred = np.argmax(model.predict(test_ds, verbose=0), axis=1)
        accs.append(float(np.mean(pred == y_test)))
        f1s.append(float(f1_score(y_test, pred, average="macro")))
        recs.append(recall_score(y_test, pred, average=None).tolist())
        print(f"seed {seed}: test accuracy {accs[-1]:.4f}")
    mb, ms = tflite_stats(model)                       # size/speed from the last run
    results.append({
        "name": name,
        "acc": float(np.mean(accs)), "acc_std": float(np.std(accs)) if len(accs) > 1 else 0.0,
        "f1": float(np.mean(f1s)),
        "recall": dict(zip(CLASSES, np.mean(recs, axis=0).round(4).tolist())),
        "params_m": model.count_params() / 1e6,
        "tflite_mb": mb, "ms": ms, "train_s": float(np.mean(secs)),
    })

with open("results.json", "w") as f:
    json.dump({"test_size": int(len(p_test)), "seeds": SEEDS, "models": results}, f, indent=2)
print("\nSaved results.json")
for r in sorted(results, key=lambda r: -r["acc"]):
    print(f'{r["name"]:26s} acc {r["acc"]:.4f}  f1 {r["f1"]:.4f}  {r["params_m"]:.2f}M  {r["tflite_mb"]:.1f}MB  {r["ms"]:.1f}ms')

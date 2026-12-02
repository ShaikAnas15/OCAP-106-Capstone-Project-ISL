"""Train a 35-class ISL hand-sign classifier on the cut-outs.

The SSD detector localises the hand well but its coarse feature maps cannot
separate 35 fine-grained signs (letters and digits that differ by a single
finger).  So detection and recognition are split:

* the detector finds *where* the hand is,
* this classifier says *which sign* the hand shows.

A training crop is produced the same way inference produces one: paste a
cut-out on a random background, take the ground-truth box and cut it out
(with a little jitter) before resizing.  Train and inference therefore see
the same kind of image.

Usage::

    python ssd/train_classifier.py --epochs 15 --batch 32
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from keras import layers

from train_ssd import composite

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "ssd" / "data"
CLF_SIZE = 128
CANVAS_SIZE = 192  # match the detector input so the crops look identical


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_split(csv_path: Path, split: str):
    """Return ``([(abs_path, label_id), ...], labels)`` for one split."""
    labels = json.loads((csv_path.parent / "labels.json").read_text(encoding="utf-8"))
    idx = {name: i for i, name in enumerate(labels)}
    rows: list[tuple[str, int]] = []
    with csv_path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["split"] == split:
                rows.append((str(csv_path.parent / row["path"]), idx[row["label"]]))
    return rows, labels


def augment_crop(rng: np.random.Generator, rgb: np.ndarray) -> np.ndarray:
    """Photometric + gentle geometric jitter so the classifier generalises.

    Mirrors the variation seen live (exposure, white balance, noise, tilt)
    without the flips that would turn one sign into another.
    """
    x = rgb.astype(np.float32)

    x *= rng.uniform(0.70, 1.30)                       # brightness
    mean = x.mean()
    x = (x - mean) * rng.uniform(0.70, 1.30) + mean    # contrast
    x = 255.0 * np.power(np.clip(x, 0, 255) / 255.0, rng.uniform(0.70, 1.40))  # gamma

    if rng.random() < 0.5:                             # sensor noise
        x += rng.normal(0.0, rng.uniform(2.0, 10.0), x.shape)

    h, w = x.shape[:2]
    angle = rng.uniform(-10.0, 10.0)                   # gentle tilt
    mat = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    x = cv2.warpAffine(x, mat, (w, h), flags=cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REFLECT_101)
    return np.clip(x, 0.0, 255.0).astype(np.float32)


def make_crop(rng: np.random.Generator, rgba: np.ndarray, size: int = CLF_SIZE,
              augment: bool = True) -> np.ndarray:
    """Composite a cut-out, then crop its box (jittered) and resize to ``size``."""
    canvas, box = composite(rng, rgba, CANVAS_SIZE)  # BGR float, hand pasted at ``box``
    x0, y0, x1, y1 = (box * CANVAS_SIZE).astype(np.float32)
    w, h = x1 - x0, y1 - y0

    # Random padding / shift so the classifier tolerates an imprecise box.
    pad = rng.uniform(-0.05, 0.18)
    x0 -= w * pad * rng.uniform(0.0, 1.0)
    y0 -= h * pad * rng.uniform(0.0, 1.0)
    x1 += w * pad * rng.uniform(0.0, 1.0)
    y1 += h * pad * rng.uniform(0.0, 1.0)

    x0 = int(np.clip(x0, 0, CANVAS_SIZE - 2))
    y0 = int(np.clip(y0, 0, CANVAS_SIZE - 2))
    x1 = int(np.clip(x1, x0 + 2, CANVAS_SIZE))
    y1 = int(np.clip(y1, y0 + 2, CANVAS_SIZE))

    crop = canvas[y0:y1, x0:x1][:, :, ::-1]  # BGR -> RGB
    crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
    return augment_crop(rng, crop) if augment else crop.astype(np.float32)


def make_dataset(rows, batch, seed):
    def gen():
        rng = np.random.default_rng(seed)
        n = len(rows)
        while True:
            path, label = rows[rng.integers(0, n)]   # random sample -> shuffles each epoch
            rgba = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if rgba is None or rgba.shape[2] != 4:
                continue
            yield make_crop(rng, rgba), label

    sig = (
        tf.TensorSpec((CLF_SIZE, CLF_SIZE, 3), tf.float32, name="image"),
        tf.TensorSpec((), tf.int32, name="label"),
    )
    return tf.data.Dataset.from_generator(gen, output_signature=sig).batch(
        batch, drop_remainder=True
    ).prefetch(tf.data.AUTOTUNE)


def snapshot(rows, seed: int, size: int = CLF_SIZE):
    """A fixed ``(images, labels)`` array so validation is comparable each epoch."""
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for path, label in rows:
        rgba = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if rgba is None or rgba.shape[2] != 4:
            continue
        xs.append(make_crop(rng, rgba, size, augment=False))
        ys.append(label)
    return np.asarray(xs, np.float32), np.asarray(ys, np.int32)


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def build_classifier(num_classes: int, size: int = CLF_SIZE):
    """MobileNetV2 + a softmax head; takes raw 0-255 RGB and normalises inside."""
    inp = layers.Input((size, size, 3), name="image")
    x = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="preprocess")(inp)
    base = tf.keras.applications.MobileNetV2(
        input_shape=(size, size, 3), include_top=False, weights="imagenet"
    )
    x = layers.GlobalAveragePooling2D()(base(x))
    x = layers.Dropout(0.25)(x)
    out = layers.Dense(num_classes, activation="softmax", name="sign")(x)
    return tf.keras.Model(inp, out, name="sign_classifier")


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="Train the ISL hand-sign classifier.")
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--epochs", type=int, default=21)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(DATA / "models"))
    args = ap.parse_args()

    data = Path(args.data)
    index = data / "index.csv"
    if not index.exists():
        print(f"Missing {index} - run  python ssd/prepare_data.py  first.")
        return 1

    train_rows, labels = load_split(index, "train")
    test_rows, _ = load_split(index, "test")
    if not train_rows:
        print("No training cut-outs found.")
        return 1
    random.Random(args.seed).shuffle(train_rows)   # break any class / source ordering
    print(f"train: {len(train_rows)}  test: {len(test_rows)}  classes: {len(labels)}")

    steps = max(1, len(train_rows) // args.batch)
    ds = make_dataset(train_rows, args.batch, args.seed)
    x_val, y_val = snapshot(test_rows or train_rows, seed=999)

    schedule = tf.keras.optimizers.schedules.CosineDecay(args.lr, args.epochs * steps)
    model = build_classifier(len(labels))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(schedule),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    best_path = out / "sign_clf.keras"
    best = -1.0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.fit(ds, epochs=1, steps_per_epoch=steps, verbose=0)
        pred = model.predict(x_val, verbose=0).argmax(axis=1)
        acc = float((pred == y_val).mean())
        flag = ""
        if acc > best:
            best = acc
            model.save(best_path)
            flag = "  <- saved"
        print(f"epoch {epoch:2d}/{args.epochs}  val_acc {acc * 100:5.1f}%  "
              f"{time.time() - t0:5.1f}s{flag}")

    (out / "sign_clf.json").write_text(
        json.dumps({"size": CLF_SIZE, "classes": len(labels)}, indent=2), encoding="utf-8"
    )
    print(f"Best val accuracy {best * 100:.1f}%  ->  {best_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

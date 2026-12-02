"""Fine-tune the sign classifier on the real webcam samples from capture.py.

Why a separate trainer: the shipped classifier only ever saw the dark 128x128
dataset cut-outs composited on synthetic backgrounds, so it fails on a real,
bright webcam hand.  This trains on the frames *you* recorded, cropping the
same guide box that the live app will crop, so training and inference finally
match.

Usage::

    python ssd/train_classifier_webcam.py
    python ssd/train_classifier_webcam.py --epochs 15 --batch 32
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from keras import layers

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "ssd" / "data" / "webcam"
MODELS = ROOT / "ssd" / "data" / "models"
CLF_SIZE = 128
BACKGROUND = "_background"


def load_meta(folder: Path):
    meta_path = folder / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"No {meta_path}. Record samples first:  python ssd/capture.py"
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    gx0, gy0, gx1, gy1 = meta["guide_box"]
    return meta["labels"], (gx0, gy0, gx1, gy1)


def collect_rows(folder: Path, labels: list[str]):
    """``([(path, label_id), ...], n_per_class)`` for the sign folders only."""
    rows, counts = [], {}
    for label_id, label in enumerate(labels):
        d = folder / label
        files = sorted(d.glob("*.jpg")) if d.is_dir() else []
        for f in files:
            rows.append((f, label_id))
        counts[label] = len(files)
    return rows, counts


def crop_box(img: np.ndarray, box, jitter: float, rng: np.random.Generator) -> np.ndarray:
    """Crop the guide box (optionally jittered/scaled) and resize to CLF_SIZE."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    side = max(x1 - x0, y1 - y0)
    if jitter:
        side *= 1.0 + rng.uniform(-jitter, jitter)          # zoom in/out a little
        cx += rng.uniform(-jitter, jitter) * side * 0.5     # small shift
        cy += rng.uniform(-jitter, jitter) * side * 0.5
    half = side / 2.0
    ax0, ay0 = int(max(0, cx - half)), int(max(0, cy - half))
    ax1, ay1 = int(min(w, cx + half)), int(min(h, cy + half))
    if ax1 - ax0 < 8 or ay1 - ay0 < 8:
        return np.zeros((CLF_SIZE, CLF_SIZE, 3), np.float32)
    crop = cv2.resize(img[ay0:ay1, ax0:ax1], (CLF_SIZE, CLF_SIZE), interpolation=cv2.INTER_AREA)
    return crop.astype(np.float32)


def augment(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Brightness/contrast/rotation jitter. No flips - mirroring changes a sign."""
    out = rgb * rng.uniform(0.75, 1.30) + rng.uniform(-25.0, 25.0)
    if rng.random() < 0.5:
        ang = rng.uniform(-12.0, 12.0)
        m = cv2.getRotationMatrix2D((CLF_SIZE / 2, CLF_SIZE / 2), ang, 1.0)
        out = cv2.warpAffine(out, m, (CLF_SIZE, CLF_SIZE), borderMode=cv2.BORDER_REPLICATE)
    return np.clip(out, 0, 255).astype(np.float32)


def build_model(num_classes: int, size: int = CLF_SIZE) -> tf.keras.Model:
    inp = layers.Input((size, size, 3), name="image")
    x = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="preprocess")(inp)
    base = tf.keras.applications.MobileNetV2(
        input_shape=(size, size, 3), include_top=False, weights="imagenet"
    )
    base.trainable = False
    x = layers.GlobalAveragePooling2D()(base(x))
    x = layers.Dropout(0.30)(x)
    out = layers.Dense(num_classes, activation="softmax", name="sign")(x)
    model = tf.keras.Model(inp, out, name="sign_classifier_webcam")
    return model, base


def make_dataset(rows, box, batch, seed, jitter):
    def gen():
        rng = np.random.default_rng(seed)
        py_rng = random.Random(seed)
        while True:
            path, label = rows[py_rng.randrange(len(rows))]
            img = cv2.imread(str(path))
            if img is None:
                continue
            crop = crop_box(img[:, :, ::-1], box, jitter, rng)
            yield augment(crop, rng), label

    sig = (
        tf.TensorSpec((CLF_SIZE, CLF_SIZE, 3), tf.float32, name="image"),
        tf.TensorSpec((), tf.int32, name="label"),
    )
    return tf.data.Dataset.from_generator(gen, output_signature=sig).batch(batch, drop_remainder=True).prefetch(tf.data.AUTOTUNE)


def snapshot(rows, box):
    xs, ys = [], []
    for path, label in rows:
        img = cv2.imread(str(path))
        if img is None:
            continue
        xs.append(crop_box(img[:, :, ::-1], box, 0.0, np.random.default_rng(0)))
        ys.append(label)
    return np.asarray(xs, np.float32), np.asarray(ys, np.int32)


def main() -> int:
    ap = argparse.ArgumentParser(description="Fine-tune the sign classifier on webcam samples.")
    ap.add_argument("--data", default=str(WEB))
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--ft-lr", type=float, default=1e-4, help="learning rate after unfreezing the base")
    ap.add_argument("--unfreeze-at", type=int, default=3, help="epoch to unfreeze the last base layers")
    ap.add_argument("--jitter", type=float, default=0.12)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(MODELS))
    args = ap.parse_args()

    folder = Path(args.data)
    labels, box = load_meta(folder)
    rows, counts = collect_rows(folder, labels)
    if not rows:
        print(f"No samples found under {folder} - run  python ssd/capture.py  first.")
        return 1
    print("Samples per class:")
    for lab in labels:
        print(f"  {lab:<3} {counts[lab]}")

    # Hold out the LAST fraction of each sign's frames.  Frames are saved in take
    # order, so this keeps a whole take out of training - a random split would
    # leak near-identical neighbouring frames and report a fake accuracy.
    rng = np.random.default_rng(args.seed)
    train_rows, val_rows = [], []
    for lid in range(len(labels)):
        lab_rows = [r for r in rows if r[1] == lid]
        k = int(args.val_frac * len(lab_rows)) if len(lab_rows) > 2 else 0
        val_rows.extend(lab_rows[len(lab_rows) - k:])
        train_rows.extend(lab_rows[:len(lab_rows) - k])
    rng.shuffle(train_rows)
    print(f"\ntrain {len(train_rows)}  val {len(val_rows)}  classes {len(labels)}  box {box}")

    steps = max(1, len(train_rows) // args.batch)
    ds = make_dataset(train_rows, box, args.batch, args.seed, args.jitter)
    x_val, y_val = snapshot(val_rows, box)

    model, base = build_model(len(labels))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    best_path = out / "sign_clf_webcam.keras"
    best = -1.0
    unfrozen = False

    for epoch in range(1, args.epochs + 1):
        if not unfrozen and epoch > args.unfreeze_at:
            base.trainable = True
            for layer in base.layers[:-40]:
                layer.trainable = False
            unfrozen = True
            print(f"-- unfroze last 40 base layers, lr={args.ft_lr} --")
        lr = args.ft_lr if unfrozen else args.lr
        model.compile(
            optimizer=tf.keras.optimizers.Adam(lr),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        t0 = time.time()
        model.fit(ds, epochs=1, steps_per_epoch=steps, verbose=0)
        acc = float((model.predict(x_val, verbose=0).argmax(1) == y_val).mean())
        flag = ""
        if acc > best:
            best = acc
            model.save(best_path)
            flag = "  <- saved"
        print(f"epoch {epoch:2d}/{args.epochs}  val_acc {acc * 100:5.1f}%  {time.time() - t0:5.1f}s{flag}")

    (out / "sign_clf_webcam.json").write_text(
        json.dumps({"size": CLF_SIZE, "classes": len(labels), "labels": labels,
                    "guide_box": list(box), "source": "webcam"}, indent=2),
        encoding="utf-8",
    )
    print(f"\nBest val accuracy {best * 100:.1f}%  ->  {best_path}")
    print("Note: val is on frames from the same clips, so it is optimistic.")
    print("Verify live:  python ssd/detect.py --clf sign_clf_webcam")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

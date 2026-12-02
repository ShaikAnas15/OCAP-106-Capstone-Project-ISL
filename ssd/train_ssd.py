"""Train the SSD sign detector on the cut-outs built by ``prepare_data.py``.

The cut-outs are hands on a transparent background, so a training sample is
made by pasting a random cut-out onto a random procedural background at a
random position and scale.  That is exactly the augmentation the tutorial's
pipeline relies on: the detector must learn to localise *a hand anywhere*
instead of memorising a fixed frame.

Usage::

    python ssd/train_ssd.py --per-class 120 --epochs 21 --steps 200
    python ssd/train_ssd.py --steps 3 --epochs 1        # smoke test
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

from ssd_model import (
    IMAGE_SIZE,
    SSDTrainer,
    build_anchors,
    detect,
    match_targets,
    ssd_loss,
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "ssd" / "data"


# --------------------------------------------------------------------------- #
# Sample synthesis
# --------------------------------------------------------------------------- #
def make_background(rng: np.random.Generator, size: int) -> np.ndarray:
    """A random smooth background: base grey + gradient + a little noise."""
    base = float(rng.integers(8, 210))
    bg = np.full((size, size, 3), base, np.float32)
    gx = np.linspace(rng.uniform(-45, 45), rng.uniform(-45, 45), size, dtype=np.float32)
    gy = np.linspace(rng.uniform(-45, 45), rng.uniform(-45, 45), size, dtype=np.float32)
    bg += gx[None, :, None] + gy[:, None, None]
    bg += rng.normal(0.0, 6.0, bg.shape).astype(np.float32)
    return np.clip(bg, 0.0, 255.0)


def jitter_image(rng: np.random.Generator, img: np.ndarray) -> np.ndarray:
    """Photometric jitter so the detector meets the exposure/lighting it sees live."""
    x = img.astype(np.float32)
    x *= rng.uniform(0.75, 1.25)                          # brightness
    mean = x.mean()
    x = (x - mean) * rng.uniform(0.80, 1.20) + mean       # contrast
    x = 255.0 * np.power(np.clip(x, 0, 255) / 255.0, rng.uniform(0.80, 1.30))  # gamma
    if rng.random() < 0.30:                               # occasional defocus
        k = int(rng.choice([3, 5]))
        x = cv2.GaussianBlur(x, (k, k), 0)
    if rng.random() < 0.40:                               # sensor noise
        x += rng.normal(0.0, rng.uniform(2.0, 8.0), x.shape)
    return np.clip(x, 0.0, 255.0).astype(np.float32)


def composite(rng: np.random.Generator, rgba: np.ndarray, size: int):
    """Paste ``rgba`` on a fresh background; return ``(image, xyxy box)``."""
    h, w = rgba.shape[:2]
    scale = float(rng.uniform(0.35, 0.95))
    new_w = max(16, int(size * scale))
    new_h = max(16, int(new_w * h / w))
    if new_h >= size:
        new_h = size - 1
        new_w = max(16, int(new_h * w / h))
    rgba = cv2.resize(rgba, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # brightness jitter, then convert to float
    gain = float(rng.uniform(0.75, 1.25))
    colour = np.clip(rgba[:, :, :3].astype(np.float32) * gain, 0, 255)
    alpha = (rgba[:, :, 3:4].astype(np.float32) / 255.0)

    bg = make_background(rng, size)
    x = int(rng.integers(0, size - new_w + 1))
    y = int(rng.integers(0, size - new_h + 1))
    roi = bg[y:y + new_h, x:x + new_w]
    bg[y:y + new_h, x:x + new_w] = colour * alpha + roi * (1.0 - alpha)

    bg = jitter_image(rng, bg)
    box = np.array([x, y, x + new_w, y + new_h], np.float32) / size
    return bg.astype(np.float32), box


def load_index(csv_path: Path, per_class: int):
    """Return ``[(abs_path, class_id), ...]`` with class ids starting at 1."""
    labels = json.loads((csv_path.parent / "labels.json").read_text(encoding="utf-8"))
    idx = {name: i + 1 for i, name in enumerate(labels)}
    buckets: dict[str, list[str]] = {}
    with csv_path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["split"] != "train":
                continue
            buckets.setdefault(row["label"], []).append(
                str(csv_path.parent / row["path"])
            )
    items = []
    for name in labels:
        paths = buckets.get(name, [])
        if per_class and per_class < len(paths):
            take = np.linspace(0, len(paths) - 1, per_class).round().astype(int)
            paths = [paths[i] for i in dict.fromkeys(take.tolist())]
        items += [(p, idx[name]) for p in paths]
    return items, labels


# --------------------------------------------------------------------------- #
# tf.data pipeline
# --------------------------------------------------------------------------- #
def make_dataset(items, n_anchors, anchors_xyxy, anchors_cxcywh, batch, seed):
    def gen():
        rng = np.random.default_rng(seed)
        n = len(items)
        while True:
            path, cid = items[rng.integers(0, n)]
            rgba = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if rgba is None or rgba.shape[2] != 4:
                continue
            image, box = composite(rng, rgba, IMAGE_SIZE)
            cls_t, box_t = match_targets(
                box[None, :], np.array([cid], np.int32), anchors_xyxy, anchors_cxcywh
            )
            yield image, cls_t, box_t

    sig = (
        tf.TensorSpec((IMAGE_SIZE, IMAGE_SIZE, 3), tf.float32, name="image"),
        tf.TensorSpec((n_anchors,), tf.int32, name="cls"),
        tf.TensorSpec((n_anchors, 4), tf.float32, name="box"),
    )
    return tf.data.Dataset.from_generator(gen, output_signature=sig).batch(
        batch, drop_remainder=True
    ).prefetch(tf.data.AUTOTUNE)


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="Train the SSD sign detector.")
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--per-class", type=int, default=120, help="cut-outs per class (0 = all)")
    ap.add_argument("--epochs", type=int, default=21)
    ap.add_argument("--steps", type=int, default=200, help="steps per epoch")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--decay-epochs", type=int, default=0, help="epochs over which the LR decays (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(DATA / "models"))
    args = ap.parse_args()

    data = Path(args.data)
    index = data / "index.csv"
    if not index.exists():
        print(f"Missing {index} - run  python ssd/prepare_data.py  first.")
        return 1

    items, labels = load_index(index, args.per_class)
    if not items:
        print("No training cut-outs found.")
        return 1
    random.Random(args.seed).shuffle(items)     # break any class / source ordering
    print(f"Training cut-outs: {len(items)}  classes: {len(labels)}")

    anchors_xyxy, anchors_cxcywh = build_anchors(IMAGE_SIZE)
    n_anchors = anchors_xyxy.shape[0]
    print(f"Anchors: {n_anchors}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "anchors.npz", xyxy=anchors_xyxy, cxcywh=anchors_cxcywh)
    (out / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")

    ds = make_dataset(items, n_anchors, anchors_xyxy, anchors_cxcywh, args.batch, args.seed)

    span = args.decay_epochs if args.decay_epochs > 0 else args.epochs
    schedule = tf.keras.optimizers.schedules.CosineDecay(
        args.lr, decay_steps=args.steps * max(1, span)
    )
    trainer = SSDTrainer(len(labels), IMAGE_SIZE)
    trainer.compile(optimizer=tf.keras.optimizers.Adam(schedule))

    step = 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        running = 0.0
        for images, cls_t, box_t in ds.take(args.steps):
            with tf.GradientTape() as tape:
                cls_logits, box_offsets = trainer(images, training=True)
                loss, cls_l, box_l = ssd_loss(cls_logits, box_offsets, cls_t, box_t)
            grads = tape.gradient(loss, trainer.trainable_variables)
            trainer.optimizer.apply_gradients(zip(grads, trainer.trainable_variables))
            running += float(loss)
            step += 1
            if step % 25 == 0:
                print(f"  step {step:5d}  loss {running / 25:.3f}  "
                      f"(cls {float(cls_l):.3f} box {float(box_l):.3f})")
                running = 0.0
        print(f"epoch {epoch}/{args.epochs} done in {time.time() - t0:.1f}s")

    model_path = out / "ssd_signs.keras"
    trainer.detector.save(model_path)
    print(f"Saved model -> {model_path}")

    # Quick qualitative check on the first training cut-out.
    path, cid = items[0]
    rgba = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    rng = np.random.default_rng(123)
    image, box = composite(rng, rgba, IMAGE_SIZE)
    cls_logits, box_offsets = trainer(image[None].astype(np.float32), training=False)
    hits = detect(cls_logits[0].numpy(), box_offsets[0].numpy(), anchors_cxcywh)
    print(f"Sanity: true {labels[cid - 1]} box {np.round(box, 2).tolist()}")
    for h in hits[:3]:
        print(f"  -> {labels[h['label'] - 1]:<3} {h['score']:.2f} "
              f"{np.round(h['box'], 2).tolist()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

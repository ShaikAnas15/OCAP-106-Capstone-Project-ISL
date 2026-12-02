"""Measure how well the trained SSD detector actually recognises signs.

Two complementary checks:

* ``composite`` - the held-out test cut-outs pasted onto random backgrounds.
  Gives a clean localisation + classification number (IoU against a known box).
* ``real`` - the original dataset photos, straight from the source folder.
  Tells us whether the detector fires on real frames and picks the right sign.

Usage::

    python ssd/evaluate.py --mode both --per-class 25
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from ssd_model import IMAGE_SIZE, build_anchors, detect
from train_ssd import composite

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "ssd" / "data"
DEFAULT_SRC = Path(r"C:\Users\shaik\Downloads\archive\Indian")


def iou_xyxy(a, b) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def load_model(models: Path):
    import tensorflow as tf

    model = tf.keras.models.load_model(models / "ssd_signs.keras", compile=False)
    labels = json.loads((models / "labels.json").read_text(encoding="utf-8"))
    anchors = np.load(models / "anchors.npz")["cxcywh"]
    return model, labels, anchors


def infer(model, anchors, image_bgr, score, iou):
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    rgb = cv2.resize(rgb, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    logits, offsets = model(rgb[None], training=False)
    return detect(logits[0].numpy(), offsets[0].numpy(), anchors, score, iou)


def read_test_cutouts(data: Path, per_class: int):
    labels = json.loads((data / "labels.json").read_text(encoding="utf-8"))
    buckets: dict[str, list[str]] = {}
    with (data / "index.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["split"] == "test":
                buckets.setdefault(row["label"], []).append(row["path"])
    picks = []
    for name in labels:
        paths = buckets.get(name, [])
        if per_class and len(paths) > per_class:
            take = np.linspace(0, len(paths) - 1, per_class).round().astype(int)
            paths = [paths[i] for i in dict.fromkeys(take.tolist())]
        picks += [(str(data / p), name) for p in paths]
    return picks, labels


def eval_composite(model, anchors, data, labels, per_class, score, iou):
    picks, _ = read_test_cutouts(data, per_class)
    rng = np.random.default_rng(7)
    total = correct = box_ok = any_hit = 0
    for path, name in picks:
        rgba = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if rgba is None or rgba.shape[2] != 4:
            continue
        image, gt = composite(rng, rgba, IMAGE_SIZE)
        hits = infer(model, anchors, image, score, iou)
        total += 1
        if hits:
            any_hit += 1
            top = max(hits, key=lambda h: h["score"])
            if iou_xyxy(top["box"], gt) >= 0.5:
                box_ok += 1
                if labels[top["label"] - 1] == name:
                    correct += 1
    pct = lambda n: 100.0 * n / max(1, total)
    print(f"\n[composite] {total} test cut-outs on random backgrounds")
    print(f"  detected something : {any_hit:4d}  ({pct(any_hit):5.1f}%)")
    print(f"  box IoU >= 0.5     : {box_ok:4d}  ({pct(box_ok):5.1f}%)")
    print(f"  correct sign       : {correct:4d}  ({pct(correct):5.1f}%)")
    return pct(correct)


def eval_real(model, anchors, src, labels, per_class, score, iou):
    total = correct = any_hit = 0
    per_class_acc: dict[str, list[int]] = {}
    for name in labels:
        folder = src / name
        if not folder.is_dir():
            continue
        files = sorted(folder.glob("*.jpg"))
        if per_class and len(files) > per_class:
            take = np.linspace(0, len(files) - 1, per_class).round().astype(int)
            files = [files[i] for i in dict.fromkeys(take.tolist())]
        hit = tot = 0
        for f in files:
            bgr = cv2.imread(str(f))
            if bgr is None:
                continue
            hits = infer(model, anchors, bgr, score, iou)
            total += 1
            tot += 1
            if hits:
                any_hit += 1
                if labels[max(hits, key=lambda h: h["score"])["label"] - 1] == name:
                    correct += 1
                    hit += 1
        per_class_acc[name] = [hit, tot]
    pct = lambda n: 100.0 * n / max(1, total)
    print(f"\n[real] {total} original frames")
    print(f"  detected something : {any_hit:4d}  ({pct(any_hit):5.1f}%)")
    print(f"  correct sign       : {correct:4d}  ({pct(correct):5.1f}%)")
    weak = sorted((n, h / t) for n, (h, t) in per_class_acc.items() if t)
    print("  weakest signs      : " + ", ".join(f"{n} {a * 100:.0f}%" for n, a in weak[:6]))
    print("  strongest signs    : " + ", ".join(f"{n} {a * 100:.0f}%" for n, a in weak[-6:]))
    return pct(correct)


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate the SSD sign detector.")
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--models", default=str(DATA / "models"))
    ap.add_argument("--src", default=str(DEFAULT_SRC))
    ap.add_argument("--mode", choices=["composite", "real", "both"], default="both")
    ap.add_argument("--per-class", type=int, default=25)
    ap.add_argument("--score", type=float, default=0.4)
    ap.add_argument("--iou", type=float, default=0.45)
    args = ap.parse_args()

    models = Path(args.models)
    if not (models / "ssd_signs.keras").exists():
        print(f"No model at {models / 'ssd_signs.keras'} - train first.")
        return 1
    model, labels, anchors = load_model(models)
    print(f"Model: {models / 'ssd_signs.keras'}  classes={len(labels)}")

    if args.mode in ("composite", "both"):
        eval_composite(model, anchors, Path(args.data), labels, args.per_class, args.score, args.iou)
    if args.mode in ("real", "both"):
        eval_real(model, anchors, Path(args.src), labels, args.per_class, args.score, args.iou)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Build an object-detection dataset out of one or more ISL image folders.

Two source styles are supported and can be merged in a single run:

* **dark** (e.g. ``C:\\Users\\shaik\\Downloads\\archive\\Indian``)::

      Indian/<class>/*.jpg        class in {1..9, A..Z}, 128x128 images

  A near-greyscale, *bright* hand on a dark background with a sparse
  coloured-dot pose annotation.

* **webcam** (e.g. ``C:\\Users\\shaik\\Downloads\\archive\\Dataset\\Dataset``)::

      Dataset/<class>/*.jpg       class in {A..Z}, 640x480 video frames

  Real webcam frames: a *shaded* hand on a bright, roughly smooth
  background, again with coloured-dot / connected-line annotations.

Object detection needs a bounding box, so for every picture this script:

1. segments the hand (dark style: bright pixels + coloured dots -> largest
   blob; webcam style: background subtraction -> largest darker blob),
2. crops it out with a soft alpha and stores it as a small RGBA PNG,
3. writes ``labels.json`` / ``label_map.pbtxt`` and a train/test index.

The trainer then composites those cut-outs onto random backgrounds, which
is what lets the detector find a hand anywhere in a live webcam frame.

Usage::

    # combined Indian + Dataset
    python ssd/prepare_data.py \
        --src "C:\\Users\\shaik\\Downloads\\archive\\Indian" \
              "C:\\Users\\shaik\\Downloads\\archive\\Dataset\\Dataset" \
        --per-class 400 --force

    # single source, ASCII sanity check
    python ssd/prepare_data.py --visualize 2
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SRC = Path(r"C:\Users\shaik\Downloads\archive\Indian")
DEFAULT_OUT = ROOT / "ssd" / "data"

SAT_THRESHOLD = 45     # min (max-min) channel spread for a pixel to be a dot
MIN_HAND_AREA = 200    # reject blobs smaller than this
PAD_FRAC = 0.12        # padding added around the cropped hand

# webcam-style segmentation
WEBCAM_BRIGHT = 90     # mean luminance >= this -> bright background / shaded hand
DARK_DELTA = 18        # how much darker than the local background a hand pixel is
MAX_HAND_FRAC = 0.40   # reject blobs covering more than this fraction of the frame


def class_order(names: list[str]) -> list[str]:
    """Digits first (1..9) then letters, matching the dataset's folders."""
    digits = sorted((n for n in names if n.isdigit()), key=int)
    letters = sorted(n for n in names if not n.isdigit())
    return digits + letters


def pick(items: list[str], per_class: int) -> list[str]:
    """Evenly spread the choice over the class (adjacent frames are near dupes)."""
    if per_class <= 0 or per_class >= len(items):
        return items
    idx = np.linspace(0, len(items) - 1, per_class).round().astype(int)
    return [items[i] for i in dict.fromkeys(idx.tolist())]


# --------------------------------------------------------------------------- #
# Segmentation
# --------------------------------------------------------------------------- #
def segment_hand(bgr: np.ndarray) -> np.ndarray | None:
    """Dark-style: boolean mask of the hand = bright pixels plus the coloured dots."""
    rgb = bgr[:, :, ::-1].astype(np.int16)
    mx, mn = rgb.max(axis=2), rgb.min(axis=2)
    luma = mx.astype(np.uint8)
    blur = cv2.GaussianBlur(luma, (5, 5), 0)

    thr, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(float(thr), 30.0)
    mask = ((blur >= thr) | ((mx - mn) > SAT_THRESHOLD)).astype(np.uint8)

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if count <= 1:
        return None
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    hand = ndimage.binary_fill_holes(labels == largest)
    if int(hand.sum()) < MIN_HAND_AREA:
        return None
    return hand


def segment_hand_webcam(bgr: np.ndarray) -> np.ndarray | None:
    """Webcam-style: the shaded hand is *darker* than a smooth bright background.

    Estimate the background with a large median blur, keep pixels that are
    clearly darker than it, then return the largest (filled) blob.  Blobs that
    cover most of the frame are rejected - they mean the background subtraction
    merged the hand into clutter.  Large frames are processed at reduced size
    for speed and the mask is scaled back up.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]

    scale = 1.0
    if max(h, w) > 400:
        scale = 400.0 / max(h, w)
    if scale < 1.0:
        small = cv2.resize(gray, (int(w * scale), int(h * scale)),
                           interpolation=cv2.INTER_AREA)
    else:
        small = gray

    bg = cv2.medianBlur(small, 51)
    diff = bg.astype(np.int16) - small.astype(np.int16)   # hand darker -> positive
    mask = (diff > DARK_DELTA).astype(np.uint8)

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8), iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8), iterations=1)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if count <= 1:
        return None
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = int(stats[largest, cv2.CC_STAT_AREA])

    small_area = float(small.shape[0] * small.shape[1])
    if area < MIN_HAND_AREA * scale * scale or area > MAX_HAND_FRAC * small_area:
        return None

    hand = ndimage.binary_fill_holes(labels == largest).astype(np.uint8)
    if scale < 1.0:
        hand = cv2.resize(hand * 255, (w, h), interpolation=cv2.INTER_NEAREST)
        hand = (hand > 127).astype(bool)
    else:
        hand = hand.astype(bool)
    return hand


def choose_segmenter(bgr: np.ndarray, mode: str):
    """Pick the right segmenter for ``mode`` (auto = by image brightness)."""
    if mode == "dark":
        return segment_hand
    if mode == "webcam":
        return segment_hand_webcam
    mean = float(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).mean())
    return segment_hand_webcam if mean >= WEBCAM_BRIGHT else segment_hand


def cutout(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Crop the hand to its bounding box and return an RGBA image."""
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    pad = int(PAD_FRAC * max(y1 - y0, x1 - x0, 1))
    h, w = bgr.shape[:2]
    y0, x0 = max(0, y0 - pad), max(0, x0 - pad)
    y1, x1 = min(h - 1, y1 + pad), min(w - 1, x1 + pad)

    crop = bgr[y0:y1 + 1, x0:x1 + 1]
    alpha = (mask[y0:y1 + 1, x0:x1 + 1].astype(np.uint8)) * 255
    alpha = cv2.GaussianBlur(alpha, (3, 3), 0)  # soft edge, less halo
    return np.dstack([crop, alpha])


def ascii_preview(bgr: np.ndarray, mask: np.ndarray, cols: int = 44) -> str:
    rows = max(1, int(cols * bgr.shape[0] / bgr.shape[1] / 2))
    small = cv2.resize(mask.astype(np.uint8), (cols, rows), interpolation=cv2.INTER_AREA)
    return "\n".join("".join("#" if v else "." for v in row) for row in small)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def gather_images(src_roots: list[Path]) -> dict[str, list[str]]:
    """Merge ``src/<class>/*.jpg`` from every root into ``{class: [paths]}``.

    Files from the different roots are *interleaved* (round-robin) instead of
    concatenated, so a class that exists in both sources ends up with samples
    from each source spread evenly through the list rather than all of one
    source followed by all of the other.
    """
    per_root: list[dict[str, list[str]]] = []
    for root in src_roots:
        found: dict[str, list[str]] = {}
        for folder in sorted(p for p in root.iterdir() if p.is_dir()):
            files = sorted(str(p) for p in folder.glob("*.jpg"))
            if files:
                found[folder.name] = files
        per_root.append(found)

    classes = sorted({name for d in per_root for name in d})
    merged: dict[str, list[str]] = {}
    for name in classes:
        lists = [d.get(name, []) for d in per_root]
        merged[name] = interleave(lists)
    return merged


def interleave(lists: list[list[str]]) -> list[str]:
    """Round-robin merge of several lists (keeps each list's own order)."""
    out: list[str] = []
    idx = [0] * len(lists)
    total = sum(len(lst) for lst in lists)
    while len(out) < total:
        for k, lst in enumerate(lists):
            if idx[k] < len(lst):
                out.append(lst[idx[k]])
                idx[k] += 1
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the SSD detection dataset.")
    parser.add_argument("--src", nargs="+", default=[str(DEFAULT_SRC)],
                        help="one or more source folders (each holds <class>/*.jpg)")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--per-class", type=int, default=400, help="images per class (0 = all)")
    parser.add_argument("--test-frac", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for shuffling + split")
    parser.add_argument("--mode", choices=["auto", "dark", "webcam"], default="auto",
                        help="segmentation style (auto = per-image by brightness)")
    parser.add_argument("--visualize", type=int, default=0, help="print N ASCII masks per class")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    roots = [Path(s) for s in args.src]
    missing = [r for r in roots if not r.is_dir()]
    if missing:
        for r in missing:
            print(f"Source not found: {r}")
        return 1

    out = Path(args.out)
    if out.exists() and not args.force:
        print(f"{out} already exists - pass --force to rebuild.")
        return 1

    images = gather_images(roots)
    labels = class_order([n for n in images if images[n]])
    if not labels:
        print("No <class>/*.jpg folders found under the given --src roots.")
        return 1
    print(f"Sources: {', '.join(str(r) for r in roots)}")
    print(f"Classes ({len(labels)}): {', '.join(labels)}")

    cut_dir = out / "cutouts"
    rng = random.Random(args.seed)
    rows: list[tuple[str, str, str]] = []
    total = kept = 0

    for label in labels:
        pool = images[label][:]
        rng.shuffle(pool)                 # mix the two sources before sampling
        chosen = pick(pool, args.per_class)
        (cut_dir / label).mkdir(parents=True, exist_ok=True)
        n_ok = 0
        for i, ref in enumerate(chosen):
            total += 1
            bgr = cv2.imread(ref)
            if bgr is None:
                continue
            segmenter = choose_segmenter(bgr, args.mode)
            mask = segmenter(bgr)
            if mask is None:
                continue
            rgba = cutout(bgr, mask)
            name = f"{label}_{i:04d}.png"
            cv2.imwrite(str(cut_dir / label / name), rgba)
            split = "test" if rng.random() < args.test_frac else "train"
            rows.append((split, label, f"cutouts/{label}/{name}"))
            n_ok += 1
            if args.visualize and i < args.visualize:
                print(f"\n--- {label} {Path(ref).name} mask ---\n{ascii_preview(bgr, mask)}")
        kept += n_ok
        print(f"  {label:<3} kept {n_ok}/{len(chosen)}")

    if not rows:
        print("Nothing was segmented - check the source folders.")
        return 1

    out.mkdir(parents=True, exist_ok=True)
    with (out / "index.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["split", "label", "path"])
        writer.writerows(rows)

    (out / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
    with (out / "label_map.pbtxt").open("w", encoding="utf-8") as fh:
        for i, name in enumerate(labels, start=1):
            fh.write(f"item {{ id: {i}  name: '{name}' }}\n")

    train = sum(1 for r in rows if r[0] == "train")
    print(f"\nKept {kept}/{total} images -> {out}")
    print(f"train={train}  test={len(rows) - train}  classes={len(labels)}")
    print("Next:  python ssd/train_ssd.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

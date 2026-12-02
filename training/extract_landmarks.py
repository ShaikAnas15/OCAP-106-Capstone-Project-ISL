"""Turn the ISL image dataset into the landmark CSV the trainer reads.

The dataset ships 640x480 webcam frames laid out as ``Dataset/<LETTER>/Image_*.jpg``.
The hand itself is almost greyscale — MediaPipe finds no hand in these pictures —
but a sparse overlay of coloured dots runs along the fingers. Those dots are the
pose annotation: they clump into one chain per finger, and each chain turns into
the very same 21-point hand the browser's MediaPipe landmarks produce (both go
through :func:`recognition.compose_hand_points`).

Every picture contributes rows in both hand slots and both chiralities, so the
model does not care which hand — or which way round — the webcam reports.
Output is the format ``training/train.py`` reads: ``label,f0..f125,group_id``.

Usage
-----
    python training/extract_landmarks.py                                  # D:\\archive\\Dataset
    python training/extract_landmarks.py --per-class 400 --force
    python training/extract_landmarks.py --src D:\\archive.zip --workers 8
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from recognition import (  # noqa: E402
    FEATURES_PER_HAND,
    FEATURE_SIZE,
    canonical_from_points,
    compose_hand_points,
)

DEFAULT_SRC = Path(r"D:\archive\Dataset")
DEFAULT_OUT = ROOT / "training" / "dataset" / "landmarks.csv"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

SAT_THRESHOLD = 45   # how colourful a pixel must be to count as a dot
MIN_DOT_AREA = 2     # blobs smaller than this are noise
MIN_DOTS = 6         # a hand needs at least this many dots to decode
ANGLE_GAP = 26.0     # degrees separating two finger chains
MAX_FINGERS = 5
MIRROR_X = np.array([-1.0, 1.0], dtype=np.float64)


# --------------------------------------------------------------------------- #
# Sources
# --------------------------------------------------------------------------- #
def scan(src: Path) -> tuple[dict[str, list[str]], str]:
    """Group image references by class label and describe the source."""
    if src.suffix.lower() == ".zip":
        if not src.exists():
            raise SystemExit(f"Source zip not found: {src}")
        groups: dict[str, list[str]] = {}
        with zipfile.ZipFile(src) as zip_file:
            for name in zip_file.namelist():
                parts = name.split("/")
                if len(parts) >= 3 and parts[1] and Path(name).suffix.lower() in IMAGE_SUFFIXES:
                    groups.setdefault(parts[1], []).append(name)
        return groups, str(src)

    if not src.is_dir():
        raise SystemExit(f"Source not found: {src}")
    groups = {}
    for folder in sorted(p for p in src.iterdir() if p.is_dir()):
        images = [str(p) for p in sorted(folder.rglob("*")) if p.suffix.lower() in IMAGE_SUFFIXES]
        if images:
            groups[folder.name] = images
    return groups, str(src)


def pick(items: list[str], per_class: int) -> list[str]:
    """Evenly spread the selection across a class instead of taking a block.

    Neighbouring frames of the same recording are nearly identical, so taking
    a contiguous slice would train on one hand pose only.
    """
    if per_class <= 0 or per_class >= len(items):
        return items
    idx = np.linspace(0, len(items) - 1, per_class).round().astype(int)
    return [items[i] for i in dict.fromkeys(idx.tolist())]


# --------------------------------------------------------------------------- #
# Dot decoding
# --------------------------------------------------------------------------- #
def dots_of(image: np.ndarray, threshold: int = SAT_THRESHOLD) -> np.ndarray:
    """Centre of every coloured dot, as ``[x, y]`` pixels.

    Uses ``np.bincount`` rather than ``ndimage.center_of_mass``: the latter cost
    ~100 ms per picture because it iterates the label list in Python.
    """
    arr = image
    if arr.dtype.kind in "ui":
        arr = arr.astype(np.int16)
    saturation = arr.max(axis=2) - arr.min(axis=2)
    mask = saturation > threshold
    labels, count = ndimage.label(mask, structure=np.ones((3, 3)))
    if count == 0:
        return np.empty((0, 2), dtype=np.float64)

    ys, xs = np.nonzero(mask)
    flat = labels[ys, xs]
    counts = np.bincount(flat, minlength=count + 1)
    sum_x = np.bincount(flat, weights=xs.astype(np.float64), minlength=count + 1)
    sum_y = np.bincount(flat, weights=ys.astype(np.float64), minlength=count + 1)

    keep = np.flatnonzero(counts[1:] >= MIN_DOT_AREA) + 1
    if keep.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    return np.column_stack([sum_x[keep] / counts[keep], sum_y[keep] / counts[keep]])


def cluster_by_angle(dots: np.ndarray, gap: float = ANGLE_GAP, maxk: int = MAX_FINGERS):
    """Split the dots into finger chains by the gaps between their angles."""
    center = dots.mean(axis=0)
    angles = np.degrees(np.arctan2(*(dots - center).T[::-1]))
    order = np.argsort(angles)
    ordered = angles[order]
    gaps = np.diff(np.concatenate([ordered, [ordered[0] + 360.0]]))
    labels = np.zeros(len(dots), dtype=int)
    cluster = 0
    for i in range(1, len(dots)):
        if gaps[i - 1] > gap:
            cluster += 1
        labels[order[i]] = cluster

    # Merge the two closest chains until at most ``maxk`` remain.
    while len(set(labels.tolist())) > maxk:
        keys = sorted(set(labels.tolist()))
        centroids = {key: dots[labels == key].mean(axis=0) for key in keys}
        best = None
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                distance = float(np.linalg.norm(centroids[a] - centroids[b]))
                if best is None or distance < best[0]:
                    best = (distance, a, b)
        labels[labels == best[2]] = best[1]

    keys = sorted(set(labels.tolist()))
    remap = {key: i for i, key in enumerate(keys)}
    return center, np.array([remap[key] for key in labels.tolist()])


def decode_hand(image: np.ndarray):
    """Return ``(palm centre, [(base, tip), ...])`` for one picture, or None."""
    dots = dots_of(image)
    if len(dots) < MIN_DOTS:
        return None
    center, labels = cluster_by_angle(dots)
    fingers = []
    for key in range(int(labels.max()) + 1):
        chain = dots[labels == key]
        radii = np.linalg.norm(chain - center, axis=1)
        base = chain[int(np.argmin(radii))]
        tip = chain[int(np.argmax(radii))]
        if np.linalg.norm(tip - base) < 1e-6:
            outward = base - center
            tip = base + outward / max(float(np.linalg.norm(outward)), 1e-6) * 40.0
        fingers.append((base, tip))
    return center, fingers


def mirror_decoded(decoded):
    """Flip a decoded hand about the vertical axis.

    ``compose_hand_points`` is deterministic given ``(centre, fingers)``, so
    mirroring the decoded fingers is exactly what re-decoding the flipped
    picture would produce — for half the work.
    """
    center, fingers = decoded
    return (
        np.asarray(center, dtype=np.float64) * MIRROR_X,
        [tuple(point * MIRROR_X for point in finger) for finger in fingers],
    )


def hand_points(image: np.ndarray) -> np.ndarray | None:
    """The 21 canonical points for one picture, or None if no hand decodes."""
    decoded = decode_hand(image)
    if decoded is None:
        return None
    return compose_hand_points(*decoded)


# --------------------------------------------------------------------------- #
# Parallel workers
# --------------------------------------------------------------------------- #
_READER = None


def _init_worker(src: str) -> None:
    global _READER
    path = Path(src)
    if path.suffix.lower() == ".zip":
        _READER = zipfile.ZipFile(path).read
    else:
        _READER = lambda ref: Path(ref).read_bytes()  # noqa: E731


def _process(task: tuple[str, int, str]):
    """Decode one picture into its four CSV rows (both hands, both slots)."""
    label, source_index, ref = task
    image = np.asarray(Image.open(io.BytesIO(_READER(ref))).convert("RGB"))
    decoded = decode_hand(image)
    if decoded is None:
        return label, []
    rows = []
    group_id = f"source:{label}:{source_index:06d}"
    for hand in (compose_hand_points(*decoded), compose_hand_points(*mirror_decoded(decoded))):
        feats = canonical_from_points(hand)
        for offset in (0, FEATURES_PER_HAND):
            row = np.zeros(FEATURE_SIZE, dtype=np.float32)
            row[offset:offset + FEATURES_PER_HAND] = feats
            rows.append([label] + [f"{float(v):.6f}" for v in row] + [group_id])
    return label, rows


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(
        description="Decode the dataset's coloured dots into the trainer's CSV."
    )
    parser.add_argument("--src", default=str(DEFAULT_SRC), help="dataset folder or zip")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="CSV to write")
    parser.add_argument(
        "--per-class",
        type=int,
        default=400,
        help="images per class (0 = all ~2000; frames are near-duplicates)",
    )
    parser.add_argument("--workers", type=int, default=0, help="processes (0 = all cores)")
    parser.add_argument("--force", action="store_true", help="overwrite --out if it exists")
    args = parser.parse_args()

    out_path = Path(args.out)
    if out_path.exists() and not args.force:
        print(f"{out_path} already exists.")
        print("Re-run with --force to overwrite it (this replaces the whole file).")
        return 1

    groups, src_str = scan(Path(args.src))
    if not groups:
        print(f"No labelled images found under {args.src}.")
        return 1
    labels = sorted(groups)
    selections = {label: pick(groups[label], args.per_class) for label in labels}
    tasks = [
        (label, index, ref)
        for label in labels
        for index, ref in enumerate(selections[label])
    ]
    workers = args.workers or max(1, (os.cpu_count() or 2) - 1)
    print(f"Classes: {len(labels)} ({', '.join(labels)})")
    print(f"Images to process: {len(tasks)}  (per class: {args.per_class or 'all'})")
    print(f"Workers: {workers}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    written = 0
    missed: dict[str, int] = {}
    done = 0

    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["label"] + [f"f{i}" for i in range(FEATURE_SIZE)] + ["group_id"])

        if workers <= 1:
            _init_worker(src_str)
            results = map(_process, tasks)
            pool = None
        else:
            pool = ProcessPoolExecutor(
                max_workers=workers, initializer=_init_worker, initargs=(src_str,)
            )
            results = pool.map(_process, tasks, chunksize=16)

        try:
            for label, rows in results:
                if rows:
                    writer.writerows(rows)
                    written += len(rows)
                else:
                    missed[label] = missed.get(label, 0) + 1
                done += 1
                if done % 2000 == 0:
                    elapsed = time.time() - started
                    print(
                        f"  {done}/{len(tasks)} images  ({done / max(elapsed, 1e-6):.0f}/s)",
                        flush=True,
                    )
        finally:
            if pool is not None:
                pool.shutdown()

    elapsed = time.time() - started
    print(f"\nWrote {written} rows -> {out_path}")
    for label in labels:
        total = len(selections[label])
        bad = missed.get(label, 0)
        print(f"  {label:<4} {total - bad:>5}/{total:<5} images decoded   no-hand: {bad:>3} ({bad / max(total, 1):5.1%})")
    print(f"Took {elapsed:.1f}s ({len(tasks) / max(elapsed, 1e-6):.0f} images/s)")
    print("Next:  python training/train.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

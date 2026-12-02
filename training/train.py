"""Compare and train an ISL sign classifier with leakage-aware validation.

Workflow
--------
1. Build the feature CSV:  ``python training/extract_landmarks.py --per-class 600 --force``
2. Train:                 ``python training/train.py``
3. In the app press "Reload model" (no server restart needed).

Validation
----------
Every image contributes four near-duplicate rows (two hand slots x two
chiralities). Those copies share a ``group_id`` and are *never* split across
train/test — otherwise the score is meaningless. The holdout is randomised per
class and repeated over several seeds, so the reported numbers are a mean
instead of one lucky shuffle.

``--augment-copies`` adds randomly rotated + jittered copies of the training
rows only, which teaches the model that a tilted hand is the same sign.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

import joblib  # noqa: E402
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import accuracy_score, classification_report, f1_score  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402

from recognition import (  # noqa: E402
    FEATURES_PER_HAND,
    FEATURE_SIZE,
    LABELS_PATH,
    LANDMARKS_PER_HAND,
    MODEL_DIR,
    MODEL_PATH,
    NUM_HANDS,
)

DEFAULT_CSV = ROOT / "training" / "dataset" / "landmarks.csv"
TRAIN_PROBE_ROWS = 4000  # rows used for the (approximate) training accuracy


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_dataset(csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X: list[list[float]] = []
    y: list[str] = []
    groups: list[str] = []
    with csv_path.open(newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if not header:
            return (
                np.empty((0, FEATURE_SIZE), dtype=np.float32),
                np.empty(0, dtype=object),
                np.empty(0, dtype=object),
            )
        feature_columns = [header.index(f"f{i}") for i in range(FEATURE_SIZE) if f"f{i}" in header]
        group_column = header.index("group_id") if "group_id" in header else None
        for row in reader:
            if len(feature_columns) != FEATURE_SIZE or len(row) <= max(feature_columns):
                continue
            y.append(row[0].strip())
            X.append([float(row[i]) for i in feature_columns])
            groups.append(
                row[group_column].strip()
                if group_column is not None and len(row) > group_column
                else ""
            )

    # Legacy extractor output has four consecutive rows per image (two hand
    # slots x two chiralities). Keep those copies together during validation.
    if not any(groups):
        cursor = 0
        while cursor < len(groups):
            label = y[cursor]
            end = cursor
            while end < len(groups) and y[end] == label:
                end += 1
            block = end - cursor
            copies = 4 if block % 4 == 0 else 1
            for row_index in range(cursor, end):
                groups[row_index] = f"legacy:{label}:{(row_index - cursor) // copies:06d}"
            cursor = end
    else:
        groups = [g or f"sample:{i}" for i, g in enumerate(groups)]

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y, dtype=object),
        np.asarray(groups, dtype=object),
    )


def randomized_group_split(
    y: np.ndarray,
    groups: np.ndarray,
    test_size: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Randomly hold out groups within each class without splitting a group."""
    train_idx: list[int] = []
    test_idx: list[int] = []
    rng = random.Random(seed)
    for label in sorted(set(y.tolist())):
        label_indices = np.flatnonzero(y == label)
        class_groups = list(dict.fromkeys(groups[label_indices].tolist()))
        if len(class_groups) < 2:
            continue
        rng.shuffle(class_groups)
        test_count = max(1, int(round(len(class_groups) * test_size)))
        test_groups = set(class_groups[:test_count])
        for index in label_indices:
            (test_idx if groups[index] in test_groups else train_idx).append(int(index))
    if not train_idx or not test_idx:
        raise ValueError("Could not make a grouped holdout; collect at least two sessions per sign.")
    return np.asarray(train_idx), np.asarray(test_idx)


# --------------------------------------------------------------------------- #
# Random augmentation
# --------------------------------------------------------------------------- #
def augment_features(
    X: np.ndarray,
    y: np.ndarray,
    copies: int,
    spread_deg: float,
    jitter: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Add rotated/jittered copies of the rows, keeping the same labels.

    Features are already centred and scaled, so rotating the stored 2-D points
    and re-canonicalising yields a valid new sample. Only random *roll* and
    landmark noise are added: translation and scale are already normalised away,
    and the dataset supplies both chiralities itself.
    """
    if copies <= 0:
        return X, y
    rng = np.random.default_rng(seed)
    rows = X.reshape(len(X), NUM_HANDS, LANDMARKS_PER_HAND, 3)
    present = np.abs(rows).sum(axis=(2, 3)) > 0  # (n, hands)
    out_X: list[np.ndarray] = [X]
    out_y: list[np.ndarray] = [y]
    for _ in range(copies):
        angle = np.radians(rng.uniform(-spread_deg, spread_deg, size=(len(X), NUM_HANDS)))
        cos, sin = np.cos(angle), np.sin(angle)
        xy = rows[:, :, :, :2]
        x = xy[..., 0] * cos - xy[..., 1] * sin
        y_axis = xy[..., 0] * sin + xy[..., 1] * cos
        rotated = np.stack([x, y_axis], axis=-1)
        if jitter:
            rotated = rotated + rng.normal(0.0, jitter, rotated.shape).astype(np.float32)
        centered = rotated - rotated.mean(axis=2, keepdims=True)
        scale = np.maximum(
            np.linalg.norm(centered, axis=3).max(axis=2, keepdims=True), 1e-6
        )
        normed = (centered / scale[..., None]) * present[:, :, None, None]
        block = np.concatenate(
            [normed, np.zeros((len(X), NUM_HANDS, LANDMARKS_PER_HAND, 1), dtype=np.float32)],
            axis=3,
        )
        out_X.append(block.reshape(len(X), -1).astype(np.float32))
        out_y.append(y)
    return np.concatenate(out_X), np.concatenate(out_y)


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def candidate_models() -> dict[str, object]:
    """Every candidate supports ``predict_proba``, which the app calls.

    Deliberately kept to three low-memory families: the pickled model ships with
    the app, so a 500-tree forest or a stored training set is not acceptable.
    """
    return {
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=150,
            max_features=0.6,
            min_samples_leaf=4,
            max_depth=22,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        ),
        "Histogram Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=140,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=1.0,
            learning_rate=0.09,
            random_state=42,
        ),
        "Neural Network": MLPClassifier(
            hidden_layer_sizes=(192, 96),
            alpha=1e-4,
            batch_size=256,
            learning_rate_init=1e-3,
            max_iter=150,
            early_stopping=True,
            n_iter_no_change=8,
            random_state=42,
        ),
    }


def benchmark(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    seeds: list[int],
    test_size: float,
    augment_copies: int,
    spread_deg: float,
    jitter: float,
) -> list[dict[str, object]]:
    """Score every candidate over several randomised grouped holdouts."""
    results: list[dict[str, object]] = []
    for name, factory in candidate_models().items():
        per_seed = []
        for seed in seeds:
            train_idx, test_idx = randomized_group_split(y, groups, test_size, seed)
            X_train, y_train = X[train_idx], y[train_idx]
            if augment_copies:
                X_train, y_train = augment_features(
                    X_train, y_train, augment_copies, spread_deg, jitter, seed
                )
            # Each seed needs a fresh, unfitted estimator.
            model = type(factory)(**factory.get_params())
            model.fit(X_train, y_train)
            predicted = model.predict(X[test_idx])
            accuracy = accuracy_score(y[test_idx], predicted)
            macro_f1 = f1_score(y[test_idx], predicted, average="macro", zero_division=0)
            # Score training accuracy on a subsample: predicting every training
            # row is quadratic for distance-based models and adds nothing.
            probe_size = min(TRAIN_PROBE_ROWS, X_train.shape[0])
            probe_idx = np.random.default_rng(seed).choice(
                X_train.shape[0], size=probe_size, replace=False
            )
            train_accuracy = accuracy_score(
                y_train[probe_idx], model.predict(X_train[probe_idx])
            )
            per_seed.append(
                {
                    "seed": seed,
                    "accuracy": accuracy,
                    "macro_f1": macro_f1,
                    "gap": train_accuracy - accuracy,
                    "rows": int(X_train.shape[0]),
                    "model": model,
                    "predicted": predicted,
                }
            )
            print(
                f"    seed={seed:<4} acc={accuracy:.3f}  macro-F1={macro_f1:.3f}  "
                f"train={train_accuracy:.3f}  gap={train_accuracy - accuracy:+.3f}",
                flush=True,
            )
        results.append(
            {
                "name": name,
                "model": factory,
                "accuracy": float(np.mean([s["accuracy"] for s in per_seed])),
                "macro_f1": float(np.mean([s["macro_f1"] for s in per_seed])),
                "gap": float(np.mean([s["gap"] for s in per_seed])),
                "spread": float(np.std([s["macro_f1"] for s in per_seed])),
                "rows": per_seed[0]["rows"],
                "last_model": per_seed[-1]["model"],
                "last_predicted": per_seed[-1]["predicted"],
            }
        )
    return results


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(description="Train the ISL sign classifier.")
    parser.add_argument("--csv", default=str(DEFAULT_CSV), help="landmark CSV to train on")
    parser.add_argument("--test-size", type=float, default=0.2, help="holdout fraction")
    parser.add_argument("--seeds", default="42,7", help="comma-separated holdout seeds")
    parser.add_argument("--augment-copies", type=int, default=0, help="extra random copies (0 = off)")
    parser.add_argument("--spread", type=float, default=15.0, help="max rotation in degrees")
    parser.add_argument("--jitter", type=float, default=0.01, help="landmark noise stddev")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        print(f"No dataset found at {csv_path}.")
        print("Build it first:  python training/extract_landmarks.py --per-class 600 --force")
        return 1

    X, y, groups = load_dataset(csv_path)
    if X.shape[0] == 0:
        print("Dataset is empty - nothing to train on.")
        return 1
    if X.shape[1] != FEATURE_SIZE:
        print(f"Expected {FEATURE_SIZE} features per row, got {X.shape[1]}.")
        return 1

    counts = Counter(y.tolist())
    labels = sorted(counts)
    print(f"Samples: {X.shape[0]}   Classes: {len(labels)}   Unique images: {len(set(groups.tolist()))}")
    if len(labels) < 2:
        print("\nNeed at least two different signs to train a classifier.")
        return 1
    thin = [label for label, count in counts.items() if count < 12]
    if thin:
        print(f"Warning: few samples for {', '.join(sorted(thin))}; accuracy will be poor there.")

    seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
    print(
        f"\nRandomised grouped holdout: {len(seeds)} seed(s) {seeds}, "
        f"test_size={args.test_size}, augment-copies={args.augment_copies}"
    )
    results = benchmark(
        X,
        y,
        groups,
        seeds,
        args.test_size,
        args.augment_copies,
        args.spread,
        args.jitter,
    )

    print("\nSummary (mean over seeds):")
    for result in sorted(results, key=lambda item: -item["macro_f1"]):
        print(
            f"  {result['name']:<28} acc={result['accuracy']:.3f}  "
            f"macro-F1={result['macro_f1']:.3f}  gap={result['gap']:+.3f}  "
            f"sd={result['spread']:.3f}"
        )

    best_macro_f1 = max(result["macro_f1"] for result in results)
    near_best = [result for result in results if result["macro_f1"] >= best_macro_f1 - 0.015]
    selected = min(near_best, key=lambda result: (result["gap"], -result["macro_f1"]))
    print(
        f"\nSelected: {selected['name']}  (within 0.015 macro-F1 of best; "
        f"smallest train-test gap {selected['gap']:+.3f})"
    )

    # Per-sign recall on the last holdout, reusing that seed's fitted model.
    _, test_idx = randomized_group_split(y, groups, args.test_size, seeds[-1])
    report = classification_report(
        y[test_idx],
        selected["last_predicted"],
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    print("Per-sign recall:")
    for label in labels:
        print(f"  {label:<4} {report[label]['recall']:.3f}")
    worst = sorted(labels, key=lambda label: report[label]["recall"])[:5]
    weakest = ", ".join(f"{label} ({report[label]['recall']:.2f})" for label in worst)
    print(f"  weakest: {weakest}")

    # Refit the winner on everything (with the same augmentation) for deployment.
    print("\nRefitting selected model on all samples...", flush=True)
    X_all, y_all = X, y
    if args.augment_copies:
        X_all, y_all = augment_features(
            X, y, args.augment_copies, args.spread, args.jitter, seed=1234
        )
    final = type(selected["model"])(**selected["model"].get_params())
    final.fit(X_all, y_all)

    Path(MODEL_DIR).mkdir(parents=True, exist_ok=True)
    joblib.dump(final, MODEL_PATH, compress=3)
    Path(LABELS_PATH).write_text(json.dumps(labels, indent=2), encoding="utf-8")
    size_mb = Path(MODEL_PATH).stat().st_size / 1e6
    print(f"Saved model -> {MODEL_PATH}  ({size_mb:.1f} MB)")
    print(f"Saved labels -> {LABELS_PATH}  ({len(labels)} classes)")
    print("Press 'Reload model' in the web app to start using it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

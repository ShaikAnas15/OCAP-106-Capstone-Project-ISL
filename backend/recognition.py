"""Landmark feature extraction and sign classification for ISL Chat.

Two recognisers feed the chat:

* the browser runs MediaPipe's **pretrained gesture recognizer**, which
  classifies 8 gestures with zero training (see :data:`GESTURE_WORDS`);
* optionally a **custom scikit-learn MLP** trained on landmarks captured in
  the browser, which can add any vocabulary the built-in gestures lack.

The built-in gestures are used when no custom model is loaded, or when the
custom model is not confident enough. The exact same :func:`build_features`
is used when collecting training samples and when predicting, so the
frontend pipeline and the training pipeline can never drift apart.
"""

from __future__ import annotations

import json
import os
from typing import Any, Sequence

import numpy as np

LANDMARKS_PER_HAND = 21
NUM_HANDS = 2
FEATURES_PER_HAND = LANDMARKS_PER_HAND * 3
FEATURE_SIZE = FEATURES_PER_HAND * NUM_HANDS

# A prediction below this probability is reported as "no sign".
CONFIDENCE_THRESHOLD = 0.55
SEQUENCE_FRAME_THRESHOLD = 0.45
SEQUENCE_MARGIN_THRESHOLD = 0.08
SEQUENCE_SMOOTHING_RADIUS = 2
SEQUENCE_MIN_FRAMES = 3
SEQUENCE_SEGMENT_THRESHOLD = 0.55

# Reference frame proportions. The dataset was decoded from 4:3 (640x480)
# pictures, so the app's own camera uses the same ratio by default.
DEFAULT_ASPECT = 4.0 / 3.0

# The 8 classes of MediaPipe's pretrained gesture recognizer, mapped to words.
# "Unknown"/"None" are intentionally absent: they mean "no gesture".
GESTURE_WORDS: dict[str, str] = {
    "Thumb_Up": "yes",
    "Thumb_Down": "no",
    "Open_Palm": "hello",
    "Closed_Fist": "stop",
    "Pointing_Up": "wait",
    "Victory": "peace",
    "ILoveYou": "i love you",
}

# MediaPipe's own score for a gesture has to clear this to be used.
GESTURE_MIN_SCORE = 0.5


def gesture_word(label: str | None, score: float = 1.0) -> str | None:
    """Map a MediaPipe gesture class to a word, or None if unusable."""
    if not label or score < GESTURE_MIN_SCORE:
        return None
    return GESTURE_WORDS.get(label)


MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
MODEL_PATH = os.path.join(MODEL_DIR, "isl_model.joblib")
LABELS_PATH = os.path.join(MODEL_DIR, "labels.json")


# MediaPipe landmark layout: wrist 0, then 4 joints per finger. Each finger is
# described by its base and tip, i.e. the "five fingers fanning out of a palm
# centre" shape that :func:`compose_hand_points` turns into 21 points.
FINGER_JOINTS: tuple[tuple[int, int], ...] = ((2, 4), (5, 8), (9, 12), (13, 16), (17, 20))


def compose_hand_points(
    center: Sequence[float],
    fingers: Sequence[Sequence[Sequence[float]]],
) -> np.ndarray:
    """Turn a palm centre + five ``(base, tip)`` fingers into 21 points.

    Fingers are ordered by signed angle around the longest one, so the same
    hand shape always yields the same point order. The browser (MediaPipe
    landmarks) and the dataset decoder (coloured-dot chains) both go through
    here — that shared recipe is what lets a model trained on the pictures
    drive the live webcam.
    """
    centre = np.asarray(center, dtype=np.float32).reshape(2)
    ends = [
        (np.asarray(base, dtype=np.float32).reshape(2), np.asarray(tip, dtype=np.float32).reshape(2))
        for base, tip in fingers
    ]
    if not ends:
        return np.zeros((LANDMARKS_PER_HAND, 2), dtype=np.float32)

    ref = max(ends, key=lambda f: float(np.linalg.norm(f[1] - f[0])))
    rdir = ref[1] - centre
    rdir = rdir / max(float(np.linalg.norm(rdir)), 1e-6)

    def angle(finger: tuple[np.ndarray, np.ndarray]) -> float:
        d = finger[1] - centre
        d = d / max(float(np.linalg.norm(d)), 1e-6)
        cross = float(rdir[0] * d[1] - rdir[1] * d[0])
        return float(np.degrees(np.arctan2(cross, float(rdir @ d))))

    points: list[np.ndarray] = [centre]
    for base, tip in sorted(ends, key=angle):
        for step in (0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0):
            points.append(base + (tip - base) * step)
    pts = np.asarray(points[:LANDMARKS_PER_HAND], dtype=np.float32)
    while len(pts) < LANDMARKS_PER_HAND:
        pts = np.vstack([pts, pts[-1][None, :]])
    return pts


def canonical_from_points(points: Sequence[Sequence[float]]) -> np.ndarray:
    """Centre on the palm, scale to unit size, pad each point to 3-D."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)[:LANDMARKS_PER_HAND]
    centered = pts - pts.mean(axis=0)
    scale = max(float(np.max(np.linalg.norm(centered, axis=1))), 1e-6)
    out = np.zeros((LANDMARKS_PER_HAND, 3), dtype=np.float32)
    out[:, :2] = centered / scale
    return out.reshape(-1)


def hand_features(
    landmarks: Sequence[Sequence[float]],
    aspect: float = DEFAULT_ASPECT,
) -> np.ndarray:
    """Normalise one MediaPipe hand into the dataset decoder's 63 dims.

    MediaPipe normalises x and y independently (x by image width, y by image
    height), so a 4:3 frame squeezes the hand horizontally by 0.75. The dataset
    decoder measured the coloured dots in raw pixels, which keeps the true
    proportions. Undo the squeeze with ``aspect = frame_width / frame_height``
    before canonicalising, otherwise the two pipelines describe different
    shapes and every prediction is skewed.
    """
    pts = np.asarray(landmarks, dtype=np.float32).reshape(-1, 3)
    if pts.shape[0] != LANDMARKS_PER_HAND:
        raise ValueError(f"expected {LANDMARKS_PER_HAND} landmarks, got {pts.shape[0]}")
    xy = pts[:, :2].copy()
    if aspect and float(aspect) != 1.0:
        xy[:, 0] *= float(aspect)
    fingers = [(xy[base], xy[tip]) for base, tip in FINGER_JOINTS]
    return canonical_from_points(compose_hand_points(xy.mean(axis=0), fingers))


def build_features(
    hands: Sequence[dict[str, Any]],
    aspect: float = DEFAULT_ASPECT,
) -> np.ndarray:
    """Build the 126-dim feature vector from up to two hands.

    ``hands`` items look like ``{"handedness": "Left"|"Right",
    "landmarks": [[x, y, z], ... 21]}``. The left-hand slot always comes
    first so the vector is stable regardless of detection order. ``aspect`` is
    the camera's width/height, used to undo MediaPipe's per-axis normalisation.
    """
    vec = np.zeros(FEATURE_SIZE, dtype=np.float32)
    unlabeled: list[np.ndarray] = []
    for hand in list(hands)[:NUM_HANDS]:
        try:
            feats = hand_features(hand["landmarks"], aspect)
        except (KeyError, TypeError, ValueError):
            continue
        label = str(hand.get("handedness") or "").lower()
        if label.startswith("l"):
            vec[0:FEATURES_PER_HAND] = feats
        elif label.startswith("r"):
            vec[FEATURES_PER_HAND:FEATURE_SIZE] = feats
        else:
            unlabeled.append(feats)

    for feats in unlabeled:
        if not vec[0:FEATURES_PER_HAND].any():
            vec[0:FEATURES_PER_HAND] = feats
        elif not vec[FEATURES_PER_HAND:FEATURE_SIZE].any():
            vec[FEATURES_PER_HAND:FEATURE_SIZE] = feats
    return vec


class SignClassifier:
    """Thin wrapper around the persisted sklearn model."""

    def __init__(self) -> None:
        self.model: Any = None
        self.labels: list[str] = []
        self.load()

    @property
    def ready(self) -> bool:
        return self.model is not None and bool(self.labels)

    def load(self) -> bool:
        if os.path.exists(MODEL_PATH) and os.path.exists(LABELS_PATH):
            import joblib

            self.model = joblib.load(MODEL_PATH)
            with open(LABELS_PATH, encoding="utf-8") as fh:
                self.labels = json.load(fh)
            return True
        self.model, self.labels = None, []
        return False

    def predict(
        self,
        hands: Sequence[dict[str, Any]],
        gesture: dict[str, Any] | None = None,
        aspect: float = DEFAULT_ASPECT,
    ) -> dict[str, Any]:
        """Label the current frame.

        ``gesture`` is MediaPipe's pretrained verdict for this frame, e.g.
        ``{"label": "Thumb_Up", "score": 0.93}``. A loaded custom model wins
        when it is confident; otherwise the built-in gesture is used, so the
        app recognises signs without any training at all.
        """
        raw = (gesture or {}).get("label")
        score = float((gesture or {}).get("score") or 0.0)
        builtin = gesture_word(raw, score)

        result: dict[str, Any] = {
            "ready": self.ready,
            "label": None,
            "confidence": 0.0,
            "source": "none",
            "gesture": {"raw": raw, "score": round(score, 3), "word": builtin} if raw else None,
            "top": [],
        }

        if self.ready and hands:
            vec = build_features(hands, aspect).reshape(1, -1)
            proba = self.model.predict_proba(vec)[0]
            order = np.argsort(proba)[::-1][:3]
            top = [
                {"label": self.labels[i], "confidence": round(float(proba[i]), 3)}
                for i in order
                if i < len(self.labels)
            ]
            result["top"] = top
            best = top[0] if top else {"label": None, "confidence": 0.0}
            if best["confidence"] >= CONFIDENCE_THRESHOLD:
                result.update(
                    label=best["label"],
                    confidence=best["confidence"],
                    source="custom",
                )
                return result

        if builtin:
            result.update(label=builtin, confidence=round(score, 3), source="gesture")
        return result

    def identify_sequence(
        self,
        frames: Sequence[dict[str, Any]],
        aspect: float = DEFAULT_ASPECT,
    ) -> dict[str, Any]:
        """Decode a recorded stream into stable, ordered sign labels.

        Frames without a visible hand are kept as boundaries. Brief isolated
        misses are filled only when the same label is present on both sides;
        each emitted sign must then persist for at least two sampled frames.
        """
        if not self.ready:
            return {"ready": False, "sequence": [], "frames_used": 0, "segments": []}

        predictions: list[dict[str, Any]] = [
            {"label": None, "confidence": 0.0} for _ in frames
        ]
        feature_rows: list[np.ndarray] = []
        frame_indices: list[int] = []
        for index, frame in enumerate(frames):
            hands = frame.get("hands") if isinstance(frame, dict) else None
            if not hands:
                continue
            feature_rows.append(build_features(hands, aspect))
            frame_indices.append(index)

        proba_by_frame: dict[int, np.ndarray] = {}
        model_labels = [str(label) for label in getattr(self.model, "classes_", self.labels)]
        if feature_rows:
            raw_probabilities = self.model.predict_proba(
                np.asarray(feature_rows, dtype=np.float32)
            )
            raw_by_frame = {
                frame_index: row
                for frame_index, row in zip(frame_indices, raw_probabilities)
            }

            # Average nearby hand frames before calling a sign.  This reduces
            # landmark jitter and accidental one-frame class switches.
            radius = SEQUENCE_SMOOTHING_RADIUS
            for frame_index in frame_indices:
                nearby = [
                    raw_by_frame[index]
                    for index in range(frame_index - radius, frame_index + radius + 1)
                    if index in raw_by_frame
                ]
                row = np.mean(np.asarray(nearby, dtype=np.float32), axis=0)
                proba_by_frame[frame_index] = row
                order = np.argsort(row)[::-1]
                best = int(order[0])
                confidence = float(row[best])
                runner_up = float(row[order[1]]) if len(order) > 1 else 0.0
                stable = confidence >= SEQUENCE_FRAME_THRESHOLD
                unambiguous = confidence - runner_up >= SEQUENCE_MARGIN_THRESHOLD
                predictions[frame_index] = {
                    "label": model_labels[best]
                    if stable and unambiguous
                    else None,
                    "confidence": confidence,
                }

        labels = [item["label"] for item in predictions]
        for i in range(1, len(labels) - 1):
            if labels[i] is None and labels[i - 1] and labels[i - 1] == labels[i + 1]:
                labels[i] = labels[i - 1]

        segments: list[dict[str, Any]] = []
        start = 0
        while start < len(labels):
            label = labels[start]
            end = start + 1
            while end < len(labels) and labels[end] == label:
                end += 1
            if label and end - start >= SEQUENCE_MIN_FRAMES:
                # The whole run votes. Averaging the probability vectors beats
                # trusting whichever letter happened to win on a single frame.
                rows = [proba_by_frame[i] for i in range(start, end) if i in proba_by_frame]
                if rows:
                    mean_row = np.mean(np.asarray(rows, dtype=np.float32), axis=0)
                    winner = int(np.argmax(mean_row))
                    label = model_labels[winner]
                    confidence = float(mean_row[winner])
                else:
                    confidence = float(
                        np.mean([predictions[i]["confidence"] for i in range(start, end)])
                    )
                if confidence >= SEQUENCE_SEGMENT_THRESHOLD:
                    segments.append(
                        {
                            "label": label,
                            "confidence": round(confidence, 3),
                            "frames": end - start,
                        }
                    )
            start = end

        sequence = [segment["label"] for segment in segments]
        mean_confidence = (
            float(np.mean([segment["confidence"] for segment in segments])) if segments else 0.0
        )
        return {
            "ready": True,
            "sequence": sequence,
            "gloss": " ".join(sequence),
            "confidence": round(mean_confidence, 3),
            "frames_used": sum(bool(frame.get("hands")) for frame in frames if isinstance(frame, dict)),
            "segments": segments,
        }

"""Real-time ISL recognition from a webcam.

Two models work together:

* the **SSD detector** finds *where* the hand is,
* the **sign classifier** reads *which* sign the hand shows.

Press **SPACE** (or ``r``) to start recording and sign a few letters; recording
stops on the next press or after ``--seconds``.  The letters are combined into a
gloss and posted to the chat backend, which turns them into a sentence.

Usage::

    python ssd/detect.py                                  # webcam, preview only
    python ssd/detect.py --post-url http://127.0.0.1:8000/api/sign
    python ssd/detect.py --source demo.mp4 --no-window     # video, prints result

For a classifier trained on your own webcam (``train_classifier_webcam.py``),
crop the same guide box the samples were recorded in instead of running the
detector::

    python ssd/detect.py --clf sign_clf_webcam --guide
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from ssd_model import IMAGE_SIZE, build_anchors, detect

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "ssd" / "data" / "models"
GREEN, AMBER, GREY = (90, 220, 120), (60, 190, 250), (200, 200, 200)


# --------------------------------------------------------------------------- #
# Model loading
# --------------------------------------------------------------------------- #
def load_detector(models: Path):
    path = models / "ssd_signs.keras"
    if not path.exists():
        raise FileNotFoundError(f"No detector at {path}\nTrain one: python ssd/train_ssd.py")
    return tf.keras.models.load_model(path, compile=False)


def load_classifier(models: Path, stem: str = "sign_clf"):
    path = models / f"{stem}.keras"
    if not path.exists():
        raise FileNotFoundError(
            f"No sign classifier at {path}\n"
            "Train one: python ssd/train_classifier.py  (or train_classifier_webcam.py)"
        )
    model = tf.keras.models.load_model(path, compile=False)
    meta = models / f"{stem}.json"
    size = int(json.loads(meta.read_text())["size"]) if meta.exists() else 128
    return model, size


# --------------------------------------------------------------------------- #
# Inference helpers
# --------------------------------------------------------------------------- #
def tray(frame_bgr: np.ndarray) -> np.ndarray:
    """Frame -> 192x192 RGB float32 for the detector."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    return cv2.resize(rgb, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)


def crop_hand(frame_bgr: np.ndarray, box, pad: float = 0.5) -> np.ndarray | None:
    """Cut a detector box (normalised to ``IMAGE_SIZE``) out of the full frame.

    The detector box hugs the hand tightly; the classifier was trained on the
    full hand, so we pad the box outwards (``pad`` as a fraction of box size)
    before cropping.  Values around 0.5 recover ~99% accuracy (see COMBO notes).
    """
    h, w = frame_bgr.shape[:2]
    x0, y0, x1, y1 = box[0] * w, box[1] * h, box[2] * w, box[3] * h
    bw, bh = x1 - x0, y1 - y0
    x0 = int(max(0, x0 - bw * pad))
    y0 = int(max(0, y0 - bh * pad))
    x1 = int(min(w, x1 + bw * pad))
    y1 = int(min(h, y1 + bh * pad))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    crop = frame_bgr[y0:y1, x0:x1][:, :, ::-1]  # BGR -> RGB
    return crop


def guide_norm(shape, frac: float):
    """Normalised centred guide box, matching ``capture.py``'s recording box."""
    h, w = shape[:2]
    side = frac * min(h, w)
    cx, cy = w / 2.0, h / 2.0
    return [(cx - side / 2) / w, (cy - side / 2) / h,
            (cx + side / 2) / w, (cy + side / 2) / h]


def crop_guide(frame_bgr: np.ndarray, frac: float) -> np.ndarray | None:
    """Centre-square crop (``frac`` of the shorter side), the guide-box hand region."""
    h, w = frame_bgr.shape[:2]
    side = int(frac * min(h, w))
    cx, cy = w // 2, h // 2
    x0, y0 = max(0, cx - side // 2), max(0, cy - side // 2)
    x1, y1 = min(w, cx + side // 2), min(h, cy + side // 2)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    return frame_bgr[y0:y1, x0:x1][:, :, ::-1]  # BGR -> RGB


def classify(model, size: int, crop: np.ndarray):
    """Return ``(letter_index, confidence)`` for a hand crop."""
    inp = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    probs = model(inp[None], training=False).numpy()[0]
    idx = int(probs.argmax())
    return idx, float(probs[idx])


def post_sign(url: str, text: str, sender: str, compose: bool) -> bool:
    body = json.dumps({"text": text, "sender": sender, "compose": compose}).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=3) as resp:
            return 200 <= resp.status < 300
    except (urllib.error.URLError, OSError) as exc:
        print(f"  ! chat post failed: {exc}")
        return False


# --------------------------------------------------------------------------- #
# Overlay
# --------------------------------------------------------------------------- #
def render(frame, hits, box, letter, conf, state, letters, remaining):
    """Draw the box, the current sign and a status banner."""
    h, w = frame.shape[:2]
    if box is not None:
        x0, y0, x1, y1 = int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)
        cv2.rectangle(frame, (x0, y0), (x1, y1), GREEN, 2)
        if letter:
            tag = f"{letter} {conf * 100:.0f}%"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(frame, (x0, y0 - th - 10), (x0 + tw + 8, y0), GREEN, -1)
            cv2.putText(frame, tag, (x0 + 4, y0 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (15, 15, 15), 2, cv2.LINE_AA)

    cv2.rectangle(frame, (0, 0), (w, 40), (18, 18, 18), -1)
    if state == "recording":
        head = f"REC {remaining:4.1f}s   signs: {' '.join(letters[-14:]) or '-'}"
        colour = AMBER
    elif state == "sent":
        head = f"sent: {' '.join(letters)}"
        colour = GREEN
    else:
        head = "SPACE to record   |   " + ("hand detected" if (hits or box is not None) else "show your hand")
        colour = GREY
    cv2.putText(frame, head, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, colour, 2, cv2.LINE_AA)
    return frame


# --------------------------------------------------------------------------- #
# Main loop
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="Real-time sign recognition.")
    ap.add_argument("--source", default="0", help="webcam index or video path")
    ap.add_argument("--clf", default="sign_clf", help="classifier model stem under ssd/data/models")
    ap.add_argument("--guide", action="store_true",
                    help="skip the detector and crop a centred guide box (webcam-trained classifier)")
    ap.add_argument("--guide-box", type=float, default=0.0,
                    help="guide box side as a fraction of the shorter frame side (0 = read from capture meta)")
    ap.add_argument("--models", default=str(MODELS))
    ap.add_argument("--score", type=float, default=0.25, help="detector score threshold")
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--pad", type=float, default=0.5, help="grow detector box before cropping")
    ap.add_argument("--clf-score", type=float, default=0.45, help="classifier confidence floor")
    ap.add_argument("--hold", type=int, default=8, help="frames a sign must stay stable")
    ap.add_argument("--seconds", type=float, default=6.0, help="max recording length")
    ap.add_argument("--gap", type=float, default=0.5, help="hand-absent gap = word break")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--auto", action="store_true",
                    help="start recording immediately and exit after one take (video files)")
    ap.add_argument("--post-url", default=None,
                    help="chat backend, e.g. http://127.0.0.1:8000/api/sign")
    ap.add_argument("--sender", default="Sign Camera")
    ap.add_argument("--no-compose", action="store_true",
                    help="post the raw letters instead of a composed sentence")
    args = ap.parse_args()

    models = Path(args.models)
    labels = json.loads((models / "labels.json").read_text(encoding="utf-8"))
    try:
        classifier, clf_size = load_classifier(models, args.clf)
    except FileNotFoundError as exc:
        print(exc)
        return 1

    detector = None
    anchors_cxcywh = None
    if not args.guide:
        try:
            detector = load_detector(models)
        except FileNotFoundError as exc:
            print(exc)
            return 1
        anchors_xyxy, anchors_cxcywh = build_anchors(IMAGE_SIZE)
        print(f"Loaded detector + {args.clf} ({len(labels)} signs, {clf_size}px crops)")
    else:
        guide_frac = args.guide_box
        if guide_frac <= 0:
            meta = ROOT / "ssd" / "data" / "webcam" / "meta.json"
            guide_frac = float(json.loads(meta.read_text())["box_frac"]) if meta.exists() else 0.62
        print(f"Loaded {args.clf} ({len(labels)} signs, {clf_size}px crops); guide box = {guide_frac:.2f}")

    src = int(args.source) if str(args.source).isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"Cannot open source: {args.source}")
        return 1

    recent: deque[str] = deque(maxlen=args.hold)
    letters: list[str] = []
    box = None
    letter, conf = "", 0.0
    state = "idle"                 # idle | recording | sent
    rec_start = 0.0
    last_hand_at = 0.0
    sent_until = 0.0
    if args.auto:                       # headless: record the whole clip in one take
        state, rec_start, last_hand_at = "recording", time.time(), time.time()

    def report() -> None:
        """Print the recorded gloss and post it to the chat backend."""
        gloss = " ".join(letters).strip()
        if gloss:
            print(f"\nRecognised: {gloss}")
            if args.post_url:
                sent = post_sign(args.post_url, gloss, args.sender, not args.no_compose)
                print("  -> posted to chat" if sent else "  (chat not reached)")
        else:
            print("\nNothing recognised.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if args.auto and state == "recording":
                    report()
                break
            now = time.time()

            hits: list = []
            box, letter, conf = None, "", 0.0
            if args.guide:
                box = guide_norm(frame.shape, guide_frac)
                crop = crop_guide(frame, guide_frac)
                if crop is not None:
                    idx, conf = classify(classifier, clf_size, crop)
                    if conf >= args.clf_score:
                        letter = labels[idx]
            else:
                logits, offsets = detector(tray(frame)[None], training=False)
                hits = detect(logits[0].numpy(), offsets[0].numpy(), anchors_cxcywh,
                              args.score, args.iou)
                hit = max(hits, key=lambda d: d["score"]) if hits else None
                if hit is not None:
                    crop = crop_hand(frame, hit["box"], args.pad)
                    if crop is not None:
                        idx, conf = classify(classifier, clf_size, crop)
                        if conf >= args.clf_score:
                            letter, box = labels[idx], hit["box"]
                        else:
                            box = hit["box"]  # show the box, but don't trust the sign

            # --- temporal smoothing: the letter that stays stable wins ---
            recent.append(letter)
            stable = ""
            if recent:
                counts: dict[str, int] = {}
                for s in recent:
                    if s:
                        counts[s] = counts.get(s, 0) + 1
                if counts and max(counts.values()) >= max(2, len(recent) // 2):
                    stable = max(counts, key=counts.get)

            if letter:
                last_hand_at = now

            # --- recording state machine ---
            if state == "recording":
                if stable and (not letters or letters[-1] != stable):
                    letters.append(stable)
                elif letters and letters[-1] != "" and now - last_hand_at > args.gap:
                    letters.append("")  # word break when the hand disappears
                if now - rec_start >= args.seconds:
                    state = "finish"

            if state == "finish":
                report()
                if args.auto:
                    break
                state, sent_until = "sent", now + 2.5

            if state == "sent" and now > sent_until:
                letters, state = [], "idle"

            # --- input / display ---
            remaining = max(0.0, args.seconds - (now - rec_start)) if state == "recording" else 0.0
            if args.no_window:
                if stable:
                    print(f"sign: {stable} {conf * 100:.0f}%", flush=True)
                continue

            show = render(frame.copy(), hits, box, letter, conf, state, letters, remaining)
            cv2.imshow("ISL recognition  (SPACE start/stop, Q quit)", show)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key in (32, ord("r")) and state in ("idle", "sent"):
                letters, state, rec_start = [], "recording", now
                last_hand_at = now
            elif key in (32, ord("r")) and state == "recording":
                state = "finish"
    finally:
        cap.release()
        if not args.no_window:
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

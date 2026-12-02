"""Capture real webcam samples of every ISL sign, to retrain the classifier.

The models shipped in ``ssd/data/models`` were only ever trained on dark
128x128 dataset cut-outs pasted onto synthetic backgrounds, so they cannot
read a real, brightly lit webcam hand.  This tool records *your* hand,
labelled, on *your* camera so the classifier can be fine-tuned on real
imagery.

A green guide box is drawn on the preview - keep your hand inside it.  The
same box is used at prediction time, so what you record is exactly what the
classifier will see later.

Usage::

    python ssd/capture.py                    # capture all 35 signs, SPACE start / SPACE stop
    python ssd/capture.py --takes 3          # 3 separate takes per sign (recommended)
    python ssd/capture.py --only A B C       # capture a few signs
    python ssd/capture.py --seconds 5        # auto-stop each sign after 5s instead
    python ssd/capture.py --cam 0 --list     # show the class order

Each sign waits for you: the window shows "Press SPACE to record", **SPACE**
starts saving frames, **SPACE** again stops and moves to the next sign.  Pass
``--seconds N`` to auto-stop each sign after N seconds instead.

Keys while the window is focused:
    SPACE  start recording the current sign / stop and move to the next sign
    s      skip the current sign
    q      quit and keep what has been recorded so far

Samples are written to ``ssd/data/webcam/<label>/`` together with a
``meta.json`` describing the guide box.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "ssd" / "data" / "webcam"
LABELS = ROOT / "ssd" / "data" / "models" / "labels.json"

GREEN = (90, 220, 120)
WHITE = (245, 245, 245)
AMBER = (60, 190, 250)
RED = (80, 80, 235)


def load_labels() -> list[str]:
    if LABELS.exists():
        return json.loads(LABELS.read_text(encoding="utf-8"))
    digits = [str(i) for i in range(1, 10)]
    return digits + [chr(c) for c in range(ord("A"), ord("Z") + 1)]


def guide_rect(w: int, h: int, box: float) -> tuple[int, int, int, int]:
    """Centred rectangle the user keeps the hand inside (box = fraction of min side)."""
    side = int(box * min(w, h))
    cx, cy = w // 2, h // 2
    return cx - side // 2, cy - side // 2, cx + side // 2, cy + side // 2


def banner(frame: np.ndarray, text: str, sub: str, colour=WHITE) -> None:
    cv2.putText(frame, text, (24, 64), cv2.FONT_HERSHEY_SIMPLEX, 1.6, colour, 4, cv2.LINE_AA)
    if sub:
        cv2.putText(frame, sub, (24, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2, cv2.LINE_AA)


def main() -> int:
    ap = argparse.ArgumentParser(description="Capture labelled webcam sign samples.")
    ap.add_argument("--cam", type=int, default=0, help="camera index")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--seconds", type=float, default=0.0,
                    help="record time per sign (0 = keep recording until you press SPACE)")
    ap.add_argument("--fps", type=float, default=10.0, help="samples saved per second")
    ap.add_argument("--box", type=float, default=0.62, help="guide box side, fraction of min frame side")
    ap.add_argument("--only", nargs="*", default=None, help="capture only these labels")
    ap.add_argument("--takes", type=int, default=1,
                    help="separate takes per sign (more takes = more variety = better accuracy)")
    ap.add_argument("--no-background", action="store_true", help="skip the empty-scene clip")
    ap.add_argument("--list", action="store_true", help="print the class order and exit")
    args = ap.parse_args()

    labels = load_labels()
    if args.list:
        print("  ".join(labels))
        return 0
    if args.only:
        wanted = {str(x).upper() for x in args.only}
        labels = [lab for lab in labels if lab in wanted]
        missing = wanted - set(labels)
        if missing:
            print(f"Unknown labels ignored: {', '.join(sorted(missing))}")
    if not labels:
        print("Nothing to capture.")
        return 1

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        print(f"Could not open camera {args.cam}. Try --cam 1.")
        return 1
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    ok, frame = cap.read()
    if not ok:
        print("Camera opened but returned no frame.")
        cap.release()
        return 1
    h, w = frame.shape[:2]
    gx0, gy0, gx1, gy1 = guide_rect(w, h, args.box)
    grab_interval = 1.0 / args.fps
    window = "ISL capture"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    print(f"Camera {args.cam}: {w}x{h}.  Guide box {(gx0, gy0, gx1, gy1)} (= {args.box} of min side).")

    plan = ([] if args.no_background else ["__background__"]) + labels
    saved_total = 0

    try:
        for label in plan:
            nice = "NO HAND (empty room)" if label == "__background__" else f"SIGN  {label}"
            folder = out / ("_background" if label == "__background__" else label)
            folder.mkdir(parents=True, exist_ok=True)

            n = 0
            for take in range(1, args.takes + 1):
                take_txt = f"take {take}/{args.takes}" if args.takes > 1 else ""

                # ---- wait for SPACE to start this take ---------------------
                skip = False
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    cv2.rectangle(frame, (gx0, gy0), (gx1, gy1), AMBER, 2)
                    banner(frame, f"Press SPACE to record:  {nice}",
                           f"{take_txt}   SPACE = start, s = skip, q = quit", AMBER)
                    cv2.imshow(window, frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == 32:      # SPACE -> start recording
                        break
                    if key == ord("s"):
                        skip = True
                        break
                    if key == ord("q"):
                        raise KeyboardInterrupt
                if skip or not ok:
                    break

                # ---- record ------------------------------------------------
                next_grab = time.time()
                stop_at = (time.time() + args.seconds) if args.seconds > 0 else None
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    now = time.time()
                    if now >= next_grab:
                        # Save the CLEAN frame, before any overlay is drawn -
                        # otherwise the classifier learns the green guide box
                        # and banner text instead of the hand.
                        path = folder / f"{folder.name}_{n:03d}.jpg"
                        cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                        n += 1
                        next_grab += grab_interval
                    cv2.rectangle(frame, (gx0, gy0), (gx1, gy1), GREEN, 2)
                    if stop_at is None:
                        sub = f"{n} samples   (SPACE / s = stop, q = quit)"
                    else:
                        sub = f"{n} samples   {max(0.0, stop_at - now):0.1f}s left"
                    banner(frame, f"Recording:  {nice}", sub, GREEN)
                    cv2.imshow(window, frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (32, ord("s")):        # SPACE / s -> stop this take
                        break
                    if key == ord("q"):
                        raise KeyboardInterrupt
                    if stop_at is not None and time.time() >= stop_at:
                        break
                if not ok:
                    break
            saved_total += n
            if n:
                print(f"  {label:<12} saved {n} frames -> {folder}")
            else:
                print(f"  {label:<12} skipped")
    except KeyboardInterrupt:
        print("\nStopped early.")
    finally:
        cap.release()
        cv2.destroyAllWindows()

    (out / "meta.json").write_text(json.dumps({
        "labels": labels,
        "guide_box": [gx0, gy0, gx1, gy1],
        "frame_size": [w, h],
        "box_frac": args.box,
        "fps": args.fps,
        "seconds": args.seconds,
    }, indent=2), encoding="utf-8")

    print(f"\nSaved {saved_total} frames to {out}")
    print("Next:  python ssd/train_classifier_webcam.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# OCAP-106 Capstone — ISL Sign Language to Text & Speech

### Repository: <https://github.com/venkatashivabramha/OCAP-106-Capstone>

An Indian Sign Language (ISL) chat application. Show hand signs to your webcam, press **Record**,
and the app converts them into letters, composes them into a sentence, posts it to the chat and
speaks it aloud.

```
   webcam frame  ->  MediaPipe hand landmarks  ->  126-value feature vector
                                                          |
                                    26-letter classifier  v
   speech  <-  Ollama sentence  <-  letters  <-  stable letter segments
```

---

## What it does

- **Chat** — WebSocket chat hub with shared history, presence and a status bar.
- **Live sign recognition** — every camera frame is classified and the current letter is shown
  with its confidence.
- **Record → text → speech** — one button starts capture, a second press stops it, identifies the
  whole sequence, composes a sentence and speaks it.
- **Sentence forming** — a local [Ollama](https://ollama.com) model turns `H E L L O` into
  `Hello.` The app works without Ollama; it just posts the raw letters.
- **Collect your own samples** — record signs from your camera and append them to the training
  dataset to improve the model.
- **Camera auto-release** — the camera shuts down as soon as a message is sent.

## How it works

Training and live capture share **one feature representation**: 21 hand landmarks x 3 coordinates
x 2 hand slots = **126 values**.

MediaPipe normalises `x` by image width and `y` by image height independently, which squashes the
hand on a 4:3 frame. The dataset was decoded in **pixel** space, so the frontend sends the frame's
aspect ratio and the backend multiplies `x` by `width / height` before building features. Without
that correction the same model drops from **0.92 to 0.73** accuracy. Feature building, training and
live prediction all live in [`backend/recognition.py`](backend/recognition.py).

Recorded clips are timestamp-ordered landmark samples, not a saved video file:

1. Frames are sampled every 120 ms (max 300).
2. All samples are classified in one batch.
3. A single missed frame is filled when both neighbours agree; one-frame noise is dropped.
4. A letter must persist across at least two sampled frames to be emitted.
5. Frames with no hand act as a **pause**, which is how repeated letters such as `H H` are kept apart.

## Quick start

```powershell
pip install -r backend/requirements.txt

cd backend
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Open **<http://127.0.0.1:8000>** in Chrome or Edge.

> Use `localhost` / `127.0.0.1`, not a LAN IP. Browsers only grant camera access in a secure
> context, and a plain-HTTP LAN address is not one. Also open the page in a real browser tab — an
> embedded IDE preview pane can block camera access entirely.

The trained model (`backend/models/isl_model.joblib`) is committed, so sign recognition works
immediately after cloning. No dataset or retraining needed to try it out.

### Optional: sentence composing

```powershell
ollama pull llama3.2:1b
```

The backend detects a local Ollama automatically. Without it, recognized signs are still posted to
the chat as plain letters.

### Using the app

1. Click the **camera** icon — the camera opens.
2. Click **Start recording**.
3. Sign your word. Hold each letter steady, and briefly move your hand out of frame between
   repeated letters.
4. Click **Stop & identify** — the letters, sentence and audio are produced and the camera closes.

## Rebuilding the model

Only needed if you want to retrain. The original image set is **not** in this repository.

```powershell
# 1. Decode the coloured dot annotations into landmark rows
python training/extract_landmarks.py --src D:\archive\Dataset --per-class 400 --force

# 2. Compare candidates and train the deployed model
python training/train.py
```

`--per-class 400` keeps four near-duplicate frames per source image; about 15,600 images produce
**62,332 rows** across all 26 letters. Use `--per-class 0` to decode everything (~2,100 images per
letter).

### Validation

The dataset yields four near-identical rows per image, so a naive random row split puts copies of
the *same picture* on both sides of the split and reports a fake ~99%. Training instead uses a
**grouped holdout** — every copy of an image stays on one side — repeated over two seeds, and picks
the model with the smallest train/test gap among those within 0.015 macro-F1 of the best score.

| model | accuracy | train − test gap |
|---|---|---|
| Histogram Gradient Boosting | 0.931 | +0.062 |
| **Neural Network (MLP)** — deployed | 0.918 | **+0.030** |
| Extra Trees | 0.915 | +0.065 |

Weakest per-letter recall: D 0.78, W 0.82, R 0.83.

## Object-detection pipeline (SSD)

The alternative pipeline mirrors the tutorial's TensorFlow Object Detection workflow, rebuilt as a
self-contained **Keras 3** implementation (the TF OD API no longer works on TF 2.21 / Keras 3).

It is a **two-stage detector + classifier**:

```
   webcam frame  ->  SSD MobileNet  ->  hand box  ->  pad box  ->  MobileNetV2 classifier  ->  letter
                     (where is the hand?)                         (which sign is it?)
```

Splitting *localisation* from *recognition* is what makes the accuracy usable — a single SSD head
classifying 35 fine-grained signs only reached ~7%, while the dedicated classifier reaches ~100%.

### Train

```powershell
python ssd/prepare_data.py                       # cut hands out of the image set -> ssd/data
python ssd/train_ssd.py  --epochs 6              # detector  -> ssd/data/models/ssd_signs.keras
python ssd/train_classifier.py --epochs 15       # classifier -> ssd/data/models/sign_clf.keras
python ssd/evaluate.py                           # report detector + classifier metrics
```

### Run (record a few letters, then combine and post to the chat)

```powershell
# 1. start the chat backend
cd backend; python -m uvicorn main:app --host 127.0.0.1 --port 8000

# 2. from the repo root, run the sign camera
python ssd/detect.py --post-url http://127.0.0.1:8000/api/sign
```

Press **SPACE** to start recording, sign a few letters, then press **SPACE** again (or wait
`--seconds`). The stable letters are combined into a gloss (`C A T`) and posted to the chat, where
`composer.compose` turns them into a sentence (`Cat.`). Moving your hand out of frame inserts a
word break.

Useful flags: `--source 0|clip.mp4`, `--no-window`, `--auto` (headless one-take run for video files),
`--pad 0.5`, `--score 0.25`, `--clf-score 0.45`, `--hold 8`, `--seconds 6`, `--sender`,
`--no-compose`.

### Measured on held-out dataset frames

| stage | accuracy |
|---|---|
| whole-frame classifier | 99.8% |
| detector box (pad 0.0) + classifier | 82.2% |
| detector box (**pad 0.5**) + classifier | **99.6%** |
| detector recall @ score 0.25 | **100%** (0 background false-positives) |

The detector's box hugs the hand too tightly, which clips the fingers; padding the box outward
before cropping (`--pad`) recovers almost all of the accuracy. Lowering the detector score
threshold from 0.4 to 0.25 raises recall from ~83% to 100% without any background false-positives.

## Project layout

```
backend/
  main.py               FastAPI app, WebSocket hub, HTTP endpoints
  recognition.py        feature building, prediction, sequence identification
  composer.py           Ollama sentence forming
  models/               committed isl_model.joblib + labels.json
frontend/
  index.html            chat UI and camera dock
  app.js                camera, MediaPipe, recording, speech
  style.css
training/
  extract_landmarks.py  decodes dataset annotations into landmarks.csv
  train.py              benchmarks candidates and writes the model
ssd/
  prepare_data.py       cut hands out of the image set -> ssd/data
  ssd_model.py          Keras 3 SSD MobileNet (anchors, loss, NMS)
  train_ssd.py          train the hand detector
  train_classifier.py   35-class MobileNetV2 sign classifier
  detect.py             webcam: record -> combine -> post to chat
  evaluate.py           detector + classifier metrics
  data/                 cutouts, index.csv, models/
tests/
  test_sequence.py      segmentation, aspect correction, grouped split
  test_composer.py
```

## Interface

| Endpoint | Purpose |
|---|---|
| `GET /` | the app |
| `GET /api/status` | model loaded, labels, sample counts |
| `POST /api/sign` | the SSD detector posts a recognized sign into the chat |
| `WS /ws` | chat, prediction and recognition |

WebSocket message kinds: `msg`, `landmarks`, `identify_sequence`, `collect`, `reload_model`, `ping`.

## Browser dependency

The frontend loads **MediaPipe Tasks Vision 0.10.14** from jsDelivr and the hand/gesture model
bundles from Google's storage. An internet connection is required the first time the page loads;
there is no bundler and no npm step.

## Limitations

- **Static alphabet only.** The recognizer classifies isolated letters frame by frame. It is not a
  continuous sign-language or word-level model — the dataset contains static alphabet images, not
  temporal signing.
- **Dataset score is not a webcam promise.** The numbers above are on held-out *dataset* images,
  which are decoded dot annotations. Real camera landmarks differ, and transfer to live video has
  not been measured.
- **Variant coverage.** The dataset covers one writing style per letter, so regional or personal
  signing variations may be misread.
- **Camera hardware.** If the app reports *"No camera was found on this device"*, check the OS
  first: `Get-PnpDevice -Class Camera` should report your camera as `OK` and present. A camera that
  fails USB enumeration shows up as an unknown device with a failed descriptor request, and no
  browser or application can then open it.

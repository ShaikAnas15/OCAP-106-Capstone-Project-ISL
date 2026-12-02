# Indian Sign Language — Word-Level Translator

**Repository:** https://github.com/99230040759-bit/CAPSTONE-OCAP106

## Repository

**GitHub:** https://github.com/99230040759-bit/CAPSTONE-OCAP106

This repository holds the code and trained model for an Indian Sign Language (ISL)
word-level translator. It recognises the 60 ISL signs the app supports from a webcam
or video, turning a sequence of held signs into an English sentence. A BiLSTM with
attention recognises each sign from hand and body landmarks; an optional Gemini vision
check can inspect sampled video frames to correct a label, and an optional LLM writes the
recognised glosses as a grammatical English sentence.

## Overview

The app is a browser application served by a small local FastAPI server. It recognises
60 Indian Sign Language (ISL) signs from camera video using MediaPipe pose/hand
landmarks and a BiLSTM-with-attention model exported to ONNX. Recognition runs in the
browser, giving immediate word-level results, and the recognised glosses can then
optionally be translated into an English sentence by a language model. Without any API
key configured, video processing and recognition stay entirely local.

## Features

- Runs the local ONNX model directly in the browser for immediate word-level results.
- Optional Gemini visual verification that can correct a misrecognised sign by
  inspecting a few sampled frames.
- Optional LLM sentence translation that turns a sequence of glosses into fluent English.
- Adjustable speed and confidence settings so users can tune how forgiving recognition is.

## Architecture / pipeline

1. The browser captures frames from the camera or an uploaded/sample clip.
2. MediaPipe extracts pose and hand landmarks from each frame.
3. The landmarks are turned into a fixed feature vector per frame.
4. The local ONNX classifier scores each frame's sign.
5. Signs are segmented out of the continuous stream.
6. (Optional) A few frames of each sign are checked by Gemini for visual verification.
7. (Optional) The recognised gloss sequence is translated into an English sentence by an LLM.

## Setup and run

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
cp .env.example .env              # add an LLM_API_KEY (free at console.groq.com)
python -m server --host 127.0.0.1 --port 8001
```

Then open the local URL the server prints (for example http://127.0.0.1:8001) in a
browser. Press **Try a sample**, or turn on the camera: raise a hand to sign, lower it or
hold still between signs, and pause to translate. Without an API key the signs are shown
as written. Any OpenAI-compatible endpoint works, including a local model through Ollama
(`LLM_BASE_URL=http://localhost:11434/v1`).

## Configuration

Configuration is read from environment variables, which you can put in a local `.env`
file (copy `.env.example` to `.env`):

| Variable | Purpose | Notes |
|---|---|---|
| `LLM_API_KEY` | API key for gloss-to-English sentence translation | Falls back to `GROQ_API_KEY` |
| `LLM_BASE_URL` | OpenAI-compatible chat-completions base URL | Defaults to `https://api.groq.com/openai/v1` |
| `LLM_MODEL` | Model name for translation | Defaults to `llama-3.3-70b-versatile` |
| `GEMINI_API_KEY` | API key for optional Gemini visual verification | Also powers translation if no `LLM_API_KEY` is set |
| `GEMINI_MODEL` | Gemini model used for visual verification | Defaults to `gemini-3.5-flash-lite` |

The default Gemini model is `gemini-3.5-flash-lite`. Get an API key at
https://aistudio.google.com/apikey.

## Privacy note

Without a key configured, everything runs locally. When `GEMINI_API_KEY` is set, a few
small sampled JPEG frames of each sign are sent to Google for verification, using your own
Gemini API quota. Those frames are only sent when the key is configured, and the local
classifier still returns an immediate result.

## Expanding the vocabulary

The app combines three recognisers so it can cover far more of Indian Sign Language than one
word model:

| Layer | What it covers | Where it runs |
|---|---|---|
| Word model | 60 signs today (`isl60`); all **262 INCLUDE signs** once `include_all` is trained | Browser (ONNX) |
| Fingerspelling | ISL alphabet **A–Z**, so any word can be spelled out | Browser (`web/js/letters.js`) |
| Gemini open vocabulary | Signs outside both, named freely when the local model is unsure | Server, only with `GEMINI_API_KEY` |

**All INCLUDE signs.** `configs/include_all.yaml` lists every sign in INCLUDE that has videos
(262; the split lists also name a `Days_and_Time/Second (Number)` folder that is not in the
published zips). It keeps the `isl60` labels unchanged. Train it on Kaggle with
[`notebooks/kaggle_train.ipynb`](notebooks/kaggle_train.ipynb) (GPU on, Internet on, about
4,300 videos), then copy `results/include_all/web/include_all.onnx` and `include_all.json` into
`web/model/`. The app loads `include_all` automatically when present and falls back to `isl60`.

**Fingerspelling.** Choose **Fingerspell A–Z**, hold each letter steady (about half a second),
and lower your hands to finish the word. To repeat a letter (the two Ls in HELLO), move the
hand out of view between them. Spelled words join the sentence and are translated and sent
like any other sign. The letter model is the MLP from `../backend/models/isl_model.joblib`,
exported with `python scripts/export_letters.py`; `letters.js` is a direct port of
`backend/recognition.py`'s features. It was trained on decoded dataset images, so expect
lower accuracy on a live camera than its dataset score.

**Gemini open vocabulary.** With `GEMINI_API_KEY` set, a sign the local model is unsure of is
first checked against the known signs; if Gemini can't match it, `api/recognize-open` names it
freely (answers below 60% confidence are ignored).

## Dataset and model metrics

Trained on 60 signs from the [INCLUDE](https://zenodo.org/records/4010759) dataset, chosen
so they combine into sentences (pronouns, greetings, family, jobs, places, time words,
adjectives). Evaluated once on INCLUDE's held-out test split.

| Task | Test set | Result |
|---|---|---|
| Single signs | 209 videos | **98.6%** accuracy, macro F1 0.987 |
| Sentences, with a rest between signs | 200 sentences of 2-4 signs | **4.6%** word error rate, 89.5% exactly right |
| Sentences, signs back to back | 200 sentences of 2-4 signs | **3.6%** word error rate, 91.0% exactly right |

The sentences are built by joining test clips ([`scripts/eval_continuous.py`](scripts/eval_continuous.py)).
For comparison, segmenting by motion instead of hand position gives 34-49% word error rate
on the same sentences. The three single-sign errors are I read as YOU (twice) and BROTHER
read as SISTER: pointing toward or away from the camera is hard to tell apart without depth.

The recogniser is a BiLSTM-with-attention model of about 2.6 M parameters that takes 65
frames of 108 features, applies LayerNorm, a two-layer bidirectional LSTM with 256 units
each way, attention pooling over frames, and a classifier (Linear 512 to 256, ReLU,
dropout 0.5, Linear 256 to 60, softmax).

Details: [`models/isl60/`](models/isl60/) (per-sign report,
[confusion matrix](models/isl60/confusion_test.png),
[training curves](models/isl60/training_curves.png),
[sentence results](models/isl60/continuous_test.json)).

### Glossary

- **Gloss** — a sign written as a word (for example `GOOD-MORNING`), not a grammatical
  English word; a sequence of glosses is translated into a sentence.
- **Landmarks** — the tracked body and hand points (12 arm points plus 21 points per hand)
  that become the model's input features.
- **WER** — word error rate: substitutions plus deletions plus insertions over the reference
  signs.
- **Segmentation** — cutting a continuous signing stream into individual signs, here based
  on where the hands are (hand height) rather than on motion.

### Limitations

- 60 signs, from a dataset with few signers. Expect lower accuracy for new signers,
  lighting and backgrounds.
- Signs need a boundary (lower the hands or hold still). Fluent, blended signing would
  need continuous training data.
- Hands and arms only: no facial expressions, which carry grammar in ISL.

## Repository layout

```
word-level-isl/
├── configs/            # experiment configs (isl60.yaml, include50.yaml, isl24.yaml)
├── docs/               # figures used in documentation (logo, pipeline, model, screenshot)
├── isl/                # core library: features, landmarks, model, segmenter, translate, vision, config
├── models/
│   ├── isl60/          # trained checkpoint, metrics, confusion matrix, training curves
│   └── mediapipe/      # downloaded MediaPipe .task model files
├── notebooks/          # kaggle_train.ipynb
├── scripts/            # download / preprocess / train / evaluate / export / infer tools
├── server/             # FastAPI app (app.py) and CLI entry point (__main__.py)
├── tests/              # pytest suite (including test_vision.py)
├── web/                # browser app (HTML, CSS, JS, and the exported ONNX model)
├── .env.example        # template for environment variables
├── LICENSE
├── README.md
└── requirements.txt
```

## Important Python source files

### `server/app.py`

The FastAPI server that serves the browser UI and proxies the optional AI calls. It exposes
`/api/health` for capability discovery, `/api/translate` for gloss-to-sentence translation,
and `/api/recognize-sign` for Gemini visual verification, while keeping configured API keys
on the server.

```python
"""Local app server: serves the browser UI and proxies optional AI calls.

Landmark recognition runs in the browser. Configured API keys stay on this server;
sampled sign frames go to Gemini only when visual verification is enabled.

    python -m server            # http://localhost:8000
"""

from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from isl.translate import llm_settings, translate
from isl.vision import VisionError, recognize_sign, vision_settings

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

app = FastAPI(title="ISL Translator")


class TranslateRequest(BaseModel):
    labels: list[str] = Field(..., max_length=50)
    # per sign, the ranked guesses [[label, probability], ...], best first
    alternatives: list[list[tuple[str, float]]] | None = Field(None, max_length=50)


class VisionRequest(BaseModel):
    frames: list[str] = Field(..., min_length=2, max_length=8)
    labels: list[str] = Field(..., min_length=1, max_length=100)
    candidates: list[str] = Field(default_factory=list, max_length=3)


@app.get("/api/health")
def health():
    settings = llm_settings()
    vision = vision_settings()
    return {
        "llm": bool(settings["api_key"]),
        "model": settings["model"],
        "vision": bool(vision["api_key"]),
        "vision_model": vision["model"],
    }


@app.post("/api/translate")
def translate_glosses(request: TranslateRequest):
    return translate(request.labels, request.alternatives)


@app.post("/api/recognize-sign")
def verify_sign(request: VisionRequest):
    try:
        return recognize_sign(request.frames, request.labels, request.candidates)
    except VisionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
```

### `isl/vision.py`

Gemini visual sign verification. When a key is configured it sends a few ordered JPEG
frames of one segmented sign to Gemini and returns a single vocabulary label plus a
confidence, constrained by a response schema so the model can only answer with an allowed
label or `Unknown`.

```python
"""Gemini visual verification for a segmented ISL sign."""

from __future__ import annotations

import base64
import json
import os
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

DEFAULT_MODEL = "gemini-3.5-flash-lite"
MAX_FRAMES = 8
MAX_FRAME_BYTES = 200_000
# Google returns these codes when a model is momentarily oversubscribed.
RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})
MAX_ATTEMPTS = 3
RETRY_BACKOFF_SECONDS = 0.5
DEFAULT_FALLBACK_MODELS = ("gemini-3.5-flash", "gemini-flash-latest", "gemini-3.8-flash")


class VisionError(RuntimeError):
    pass


def vision_settings() -> dict[str, str]:
    return {
        "api_key": os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", ""),
        "model": os.getenv("GEMINI_MODEL", DEFAULT_MODEL),
    }


def fallback_models() -> list[str]:
    """Models to try when the primary model is unavailable."""
    raw = os.getenv("GEMINI_FALLBACK_MODELS")
    if raw is not None:
        return [name.strip() for name in raw.split(",") if name.strip()]
    return list(DEFAULT_FALLBACK_MODELS)


def _image_parts(frames: list[str]) -> list[dict]:
    if not 2 <= len(frames) <= MAX_FRAMES:
        raise VisionError(f"Expected 2-{MAX_FRAMES} sign frames")

    parts = []
    for frame in frames:
        if not isinstance(frame, str):
            raise VisionError("Invalid image frame")
        encoded = frame.removeprefix("data:image/jpeg;base64,")
        try:
            image = base64.b64decode(encoded, validate=True)
        except Exception as exc:
            raise VisionError("Invalid base64 image frame") from exc
        if len(image) > MAX_FRAME_BYTES:
            raise VisionError("Image frame is too large")
        if not image.startswith(b"\xff\xd8"):
            raise VisionError("Frames must be JPEG images")
        parts.append({"inlineData": {"mimeType": "image/jpeg", "data": encoded}})
    return parts


def recognize_sign(
    frames: list[str],
    labels: list[str],
    candidates: list[str] | None = None,
    timeout: float = 12.0,
) -> dict:
    """Return one vocabulary label from ordered frames; never store the frames."""
    settings = vision_settings()
    if not settings["api_key"]:
        raise VisionError("Gemini vision is not configured; set GEMINI_API_KEY")
    if (
        not labels
        or len(labels) > 100
        or any(not isinstance(label, str) or not label.strip() or label == "Unknown" for label in labels)
        or len(set(labels)) != len(labels)
    ):
        raise VisionError("Invalid sign vocabulary")

    images = _image_parts(frames)
    choices = [*labels, "Unknown"]
    hints = [label for label in (candidates or []) if label in labels][:3]
    prompt = (
        "Classify the one Indian Sign Language (ISL) sign shown in these frames, "
        "which are in chronological order. Focus on the hand shape, orientation, "
        "position, and movement; ignore the room and clothing. The local model's "
        f"candidate guesses (which may be wrong) are: {', '.join(hints) or 'none'}. "
        "Choose exactly one allowed label. Use Unknown if the sign is unclear or "
        "outside the vocabulary. Return a confidence from 0 to 1."
    )
    schema = {
        "type": "OBJECT",
        "properties": {
            "label": {"type": "STRING", "enum": choices},
            "confidence": {"type": "NUMBER"},
        },
        "required": ["label", "confidence"],
    }
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}, *images]}],
        "generationConfig": {
            "temperature": 0,
            "maxOutputTokens": 100,
            "responseMimeType": "application/json",
            "responseSchema": schema,
        },
    }
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": settings["api_key"],
    }
    models = [settings["model"]]
    models.extend(name for name in fallback_models() if name != settings["model"])

    result = None
    model = settings["model"]
    last_error = VisionError("Gemini request failed")
    for candidate in models:
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{quote(candidate, safe='')}:generateContent"
        )
        for attempt in range(MAX_ATTEMPTS):
            request = Request(url, data=body, headers=headers, method="POST")
            try:
                with urlopen(request, timeout=timeout) as response:
                    result = json.loads(response.read().decode("utf-8"))
                model = candidate
                break
            except HTTPError as exc:
                details = exc.read().decode("utf-8", errors="replace")[:300]
                last_error = VisionError(f"Gemini API returned HTTP {exc.code}: {details}")
                if exc.code not in RETRYABLE_STATUS:
                    raise last_error from exc
            except (URLError, TimeoutError) as exc:
                last_error = VisionError(f"Gemini request failed: {exc}")
            except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
                raise VisionError("Gemini returned an invalid response") from exc
            if attempt + 1 < MAX_ATTEMPTS:
                time.sleep(RETRY_BACKOFF_SECONDS * (attempt + 1))
        if result is not None:
            break
    if result is None:
        raise last_error

    try:
        text = result["candidates"][0]["content"]["parts"][0]["text"]
        prediction = json.loads(text)
        label = prediction["label"]
        confidence = float(prediction["confidence"])
    except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise VisionError("Gemini returned an invalid sign prediction") from exc
    if label not in choices or not 0.0 <= confidence <= 1.0:
        raise VisionError("Gemini returned a label or confidence outside the allowed range")
    return {"label": label, "confidence": confidence, "model": model}
```

### `isl/translate.py`

Gloss-to-English translation. It sends the recognised gloss sequence (plus runner-up
guesses for uncertain signs) to any OpenAI-compatible chat-completions endpoint, and falls
back to the raw glosses with an error reason when no key is configured or the model cannot
translate, so callers never fail silently.

```python
"""Gloss sequence -> English sentence via an LLM (paper Sec. III-E).

Talks to any OpenAI-compatible chat-completions endpoint (Groq by default).
Configure with environment variables:
    LLM_API_KEY   (falls back to GROQ_API_KEY)
    LLM_BASE_URL  default https://api.groq.com/openai/v1
    LLM_MODEL     default llama-3.3-70b-versatile
"""

import os
import json
from urllib.request import Request, urlopen

DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "llama-3.3-70b-versatile"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
GEMINI_MODEL = "gemini-3.5-flash-lite"
NO_TRANSLATION = "No Translation"

# The paper's prompt, plus a note on ISL word order (listed there as future work).
SYSTEM_PROMPT = f"""You are a specialized translator for Indian Sign Language (ISL) glosses. \
When given gloss sequences, convert them into grammatically correct English sentences that \
preserve the semantic meaning. Follow these rules:
- Create natural, fluent English translations from the input glosses
- Maintain the original meaning and intent of the signs
- Add appropriate articles, conjunctions, and verb forms
- ISL commonly uses Subject-Object-Verb order and omits articles and the verb "to be"; \
reorder into natural English as needed
- Glosses name a sign, not a part of speech: e.g. MEAN is usually the adjective "mean" (unkind)
- Some signs may be listed with alternatives the recogniser was less sure of, as WE (or THEY 7%). Use whichever reading makes the most coherent sentence; prefer the first unless the alternative is clearly better
- Respond only with the translated sentence
- If unable to form a coherent translation, respond with "{NO_TRANSLATION}\""""


def to_gloss(label: str) -> str:
    """'Good Morning' -> 'GOOD-MORNING'."""
    return "-".join(label.strip().upper().split())


def llm_settings() -> dict:
    standard_key = os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY")
    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    use_gemini = bool(gemini_key and not standard_key)
    return {
        "api_key": standard_key or gemini_key,
        "base_url": os.getenv(
            "LLM_BASE_URL", GEMINI_BASE_URL if use_gemini else DEFAULT_BASE_URL
        ).rstrip("/"),
        "model": os.getenv(
            "LLM_MODEL",
            os.getenv("GEMINI_MODEL", GEMINI_MODEL) if use_gemini else DEFAULT_MODEL,
        ),
    }


# Runner-up guesses are shown to the LLM only when they are plausible and the top guess is not sure.
ALT_MIN_PROB = 0.05
ALT_IF_TOP_BELOW = 0.9


def describe(labels: list[str], alternatives: list[list] | None = None) -> str:
    """The user message: glosses in order, uncertain ones with their alternatives.

    alternatives[i] is the ranked guesses for sign i: [[label, prob], ...], best first.
    """
    parts = []
    for i, label in enumerate(labels):
        part = to_gloss(label)
        ranked = alternatives[i] if alternatives and i < len(alternatives) else []
        top = ranked[0][1] if ranked else 1.0
        alts = [(l, p) for l, p in ranked[1:] if p >= ALT_MIN_PROB] if top < ALT_IF_TOP_BELOW else []
        if alts:
            part += " (or " + ", ".join(f"{to_gloss(l)} {round(p * 100)}%" for l, p in alts) + ")"
        parts.append(part)
    return " ".join(parts)


def clean_reply(text: str) -> str:
    line = next((l for l in text.strip().splitlines() if l.strip()), "")
    return line.strip().strip('"').strip("'").strip()


def translate(labels: list[str], alternatives: list[list] | None = None,
              temperature: float = 0.3, timeout: float = 20.0) -> dict:
    """Return {"sentence", "glosses", "source", "error", "model"}.

    alternatives: optional ranked guesses per sign (see describe), so the LLM can use
    context to fix a likely recognition error such as I read as YOU.
    source is "llm" on success, otherwise "fallback" (the glosses joined) with
    the reason in "error" so callers can show it instead of failing silently.
    """
    glosses = " ".join(to_gloss(l) for l in labels)
    settings = llm_settings()
    result = {"sentence": "", "glosses": glosses, "source": "fallback", "error": None, "model": settings["model"]}
    if not labels:
        return result
    fallback = " ".join(l.strip() for l in labels)

    if not settings["api_key"]:
        return {**result, "sentence": fallback, "error": "No LLM API key configured"}
    try:
        request = Request(
            f"{settings['base_url']}/chat/completions",
            data=json.dumps({
                "model": settings["model"],
                "temperature": temperature,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": describe(labels, alternatives)},
                ],
            }).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {settings['api_key']}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
        sentence = clean_reply(data["choices"][0]["message"]["content"])
    except Exception as e:  # network, auth, retired model, malformed reply
        return {**result, "sentence": fallback, "error": f"{type(e).__name__}: {e}"}
    if not sentence or sentence.rstrip(".") == NO_TRANSLATION:
        return {**result, "sentence": fallback, "error": "LLM could not translate this sequence"}
    return {**result, "sentence": sentence, "source": "llm"}
```

### `isl/model.py`

The BiLSTM-with-attention sign classifier. It defines the additive attention pooling layer,
the model itself (LayerNorm, bidirectional LSTM, attention, classifier), and a checkpoint
loader that reads the class count from the saved weights so old checkpoints load unchanged.

```python
"""BiLSTM + attention classifier (paper Sec. III-D).

Module names are kept identical to the original code so the 2024
checkpoints in ``models/`` load without conversion.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import FEATURE_DIM


class AttentionLayer(nn.Module):
    """Additive attention pooling over time."""

    def __init__(self, hidden_size):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),  # *2 for bidirectional
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, hidden_states):
        attention_weights = F.softmax(self.attention(hidden_states), dim=1)
        attended = torch.sum(attention_weights * hidden_states, dim=1)
        return attended, attention_weights


class SignLanguageModel(nn.Module):
    def __init__(self, input_size=FEATURE_DIM, hidden_size=256, num_layers=2, num_classes=24, dropout=0.5):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.layer_norm = nn.LayerNorm(input_size)
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.attention = AttentionLayer(hidden_size)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x):
        """x: (batch, frames, features) -> (logits, attention weights)."""
        lstm_out, _ = self.lstm(self.layer_norm(x))
        attended, attention_weights = self.attention(lstm_out)
        return self.classifier(attended), attention_weights


def load_checkpoint(path, model_config: dict | None = None, device="cpu"):
    """Load a checkpoint saved by ``scripts/train.py`` or the original 2024 notebook.

    Returns (model, checkpoint_dict). The class count is read from the weights.
    """
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    state = checkpoint["model_state_dict"]
    cfg = dict(model_config or checkpoint.get("model_config") or {})
    cfg["num_classes"] = state["classifier.3.weight"].shape[0]
    model = SignLanguageModel(**cfg).to(device)
    model.load_state_dict(state)
    model.eval()
    return model, checkpoint
```

### `isl/features.py`

Feature vector construction from landmarks. It is the single definition of the model's
input: it normalises each landmark part to [-1, 1], concatenates pose and both hands into
the 108-value per-frame vector, and resamples variable-length sequences to 65 frames.

```python
"""Per-frame feature vector and sequence resampling.

This module is the single definition of the model's input. Training
(``scripts/preprocess.py``), offline inference (``scripts/infer_video.py``) and
the browser app (``web/js/features.js``, kept in sync by
``tests/test_js_parity.py``) all produce features exactly this way.

Feature layout per frame (108 values):
    [ pose 11..22 (12 x 2) | left hand (21 x 2) | right hand (21 x 2) ]
Each part is min-max normalised to [-1, 1] on x and y independently.
A part that was not detected stays all-zero.
"""

import numpy as np

POSE_INDICES = list(range(11, 23))  # shoulders, elbows, wrists, hand points
NUM_POSE = len(POSE_INDICES)
NUM_HAND = 21
FEATURE_DIM = (NUM_POSE + 2 * NUM_HAND) * 2  # 108
SEQ_LEN = 65


def normalize_part(points: np.ndarray) -> np.ndarray:
    """Scale an (N, 2) landmark array to [-1, 1] per axis; all-zero input is returned unchanged."""
    points = np.asarray(points, dtype=np.float32)
    if not points.any():
        return points.copy()
    out = points.copy()
    for axis in (0, 1):
        lo, hi = out[:, axis].min(), out[:, axis].max()
        if hi > lo:
            out[:, axis] = 2 * (out[:, axis] - lo) / (hi - lo) - 1
    return out


def frame_features(pose=None, left_hand=None, right_hand=None) -> np.ndarray:
    """Build the 108-d feature vector from raw (x, y) landmarks.

    pose: (12, 2) upper-body points (MediaPipe pose indices 11-22) or None.
    left_hand / right_hand: (21, 2) hand points or None.
    """
    pose = np.zeros((NUM_POSE, 2), np.float32) if pose is None else pose
    left_hand = np.zeros((NUM_HAND, 2), np.float32) if left_hand is None else left_hand
    right_hand = np.zeros((NUM_HAND, 2), np.float32) if right_hand is None else right_hand
    return np.concatenate([
        normalize_part(pose).ravel(),
        normalize_part(left_hand).ravel(),
        normalize_part(right_hand).ravel(),
    ]).astype(np.float32)


def resample_sequence(frames, length: int = SEQ_LEN) -> np.ndarray:
    """Resample a (T, D) sequence to (length, D).

    Longer sequences are sampled uniformly; shorter ones are linearly
    interpolated between neighbouring frames.
    """
    frames = np.asarray(frames, dtype=np.float32)
    if len(frames) == 0:
        raise ValueError("cannot resample an empty sequence")
    if len(frames) == length:
        return frames
    if len(frames) > length:
        return frames[np.linspace(0, len(frames) - 1, length).astype(int)]

    positions = np.linspace(0, len(frames) - 1, length)
    out = np.empty((length, frames.shape[1]), np.float32)
    for k, pos in enumerate(positions):
        i = int(pos)
        if i >= len(frames) - 1:
            out[k] = frames[-1]
            continue
        alpha = pos - i
        out[k] = frames[i] * (1 - alpha) + frames[i + 1] * alpha
    return out
```

### `isl/landmarks.py`

MediaPipe landmark extraction. It downloads the hand and pose `.task` models on demand,
runs a streaming extractor that returns pose and both hands per frame (matching the browser
features), and provides helpers to iterate video frames and extract features from a file.

```python
"""MediaPipe Tasks landmark extraction (hands + pose) for video frames.

Uses the same ``.task`` model files as the browser app, so features computed
here match what the web UI feeds the classifier.
"""

import os
import urllib.request
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")  # silence MediaPipe's C++ info/warning logs
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2  # noqa: E402
import mediapipe as mp  # noqa: E402
import numpy as np  # noqa: E402

from .features import NUM_HAND, POSE_INDICES, frame_features  # noqa: E402

MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "mediapipe"
MODEL_URLS = {
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    "pose_landmarker_full.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
}

# Detection thresholds used by the original app.
MIN_HAND_DETECTION = 0.7
MIN_POSE_DETECTION = 0.7


def ensure_models(model_dir: Path = MODEL_DIR) -> dict:
    """Download the MediaPipe model files if missing; return name -> path."""
    model_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, url in MODEL_URLS.items():
        path = model_dir / name
        if not path.exists():
            print(f"Downloading {name} ...")
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(path)
        paths[name] = path
    return paths


def assign_hands(hand_landmarks, handedness):
    """Split detected hands into (left, right) slots using MediaPipe's label as-is.

    This matches the original training features (verified against the feature
    overlay in the 2024 sample videos). The 2024 Streamlit app swapped the
    labels, which fed the model mirrored hand slots and hurt live accuracy.
    If two hands get the same label, the later one wins.
    """
    left = right = None
    for landmarks, labels in zip(hand_landmarks, handedness):
        coords = np.array([[p.x, p.y] for p in landmarks], np.float32)
        if coords.shape[0] != NUM_HAND:
            continue
        if labels[0].category_name == "Left":
            left = coords
        else:
            right = coords
    return left, right


class LandmarkExtractor:
    """Streaming extractor: call :meth:`features` once per frame, in order."""

    def __init__(self, model_dir: Path = MODEL_DIR):
        paths = ensure_models(model_dir)
        vision = mp.tasks.vision
        base = mp.tasks.BaseOptions
        mode = vision.RunningMode.VIDEO
        self.hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=base(model_asset_path=str(paths["hand_landmarker.task"])),
            running_mode=mode, num_hands=2, min_hand_detection_confidence=MIN_HAND_DETECTION))
        self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=base(model_asset_path=str(paths["pose_landmarker_full.task"])),
            running_mode=mode, min_pose_detection_confidence=MIN_POSE_DETECTION))
        self._last_ts = -1

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int):
        """Return raw (pose, left_hand, right_hand) arrays (None when not detected)."""
        timestamp_ms = max(int(timestamp_ms), self._last_ts + 1)  # must strictly increase
        self._last_ts = timestamp_ms
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        hand_result = self.hands.detect_for_video(image, timestamp_ms)
        pose_result = self.pose.detect_for_video(image, timestamp_ms)

        pose = None
        if pose_result.pose_landmarks:
            lm = pose_result.pose_landmarks[0]
            pose = np.array([[lm[i].x, lm[i].y] for i in POSE_INDICES], np.float32)
        left, right = assign_hands(hand_result.hand_landmarks, hand_result.handedness)
        return pose, left, right

    def features(self, frame_bgr: np.ndarray, timestamp_ms: int) -> np.ndarray:
        return frame_features(*self.detect(frame_bgr, timestamp_ms))

    def close(self):
        self.hands.close()
        self.pose.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def iter_video_frames(path, fps: float | None = None, transform=None):
    """Yield (timestamp_ms, frame_bgr) from a video file.

    fps: if given, frames are subsampled to roughly this rate.
    transform: optional callable applied to each frame (used for augmentation).
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open video: {path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = 1.0 if not fps or fps >= src_fps else src_fps / fps
    next_keep, idx = 0.0, 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx >= next_keep:
                next_keep += step
                if transform is not None:
                    frame = transform(frame)
                yield int(idx * 1000 / src_fps), frame
            idx += 1
    finally:
        cap.release()


def extract_video_features(path, extractor: LandmarkExtractor | None = None,
                           fps: float | None = None, transform=None) -> np.ndarray:
    """Return a (T, 108) feature array for every (kept) frame of a video."""
    own = extractor is None
    extractor = extractor or LandmarkExtractor()
    try:
        feats = [extractor.features(frame, ts) for ts, frame in iter_video_frames(path, fps, transform)]
    finally:
        if own:
            extractor.close()
    return np.stack(feats) if feats else np.zeros((0, 108), np.float32)
```

### `isl/segmenter.py`

Stillness-based sign segmentation. It provides the reference motion segmenter from the
paper and a hand-position segmenter (used by the app) that cuts signs by where the hands
are and when they hold still, so no threshold depends on the frame rate.

```python
"""Motion-based segmentation of a continuous feature stream into single signs.

Reference implementation of the paper's real-time algorithm. The browser app
uses a line-for-line port (``web/js/segmenter.js``); ``tests/test_js_parity.py``
checks that both produce the same segments.

A sign starts when the mean absolute change between consecutive feature
vectors exceeds ``start_threshold``. It ends after ``static_frames``
consecutive low-motion frames (or at ``max_frames``). The emitted segment
includes those trailing still frames, as in the original app, but is only
emitted if at least ``min_frames`` of its frames had motion. (The original
counted the still frames too, so any twitch became a "sign".) Thresholds are
per *processed* frame, so the processing rate matters (``fps``).
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class SegmenterConfig:
    fps: float = 15.0
    start_threshold: float = 0.05
    static_threshold: float = 0.05
    static_frames: int = 20
    min_frames: int = 8
    max_frames: int = 200


class MotionSegmenter:
    def __init__(self, config: SegmenterConfig | None = None):
        self.config = config or SegmenterConfig()
        self.reset()

    def reset(self):
        self.prev = None
        self.frames = []
        self.static_count = 0
        self.active = False
        self.motion = 0.0

    def flush(self):
        """End of stream: return the sign in progress (if long enough), else None."""
        segment, moving = self.frames, len(self.frames) - self.static_count
        active = self.active
        self.reset()
        if active and moving >= self.config.min_frames:
            return np.stack(segment)
        return None

    def push(self, features: np.ndarray):
        """Feed one frame. Returns a (T, D) array when a sign completes, else None."""
        cfg = self.config
        features = np.asarray(features, np.float32)
        prev, self.prev = self.prev, features
        if prev is None:
            return None

        self.motion = float(np.mean(np.abs(features - prev)))
        if self.motion > cfg.start_threshold and not self.active:
            self.active = True
            self.frames = []
            self.static_count = 0
        if not self.active:
            return None

        self.frames.append(features)
        self.static_count = self.static_count + 1 if self.motion < cfg.static_threshold else 0
        if self.static_count >= cfg.static_frames or len(self.frames) >= cfg.max_frames:
            segment, moving = self.frames, len(self.frames) - self.static_count
            self.active = False
            self.frames = []
            self.static_count = 0
            if moving >= cfg.min_frames:
                return np.stack(segment)
        return None


# ---------------------------------------------------------------------------
# Hand-position segmenter (2026 rework)
# ---------------------------------------------------------------------------

@dataclass
class HandSegmenterConfig:
    """Times are in seconds and positions in shoulder widths, so nothing depends on fps.

    raise_on / raise_off: how far below the shoulders the higher wrist may be for a
    hand to count as raised (hysteresis: start below raise_on, end above raise_off).
    On INCLUDE's validation clips the resting wrist sits 2.6-3.2 shoulder widths below
    the shoulders and the signing wrist -1.1 to 0.6, so these have a wide margin.
    """
    fps: float = 15.0
    raise_on: float = 1.8
    raise_off: float = 2.2
    preroll: float = 0.4       # frames kept from before the hand rose (clips start at rest)
    postroll: float = 0.3      # frames kept after it dropped (clips end at rest)
    min_sign: float = 0.4      # shortest raised stretch that counts as a sign
    max_sign: float = 6.0
    still_speed: float = 0.35  # shoulder widths per second: below this the hands are holding still
    pause: float = 0.8         # a hold this long with the hands up ends a sign; long enough not to split
                               # compound signs like GOOD-MORNING (0.5-1.0 s score the same on val sentences)
    move_speed: float = 0.7    # after such a hold, moving faster than this starts the next sign


def wrist_signals(pose):
    """(height of the higher wrist below the shoulders, wrist positions, shoulder width) in shoulder widths.

    pose: (12, 2) raw landmarks for MediaPipe pose points 11-22, or None / NaN when not detected.
    """
    if pose is None or np.isnan(pose[:2]).any():
        return None, None, None
    shoulders = pose[0], pose[1]
    width = float(np.linalg.norm(shoulders[0] - shoulders[1]))
    if width < 1e-6:
        return None, None, None
    sy = (shoulders[0][1] + shoulders[1][1]) / 2
    wrists = pose[4:6]
    heights = (wrists[:, 1] - sy) / width
    return float(np.nanmin(heights)), wrists / width, width


class HandSegmenter:
    """Cut signs from a stream by where the hands are, not by how much the features change.

    A sign starts when a hand rises to the chest and ends when the hands drop back to
    rest, or when they hold still for `pause` seconds (so signs can follow each other
    without lowering the hands). Segments include a little rest before and after,
    like the isolated training clips. Same interface as MotionSegmenter, plus `pose`.
    """

    def __init__(self, config: HandSegmenterConfig | None = None):
        self.config = config or HandSegmenterConfig()
        c = self.config
        # round half up, like JavaScript's Math.round (Python's round() would give 4 for 4.5)
        self.n = {k: max(1, int(np.floor(getattr(c, k) * c.fps + 0.5)))
                  for k in ("preroll", "postroll", "min_sign", "max_sign", "pause")}
        self.reset()

    def reset(self):
        from collections import deque
        self.state = "idle"
        self.buffer = deque(maxlen=self.n["preroll"])
        self.frames, self.core, self.still, self.post_left = [], 0, 0, 0
        self.prev_wrists = None
        self.motion = 0.0   # wrist speed, shoulder widths per second (shown in the trace)
        self.height = None  # higher wrist below the shoulders, shoulder widths

    @property
    def active(self):
        return self.state in ("active", "post")

    def _start(self, features):
        self.frames = [*self.buffer, features]
        self.core, self.still = 1, 0
        self.state = "active"

    def _emit(self, next_state):
        segment, core = self.frames, self.core
        self.state = next_state
        self.frames, self.core, self.still = [], 0, 0
        return np.stack(segment) if core >= self.n["min_sign"] else None

    def push(self, features, pose=None):
        c = self.config
        features = np.asarray(features, np.float32)
        height, wrists, _ = wrist_signals(pose)
        if wrists is not None and self.prev_wrists is not None:
            step = np.nan_to_num(np.linalg.norm(wrists - self.prev_wrists, axis=1), nan=0.0)
            self.motion = float(step.max() * c.fps)
        if wrists is not None:
            self.prev_wrists = wrists
            self.height = height
        height = self.height  # keep the last known position through a missed frame
        raised_on = height is not None and height < c.raise_on
        lowered = height is not None and height > c.raise_off
        out = None

        if self.state == "idle":
            if raised_on:
                self._start(features)
            else:
                self.buffer.append(features)
        elif self.state == "held":
            self.buffer.append(features)
            if lowered:
                self.state = "idle"
            elif self.motion > c.move_speed:
                self._start(features)
        elif self.state == "active":
            self.frames.append(features)
            self.core += 1
            if lowered:
                self.state, self.post_left = "post", self.n["postroll"]
            elif self.motion < c.still_speed:
                self.still += 1
                if self.still >= self.n["pause"]:
                    self.frames = self.frames[: len(self.frames) - self.still + self.n["postroll"]]
                    self.core -= self.still
                    out = self._emit("held")
                    self.buffer.clear()
            else:
                self.still = 0
            if self.state == "active" and self.core >= self.n["max_sign"]:
                out = self._emit("held")
        elif self.state == "post":
            if raised_on:  # rose again before the post-roll finished: a new sign
                out = self._emit("idle")
                self._start(features)
            else:
                self.frames.append(features)
                self.post_left -= 1
                if self.post_left <= 0:
                    out = self._emit("idle")
                    self.buffer.clear()
        return out

    def flush(self):
        out = self._emit("idle") if self.active else None
        self.reset()
        return out
```

### `isl/config.py`

Configuration and vocabulary handling. It loads the `configs/*.yaml` experiment files into
a `Config` dataclass, exposes the sign labels and derived paths, and rejects duplicate
labels so the vocabulary stays unambiguous.

```python
"""Experiment config loading (``configs/*.yaml``)."""

from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Sign:
    label: str      # display name / class name
    include: str    # INCLUDE folder, e.g. "Greetings/48. Hello"


@dataclass
class Config:
    name: str
    signs: list[Sign]
    data: dict = field(default_factory=dict)
    augment: dict = field(default_factory=dict)
    model: dict = field(default_factory=dict)
    train: dict = field(default_factory=dict)
    path: Path | None = None

    @property
    def labels(self) -> list[str]:
        return [s.label for s in self.signs]

    @property
    def include_root(self) -> Path:
        return ROOT / self.data.get("include_root", "data/include")

    @property
    def processed_dir(self) -> Path:
        return ROOT / self.data.get("processed_dir", f"data/processed/{self.name}")

    @property
    def seq_len(self) -> int:
        return int(self.data.get("seq_len", 65))


def load_config(path) -> Config:
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    signs = [Sign(**s) for s in raw.pop("signs")]
    labels = [s.label for s in signs]
    if len(set(labels)) != len(labels):
        raise ValueError(f"duplicate labels in {path}")
    return Config(signs=signs, path=path, **raw)
```

### `scripts/train.py`

The training entry point. It builds the train/validation datasets, trains the model with
AdamW, cross-entropy, ReduceLROnPlateau and early stopping on validation accuracy, and
saves the best checkpoint, a metrics CSV and training curves.

```python
"""Train the BiLSTM + attention classifier on preprocessed landmark sequences.

Follows the paper's setup: Adam-family optimizer (AdamW, lr 1e-3, weight decay 0.01), cross-entropy,
batch 32, ReduceLROnPlateau (x0.5, patience 5) and early stopping (patience 15)
on validation accuracy. Saves the best checkpoint, a metrics CSV and training
curves to ``runs/<config name>/``.

    python scripts/train.py --config configs/isl24.yaml
"""

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from isl.config import ROOT, load_config  # noqa: E402
from isl.data import SequenceDataset  # noqa: E402
from isl.model import SignLanguageModel  # noqa: E402


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits, _ = model(x)
            loss = criterion(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            count += len(y)
    return total_loss / count, correct / count


def plot_curves(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [h["epoch"] for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(epochs, [h["train_loss"] for h in history], label="train")
    ax1.plot(epochs, [h["val_loss"] for h in history], label="validation")
    ax1.set(xlabel="Epoch", ylabel="Loss", title="Loss")
    ax2.plot(epochs, [h["train_acc"] for h in history], label="train")
    ax2.plot(epochs, [h["val_acc"] for h in history], label="validation")
    ax2.set(xlabel="Epoch", ylabel="Accuracy", title="Accuracy")
    for ax in (ax1, ax2):
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", help="output directory (default runs/<name>)")
    ap.add_argument("--epochs", type=int, help="override train.max_epochs")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cfg = load_config(args.config)
    tc = cfg.train
    seed_everything(int(tc.get("seed", 42)))
    out = Path(args.out) if args.out else ROOT / "runs" / cfg.name
    out.mkdir(parents=True, exist_ok=True)

    train_ds = SequenceDataset(cfg.processed_dir, cfg.labels, "train", cfg.seq_len)
    val_ds = SequenceDataset(cfg.processed_dir, cfg.labels, "val", cfg.seq_len, include_augmented=False)
    print(f"train {len(train_ds)} samples, val {len(val_ds)} samples, {len(cfg.labels)} classes, device {args.device}")

    generator = torch.Generator().manual_seed(int(tc.get("seed", 42)))
    train_loader = DataLoader(train_ds, batch_size=tc.get("batch_size", 32), shuffle=True, generator=generator)
    val_loader = DataLoader(val_ds, batch_size=256)

    model_config = {**cfg.model, "num_classes": len(cfg.labels)}
    model = SignLanguageModel(**model_config).to(args.device)
    criterion = nn.CrossEntropyLoss()
    # AdamW (decoupled weight decay). With plain Adam, weight_decay=0.01 is added to the
    # gradients and swamps the LSTM's small gradients: on the 60-sign set the model never
    # left chance level (loss stuck at ln 60), while AdamW reaches >90% val in 4 epochs.
    optimizer = torch.optim.AdamW(model.parameters(), lr=tc.get("lr", 1e-3), weight_decay=tc.get("weight_decay", 0.01))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=tc.get("lr_factor", 0.5), patience=tc.get("lr_patience", 5))

    max_epochs = args.epochs or tc.get("max_epochs", 200)
    patience = tc.get("early_stop_patience", 15)
    best_acc, best_epoch, history = -1.0, 0, []
    for epoch in range(1, max_epochs + 1):
        start = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, args.device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, args.device)
        scheduler.step(val_acc)
        lr = optimizer.param_groups[0]["lr"]
        history.append(dict(epoch=epoch, train_loss=train_loss, train_acc=train_acc,
                            val_loss=val_loss, val_acc=val_acc, lr=lr))
        improved = val_acc > best_acc
        print(f"epoch {epoch:3d}  train {train_loss:.4f}/{train_acc:.3f}  "
              f"val {val_loss:.4f}/{val_acc:.3f}  lr {lr:.1e}  {time.time() - start:.1f}s" + ("  *" if improved else ""))
        if improved:
            best_acc, best_epoch = val_acc, epoch
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "value": val_acc,
                "labels": cfg.labels,
                "model_config": cfg.model,
                "seq_len": cfg.seq_len,
                "config": cfg.name,
            }, out / "best.pt")
        elif epoch - best_epoch >= patience:
            print(f"early stopping: no improvement for {patience} epochs")
            break

    with open(out / "history.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    plot_curves(history, out / "training_curves.png")
    (out / "summary.json").write_text(json.dumps(
        {"best_val_acc": best_acc, "best_epoch": best_epoch, "epochs_run": len(history),
         "train_samples": len(train_ds), "val_samples": len(val_ds)}, indent=2), encoding="utf-8")
    print(f"best val acc {best_acc:.4f} at epoch {best_epoch} -> {out / 'best.pt'}")


if __name__ == "__main__":
    main()
```

### `scripts/infer_video.py`

Offline video inference. It runs the full pipeline on a video file without a browser:
either classifying a whole clip as a single sign, or segmenting it into signs, classifying
each, and (optionally) translating the resulting gloss sequence.

```python
"""Run the full pipeline on a video file (no browser needed).

--mode isolated   classify the whole clip as one sign (like an INCLUDE video)
--mode continuous segment the clip by motion, classify each sign, then
                  translate the gloss sequence with the LLM

    python scripts/infer_video.py clip.mp4 --mode isolated
    python scripts/infer_video.py sentence.mp4 --mode continuous --translate
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from isl.config import ROOT, load_config  # noqa: E402
from isl.features import resample_sequence  # noqa: E402
from isl.features import frame_features  # noqa: E402
from isl.landmarks import LandmarkExtractor, extract_video_features, iter_video_frames  # noqa: E402
from isl.model import load_checkpoint  # noqa: E402
from isl.segmenter import HandSegmenter, HandSegmenterConfig  # noqa: E402


def classify(model, segment, labels, seq_len, top_k=3):
    x = torch.from_numpy(resample_sequence(segment, seq_len)).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(x)[0], dim=1)[0].numpy()
    order = np.argsort(probs)[::-1][:top_k]
    return [(labels[i], float(probs[i])) for i in order]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--config", default=str(ROOT / "configs" / "isl60.yaml"))
    ap.add_argument("--checkpoint", default=str(ROOT / "models" / "isl60" / "best.pt"))
    ap.add_argument("--mode", choices=["isolated", "continuous"], default="isolated")
    ap.add_argument("--fps", type=float, default=HandSegmenterConfig.fps,
                    help="processing rate for continuous mode (segmenter thresholds assume this)")
    ap.add_argument("--min-confidence", type=float, default=0.5)
    ap.add_argument("--translate", action="store_true", help="send detected glosses to the LLM")
    args = ap.parse_args()

    cfg = load_config(args.config)
    model, ckpt = load_checkpoint(args.checkpoint, cfg.model)
    labels = ckpt.get("labels") or cfg.labels

    if args.mode == "isolated":
        feats = extract_video_features(args.video)
        print(f"{len(feats)} frames")
        for label, p in classify(model, feats, labels, cfg.seq_len):
            print(f"  {label:15s} {p:.1%}")
        return

    with LandmarkExtractor() as ex:  # raw landmarks: the segmenter needs wrist positions
        frames = [ex.detect(frame, ts) for ts, frame in iter_video_frames(args.video, fps=args.fps)]
    segmenter = HandSegmenter(HandSegmenterConfig(fps=args.fps))
    words = []
    for t, raw in enumerate([*frames, None]):
        if raw is None:
            segment = segmenter.flush()  # the clip may end mid-sign
        else:
            pose, left, right = raw
            segment = segmenter.push(frame_features(pose, left, right), pose)
        if segment is None:
            continue
        top = classify(model, segment, labels, cfg.seq_len)
        label, p = top[0]
        accepted = p >= args.min_confidence and (not words or words[-1] != label)
        alts = ", ".join(f"{l} {q:.0%}" for l, q in top[1:])
        print(f"[{t / args.fps:6.2f}s] {label:15s} {p:.0%}  ({alts}){'' if accepted else '  - skipped'}")
        if accepted:
            words.append(label)

    print("glosses:", " ".join(words) or "(none)")
    if args.translate and words:
        from isl.translate import translate

        load_dotenv(ROOT / ".env")
        result = translate(words)
        print("sentence:", result["sentence"], "" if result["source"] == "llm" else f"[fallback: {result['error']}]")


if __name__ == "__main__":
    main()
```

### `tests/test_vision.py`

Unit tests for the vision module. They check that `recognize_sign` sends ordered frames and
only allows the vocabulary labels (plus `Unknown`), is never called without a key, and
rejects invalid frames, invalid vocabularies and out-of-range model output.

```python
import base64
import json

import pytest

from isl import vision


def jpeg_data(size=16):
    return base64.b64encode(b"\xff\xd8" + b"x" * size).decode("ascii")


class FakeResponse:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self):
        return self.payload


def gemini_response(label="Hello", confidence=0.92):
    return {
        "candidates": [{
            "content": {
                "parts": [{
                    "text": json.dumps({"label": label, "confidence": confidence})
                }]
            }
        }]
    }


def test_recognize_sign_sends_ordered_frames_and_allowed_labels(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    captured = {}

    def fake_urlopen(request, timeout):
        captured["request"] = request
        captured["timeout"] = timeout
        return FakeResponse(gemini_response())

    monkeypatch.setattr(vision, "urlopen", fake_urlopen)
    result = vision.recognize_sign(
        [jpeg_data(), jpeg_data(20)],
        ["Hello", "Thank you"],
        ["Hello", "invented label"],
    )

    payload = json.loads(captured["request"].data)
    parts = payload["contents"][0]["parts"]
    assert result == {"label": "Hello", "confidence": 0.92, "model": vision.DEFAULT_MODEL}
    assert len([part for part in parts if "inlineData" in part]) == 2
    assert payload["generationConfig"]["responseSchema"]["properties"]["label"]["enum"] == [
        "Hello", "Thank you", "Unknown"
    ]
    assert captured["request"].get_header("X-goog-api-key") == "test-key"
    assert captured["timeout"] == 12.0


def test_recognize_sign_does_not_call_api_without_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    def unexpected_request(*_, **__):
        pytest.fail("Gemini should not be called without an API key")

    monkeypatch.setattr(vision, "urlopen", unexpected_request)
    with pytest.raises(vision.VisionError, match="not configured"):
        vision.recognize_sign([jpeg_data(), jpeg_data()], ["Hello"])


@pytest.mark.parametrize(
    ("frames", "labels", "message"),
    [
        ([jpeg_data()], ["Hello"], "Expected 2-8"),
        ([jpeg_data(), "not-base64"], ["Hello"], "Invalid base64"),
        ([base64.b64encode(b"not-jpeg").decode()] * 2, ["Hello"], "must be JPEG"),
        ([jpeg_data(), jpeg_data()], ["Hello", "Hello"], "Invalid sign vocabulary"),
    ],
)
def test_recognize_sign_rejects_invalid_input(monkeypatch, frames, labels, message):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    with pytest.raises(vision.VisionError, match=message):
        vision.recognize_sign(frames, labels)


@pytest.mark.parametrize(
    ("label", "confidence"),
    [("Outside vocabulary", 0.99), ("Hello", 1.1), ("Hello", -0.1)],
)
def test_recognize_sign_rejects_unconstrained_model_output(monkeypatch, label, confidence):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(
        vision,
        "urlopen",
        lambda *_args, **_kwargs: FakeResponse(gemini_response(label, confidence)),
    )
    with pytest.raises(vision.VisionError, match="outside the allowed range"):
        vision.recognize_sign([jpeg_data(), jpeg_data()], ["Hello"])
```

## Other modules

The following Python files are part of the project but are not embedded above:

- `isl/__init__.py` — package docstring describing the ISL recognition and translation library.
- `isl/data.py` — `SequenceDataset` over the preprocessed `.npy` landmark sequences and `manifest.csv`.
- `isl/augment.py` — video-level augmentation (Gaussian noise, rotation, cutout) applied before landmark extraction.
- `scripts/preprocess.py` — videos to per-frame landmark features, plus augmented copies for the train split.
- `scripts/download_include.py` — downloads only the INCLUDE videos needed by a config, using HTTP range requests.
- `scripts/cache_landmarks.py` — caches raw (un-normalised) landmarks for the val/test videos.
- `scripts/evaluate.py` — evaluates a checkpoint: accuracy, macro F1, per-class report and confusion matrix.
- `scripts/eval_continuous.py` — continuous-signing benchmark that measures word error rate on joined clips.
- `scripts/export_onnx.py` — exports a checkpoint to ONNX for the browser and verifies it against PyTorch.
- `scripts/run_all.py` — one command for the whole pipeline: download, preprocess, train, evaluate, export.
- `server/__init__.py` — package marker for the server package.
- `server/__main__.py` — CLI entry point that runs the app with uvicorn (`python -m server`).

## License

This project is released under the MIT License. See [`LICENSE`](LICENSE).

Copyright (c) 2025 Reuben Rouse

Data: INCLUDE, Sridhar et al., ACM Multimedia 2020, CC BY 4.0.

Credits: [@reubenjrouse](https://github.com/reubenjrouse) and
[@leharrathore25](https://github.com/leharrathore25), supervised by Dr. Vaishali Kulkarni
(NMIMS, Mumbai).

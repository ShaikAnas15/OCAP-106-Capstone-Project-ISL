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


def _call_gemini(payload: dict, timeout: float) -> tuple[dict, str]:
    """POST a generateContent request, retrying transient errors and trying fallbacks."""
    settings = vision_settings()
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
    return result, model


def _first_text(result: dict) -> str:
    return result["candidates"][0]["content"]["parts"][0]["text"]


OPEN_PROMPT = (
    "Name the Indian Sign Language (ISL) sign shown in these frames, which are in "
    "chronological order. Focus on the hand shape, orientation, position and movement; "
    "ignore the room, clothing and the person. Answer with the single most likely English "
    "word or short phrase for the sign, for example \"school\" or \"thank you\". "
    "If no sign is clearly visible, answer exactly \"Unknown\". "
    "Return a confidence from 0 to 1."
)


def recognize_open(frames: list[str], timeout: float = 12.0) -> dict:
    """Name a sign with no fixed vocabulary, so signs outside the 60 trained words work."""
    if not vision_settings()["api_key"]:
        raise VisionError("Gemini vision is not configured; set GEMINI_API_KEY")
    images = _image_parts(frames)
    payload = {
        "contents": [{"role": "user", "parts": [{"text": OPEN_PROMPT}, *images]}],
        "generationConfig": {
            "temperature": 0,
            "maxOutputTokens": 60,
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {
                    "text": {"type": "STRING"},
                    "confidence": {"type": "NUMBER"},
                },
                "required": ["text", "confidence"],
            },
        },
    }
    result, model = _call_gemini(payload, timeout)
    try:
        prediction = json.loads(_first_text(result))
        text = str(prediction["text"]).strip()
        confidence = float(prediction["confidence"])
    except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise VisionError("Gemini returned an invalid sign prediction") from exc
    if not text or not 0.0 <= confidence <= 1.0:
        raise VisionError("Gemini returned text or confidence outside the allowed range")
    return {"text": text, "confidence": confidence, "model": model}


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
    result, model = _call_gemini(payload, timeout)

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

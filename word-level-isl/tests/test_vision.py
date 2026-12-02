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

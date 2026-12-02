"""ISL Chat backend.

* Serves the static frontend.
* Keeps a WebSocket hub so two (or more) users in a room can chat.
* Classifies hand landmarks coming from the browser into signs.
* Stores collected landmark samples so the model can be retrained.

Run with:  python -m uvicorn main:app --host 0.0.0.0 --port 8000
(from inside the ``backend`` directory, or use the repo-root launcher).
"""

from __future__ import annotations

import asyncio
import csv
import itertools
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from recognition import (
    CONFIDENCE_THRESHOLD,
    DEFAULT_ASPECT,
    FEATURE_SIZE,
    GESTURE_WORDS,
    SignClassifier,
    build_features,
)

import composer

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR.parent / "frontend"
DATASET_DIR = BASE_DIR.parent / "training" / "dataset"
DATASET_CSV = DATASET_DIR / "landmarks.csv"
MAX_HISTORY = 200

app = FastAPI(title="ISL Chat")
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

classifier = SignClassifier()
history: list[dict[str, Any]] = []
_ids = itertools.count(1)

# Which sentence-formation backend to use is decided once, at startup.
composer.refresh()


# --------------------------------------------------------------------------- #
# Dataset helpers
# --------------------------------------------------------------------------- #
def dataset_stats() -> dict[str, int]:
    if not DATASET_CSV.exists():
        return {}
    counts: dict[str, int] = {}
    with DATASET_CSV.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            label = (row.get("label") or "").strip()
            if label:
                counts[label] = counts.get(label, 0) + 1
    return counts


def ensure_group_column() -> None:
    """Add source groups to legacy rows before appending session-tagged samples."""
    if not DATASET_CSV.exists():
        return
    with DATASET_CSV.open(newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader, [])
        if not header or "group_id" in header:
            return
        rows = list(reader)

    temp_path = DATASET_CSV.with_name(f"{DATASET_CSV.name}.tmp")
    block_counts: dict[str, int] = {}
    try:
        with temp_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(header + ["group_id"])
            start = 0
            while start < len(rows):
                label = rows[start][0].strip() if rows[start] else ""
                end = start + 1
                while end < len(rows) and rows[end] and rows[end][0].strip() == label:
                    end += 1
                block = block_counts.get(label, 0)
                block_counts[label] = block + 1
                block_size = end - start
                grouped_rows = block_size - (block_size % 4)
                for index in range(start, end):
                    relative = index - start
                    group = relative // 4 if relative < grouped_rows else grouped_rows // 4 + relative - grouped_rows
                    writer.writerow(rows[index] + [f"legacy:{label}:{block:04d}:{group:06d}"])
                start = end
        # Replace atomically so an interrupted upgrade leaves the original intact.
        os.replace(temp_path, DATASET_CSV)
    finally:
        temp_path.unlink(missing_ok=True)


def read_aspect(data: dict[str, Any]) -> float:
    """Camera width/height, which undoes MediaPipe's per-axis normalisation."""
    try:
        aspect = float(data.get("aspect") or 0.0)
    except (TypeError, ValueError):
        aspect = 0.0
    return aspect if 0.5 <= aspect <= 4.0 else DEFAULT_ASPECT


def append_sample(
    label: str,
    hands: list[dict[str, Any]],
    session_id: str | None = None,
    aspect: float = DEFAULT_ASPECT,
) -> int:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    is_new = not DATASET_CSV.exists()
    if not is_new:
        with DATASET_CSV.open(newline="", encoding="utf-8") as existing:
            header = next(csv.reader(existing), [])
        if "group_id" not in header:
            ensure_group_column()
            with DATASET_CSV.open(newline="", encoding="utf-8") as existing:
                header = next(csv.reader(existing), [])
    features = build_features(hands, aspect)
    with DATASET_CSV.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if is_new:
            header = ["label"] + [f"f{i}" for i in range(FEATURE_SIZE)] + ["group_id"]
            writer.writerow(header)
        row = [label] + [f"{float(v):.6f}" for v in features]
        if "group_id" in header:
            row.append(f"capture:{session_id or uuid.uuid4().hex}")
        writer.writerow(row)
    return dataset_stats().get(label, 0)


def status_payload() -> dict[str, Any]:
    samples = dataset_stats()
    return {
        "model_ready": classifier.ready,
        "labels": classifier.labels,
        "samples": samples,
        "total_samples": sum(samples.values()),
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "builtin_gestures": GESTURE_WORDS,
        "llm": composer.info(),
    }


# --------------------------------------------------------------------------- #
# WebSocket hub
# --------------------------------------------------------------------------- #
class ConnectionManager:
    def __init__(self) -> None:
        self.active: list[WebSocket] = []
        self.names: dict[WebSocket, str] = {}

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.active.append(ws)

    def disconnect(self, ws: WebSocket) -> None:
        if ws in self.active:
            self.active.remove(ws)
        self.names.pop(ws, None)

    async def broadcast(self, payload: dict[str, Any]) -> None:
        for ws in list(self.active):
            try:
                await ws.send_json(payload)
            except Exception:
                self.disconnect(ws)


manager = ConnectionManager()


async def broadcast_presence() -> None:
    await manager.broadcast(
        {
            "type": "presence",
            "online": len(manager.active),
            "names": sorted(manager.names.values()),
        }
    )


async def handle_message(ws: WebSocket, data: dict[str, Any]) -> None:
    kind = data.get("type")

    if kind == "join":
        name = (str(data.get("name") or "Guest")).strip()[:24] or "Guest"
        manager.names[ws] = name
        await broadcast_presence()

    elif kind == "chat":
        raw = str(data.get("text") or "").strip()[:1000]
        if not raw:
            return
        mode = "sign" if data.get("mode") == "sign" else "text"
        text, gloss, simple, ai = raw, None, None, None

        # Signs arrive as keywords: form a real sentence before sending it on.
        if mode == "sign" and data.get("compose"):
            gloss = raw
            result = await composer.compose(raw)
            text, ai = (result["text"] or raw)[:1000], result["provider"]
        # And the other way round: make an incoming message easier to read.
        elif mode == "text" and data.get("polish"):
            result = await composer.simplify(raw)
            simple, ai = (result["text"] or raw)[:1000], result["provider"]

        message = {
            "type": "msg",
            "id": data.get("client_id") or next(_ids),
            "sender": manager.names.get(ws, "Guest"),
            "text": text,
            "gloss": gloss,
            "simple": simple,
            "ai": ai,
            "mode": mode,
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        history.append(message)
        del history[:-MAX_HISTORY]
        await manager.broadcast(message)

    elif kind == "landmarks":
        result = classifier.predict(
            data.get("hands") or [],
            data.get("gesture"),
            read_aspect(data),
        )
        result["type"] = "prediction"
        await ws.send_json(result)

    elif kind == "identify_sequence":
        frames = data.get("frames") or []
        if not isinstance(frames, list):
            await ws.send_json({"type": "error", "message": "recorded frames must be a list"})
            return
        if len(frames) > 300:
            await ws.send_json(
                {"type": "error", "message": "Recording is too long; stop at 300 sampled frames."}
            )
            return
        result = await asyncio.to_thread(
            classifier.identify_sequence, frames, read_aspect(data)
        )
        result["type"] = "identified"
        await ws.send_json(result)

    elif kind == "collect":
        label = str(data.get("label") or "").strip()[:32]
        hands = data.get("hands") or []
        if not label or not hands:
            await ws.send_json({"type": "error", "message": "label and visible hands are required"})
            return
        count = append_sample(
            label,
            hands,
            str(data.get("session_id") or ""),
            read_aspect(data),
        )
        await ws.send_json({"type": "collect_ack", "label": label, "count": count})

    elif kind == "reload_model":
        classifier.load()
        await manager.broadcast({"type": "status", **status_payload()})

    elif kind == "ping":
        await ws.send_json({"type": "pong"})


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/api/status")
async def api_status() -> JSONResponse:
    return JSONResponse({**status_payload(), "online": len(manager.active)})


class SignPost(BaseModel):
    """A sign recognised by the SSD detector (see ``ssd/detect.py``)."""

    text: str
    sender: str = "Sign Camera"
    compose: bool = False


async def publish_sign(text: str, sender: str, compose: bool) -> dict[str, Any]:
    """Broadcast one sign message to every chat client."""
    raw = text.strip()[:1000]
    gloss, ai = None, None
    final = raw
    if compose:
        gloss = raw
        result = await composer.compose(raw)
        final, ai = (result["text"] or raw)[:1000], result["provider"]
    message = {
        "type": "msg",
        "id": next(_ids),
        "sender": sender.strip()[:24] or "Sign Camera",
        "text": final,
        "gloss": gloss,
        "simple": None,
        "ai": ai,
        "mode": "sign",
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    history.append(message)
    del history[:-MAX_HISTORY]
    await manager.broadcast(message)
    return message


@app.post("/api/sign")
async def api_sign(payload: SignPost) -> JSONResponse:
    """Let the SSD detector post a recognised sign into the chat."""
    if not payload.text.strip():
        return JSONResponse({"ok": False, "error": "empty text"}, status_code=400)
    message = await publish_sign(payload.text, payload.sender, payload.compose)
    return JSONResponse({"ok": True, "message": message})


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    await manager.connect(ws)
    await ws.send_json(
        {
            "type": "history",
            "messages": history[-MAX_HISTORY:],
            "status": status_payload(),
            "online": len(manager.active),
        }
    )
    try:
        while True:
            data = await ws.receive_json()
            if isinstance(data, dict):
                await handle_message(ws, data)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        manager.disconnect(ws)
        await broadcast_presence()

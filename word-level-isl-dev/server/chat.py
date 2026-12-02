"""File-backed chat store for the two-person ISL chat demo.

One conversation, two fixed users, newest-last ordering and an incrementing id so
clients can poll with ``?since_id=``. Kept deliberately small; the JSON file lives
under ``data/`` which is gitignored.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

USERS = ("Shiva", "Friend")
MAX_MESSAGES = 500
MAX_TEXT = 2000


class ChatError(ValueError):
    """Raised for invalid messages the client should be told about."""


class ChatStore:
    def __init__(self, path: Path):
        self._path = Path(path)
        self._lock = threading.Lock()
        self._messages: list[dict] = []
        self._next_id = 1
        self._load()

    def _load(self) -> None:
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(raw, dict):
            return
        messages = raw.get("messages")
        if not isinstance(messages, list):
            return
        self._messages = [m for m in messages if isinstance(m, dict) and isinstance(m.get("id"), int)]
        self._messages.sort(key=lambda m: m["id"])
        self._next_id = max(
            int(raw.get("next_id") or 1),
            (self._messages[-1]["id"] + 1) if self._messages else 1,
        )

    def _save(self) -> None:
        """Persist best-effort; chat still works from memory if the write fails."""
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"next_id": self._next_id, "messages": self._messages}
            tmp = self._path.with_name(self._path.name + ".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self._path)
        except OSError:
            pass

    def since(self, since_id: int) -> list[dict]:
        with self._lock:
            return [dict(m) for m in self._messages if m["id"] > since_id]

    def all(self) -> list[dict]:
        with self._lock:
            return [dict(m) for m in self._messages]

    def add(
        self,
        user: str,
        text: str,
        glosses: list[str] | None = None,
        kind: str = "text",
        source: str = "typed",
    ) -> dict:
        user = (user or "").strip()
        text = (text or "").strip()
        if user not in USERS:
            raise ChatError(f"Unknown user: {user!r}")
        if not text:
            raise ChatError("Message is empty")
        if len(text) > MAX_TEXT:
            raise ChatError("Message is too long")
        if kind not in ("text", "sign"):
            raise ChatError(f"Unknown message kind: {kind!r}")

        message = {
            "id": self._next_id,
            "user": user,
            "peer": self.peer_of(user),
            "text": text,
            "glosses": [str(g)[:64] for g in (glosses or [])][:50],
            "kind": kind,
            "source": source,
            "created_at": time.time(),
        }
        with self._lock:
            self._next_id += 1
            self._messages.append(message)
            del self._messages[:-MAX_MESSAGES]
            self._save()
        return dict(message)

    def reset(self) -> None:
        with self._lock:
            self._messages.clear()
            self._next_id = 1
            self._save()

    @staticmethod
    def peer_of(user: str) -> str:
        return "Friend" if user == "Shiva" else "Shiva"

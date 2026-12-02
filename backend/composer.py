"""Sentence formation for ISL Chat.

Signing produces telegraphic keywords ("hello friend help what"), which are
hard to read as a chat message. This module rewrites them into one natural
sentence before the message is sent, and can simplify an incoming sentence in
the other direction.

Three backends are supported and picked automatically:

* ``openai`` — any OpenAI-compatible HTTP endpoint, enabled by setting
  ``ISL_LLM_API_KEY``.
* ``ollama`` — a local Ollama server on ``127.0.0.1:11434``, no key needed.
* ``rules``  — a deterministic fallback, so the chat always works offline.

Only the standard library is used, so nothing extra has to be installed.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import urllib.error
import urllib.request

PROVIDER = (os.environ.get("ISL_LLM_PROVIDER") or "auto").strip().lower()
API_KEY = os.environ.get("ISL_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
BASE_URL = (os.environ.get("ISL_LLM_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
MODEL = os.environ.get("ISL_LLM_MODEL") or "gpt-4o-mini"
OLLAMA_URL = (os.environ.get("ISL_OLLAMA_URL") or "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = os.environ.get("ISL_OLLAMA_MODEL") or "llama3.2"
TIMEOUT = float(os.environ.get("ISL_LLM_TIMEOUT") or 30)
MAX_CHARS = 300

# Small local models drift badly without a system role, so the instruction is
# repeated there and the prompts carry a one-shot example.
SYSTEM_PROMPT = (
    "You are a translation helper for a sign-language chat. You always reply "
    "with the sentence itself — never with quotes, labels, notes or explanations."
)

COMPOSE_PROMPT = (
    "Turn these sign-language keywords into ONE short English sentence.\n"
    "Use ONLY the given words — never add new facts, places or names.\n"
    "Single letters spell a word: join adjacent letters into a word, then apply the spelling to make a natural sentence.\n"
    "Examples: W H O Y O U -> Who are you?; T H A N K Y O U -> Thank you.; I L O V E Y O U -> I love you.\n"
    "keywords: hello friend help\n"
    "sentence: Hello friend, please help me.\n"
    "keywords: H E L L O\n"
    "sentence: Hello.\n"
    "keywords: T H A N K  Y O U\n"
    "sentence: Thank you.\n"
    "keywords: {gloss}\n"
    "sentence:"
)

SIMPLIFY_PROMPT = (
    "Rewrite this message as ONE short, simple English sentence that is easy to read.\n"
    "Keep the meaning, do not add facts. Output the sentence only.\n"
    "message: Kindly be informed that the meeting has been postponed.\n"
    "sentence: The meeting is moved to a later time.\n"
    "message: {text}\n"
    "sentence:"
)

# Verdict of the last probe: {"name": ..., "model": ..., "detail": ...}
_current: dict[str, str] = {
    "name": "rules",
    "model": "",
    "detail": "rule-based polish (not probed yet)",
}


def info() -> dict[str, str]:
    """Cached backend description, safe to call from request handlers."""
    return dict(_current)


def refresh() -> dict[str, str]:
    """Pick a backend once, at startup. Ollama is probed over HTTP."""
    global _current
    if PROVIDER in ("rules", "none"):
        _current = {"name": "rules", "model": "", "detail": "rule-based polish (forced)"}
        return info()

    if PROVIDER == "openai" or (PROVIDER == "auto" and API_KEY):
        if API_KEY:
            _current = {"name": "openai", "model": MODEL, "detail": f"{MODEL} via {BASE_URL}"}
        else:
            _current = {"name": "rules", "model": "", "detail": "rule-based (ISL_LLM_API_KEY not set)"}
        return info()

    models = _ollama_models()
    if models:
        model = OLLAMA_MODEL if OLLAMA_MODEL in models else models[0]
        _current = {"name": "ollama", "model": model, "detail": f"local Ollama · {model}"}
    else:
        _current = {"name": "rules", "model": "", "detail": "rule-based (no LLM found)"}
    return info()


def _ollama_models() -> list[str]:
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=0.6) as resp:
            data = json.load(resp)
    except (urllib.error.URLError, OSError, ValueError, TimeoutError):
        return []
    return [str(m.get("name") or "") for m in data.get("models") or []]


async def compose(gloss: str) -> dict[str, str]:
    """Turn sign keywords into a sentence."""
    return await _run(COMPOSE_PROMPT.format(gloss=gloss[:400]), rules_compose(gloss))


async def simplify(text: str) -> dict[str, str]:
    """Rewrite an incoming message in simpler words for the signer."""
    return await _run(SIMPLIFY_PROMPT.format(text=text[:800]), rules_simplify(text))


async def _run(prompt: str, fallback: str) -> dict[str, str]:
    if _current["name"] == "rules":
        return {"text": fallback, "provider": "rules"}
    try:
        raw = await asyncio.wait_for(asyncio.to_thread(_call, prompt), timeout=TIMEOUT)
    except Exception:
        return {"text": fallback, "provider": f"{_current['name']} (unavailable)"}
    text = _clean(raw)
    if not text:
        return {"text": fallback, "provider": f"{_current['name']} (empty)"}
    return {"text": text, "provider": _current["name"]}


def _call(prompt: str) -> str:
    """Blocking HTTP call — always run through asyncio.to_thread."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    if _current["name"] == "ollama":
        payload = {
            "model": _current["model"],
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0.2},
        }
        request = urllib.request.Request(
            f"{OLLAMA_URL}/api/chat",
            json.dumps(payload).encode(),
            {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=TIMEOUT) as resp:
            return str((json.load(resp).get("message") or {}).get("content") or "")

    payload = {"model": _current["model"], "temperature": 0.2, "messages": messages}
    request = urllib.request.Request(
        f"{BASE_URL}/chat/completions",
        json.dumps(payload).encode(),
        {"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"},
    )
    with urllib.request.urlopen(request, timeout=TIMEOUT) as resp:
        data = json.load(resp)
    return str(data["choices"][0]["message"]["content"] or "")


# Small models often wrap a good answer in commentary. This trims that away.
_LEAD = re.compile(
    r"^\s*(?:sure|okay|ok|of course|here(?:'s| is| are)[^:.\n]*|"
    r"(?:the|this|one)\s+sentence[^:.\n]*|sentence)\s*[:\-–]\s*",
    re.IGNORECASE,
)


def _clean(text: str) -> str:
    raw = str(text).strip()
    for line in raw.splitlines():  # drop anything after the first real line
        if line.strip():
            raw = line.strip()
            break
    text = " ".join(raw.split())
    quoted = re.findall(r'"([^"]{2,})"', text)  # prefer an explicitly quoted answer
    if quoted:
        text = max(quoted, key=len)
    text = _LEAD.sub("", text)
    text = text.strip().strip('"').strip("'").strip()
    return text[:MAX_CHARS]


# ------------------------------------------------------------------ fallback
# Single gestures have an obvious phrasing; longer sequences get capitalised
# and punctuated. This is deliberately simple and never invents content.
_SINGLE = {
    "hello": "Hello!",
    "yes": "Yes, that is right.",
    "no": "No.",
    "stop": "Please stop.",
    "wait": "Please wait a moment.",
    "peace": "Peace.",
    "i love you": "I love you.",
}

_QUESTION_WORDS = {
    "what", "where", "who", "whom", "whose", "when", "why", "how", "which",
    "can", "could", "do", "does", "did", "is", "are", "am", "will", "would",
    "should", "may",
}

# Letter-spelling uses a small vocabulary so a sign stream becomes readable
# words without inventing or guessing text that was not signed.
_LETTER_PHRASES = {
    "whoyou": "Who are you?",
    "whatis": "What is it?",
    "whatyou": "What do you need?",
    "thankyou": "Thank you.",
    "iloveyou": "I love you.",
    "howareyou": "How are you?",
    "goodmorning": "Good morning.",
    "goodnight": "Good night.",
    "myname": "My name is.",
}

_SPELLING_WORDS = tuple(sorted({
    "hello", "friend", "help", "please", "thank", "thanks", "you", "your",
    "name", "what", "where", "who", "when", "why", "how", "which",
    "good", "morning", "night", "yes", "no", "stop", "wait", "peace",
    "love", "happy", "sorry", "welcome", "meet", "need", "want",
    "my", "mine", "me", "he", "she", "they", "we", "i", "is", "are",
    "can", "could", "do", "does", "did", "will", "would", "should",
    "and", "with", "for", "from", "this", "that", "here", "there",
}, key=len, reverse=True))


def _expand_letter_groups(keywords: list[str]) -> list[str]:
    """Join adjacent single letters into dictionary words and known phrases."""
    words: list[str] = []
    index = 0
    while index < len(keywords):
        if len(keywords[index]) != 1 or not keywords[index].isalpha():
            words.append(keywords[index])
            index += 1
            continue

        end = index
        compact = ""
        while end < len(keywords) and len(keywords[end]) == 1 and keywords[end].isalpha():
            compact += keywords[end].lower()
            end += 1

        if compact in _LETTER_PHRASES:
            words.extend(_LETTER_PHRASES[compact].rstrip(".!?").replace("?", "").split())
        elif compact in _SPELLING_WORDS:
            words.append(compact)
        else:
            remaining = compact
            matched: list[str] = []
            while remaining:
                match = next((word for word in _SPELLING_WORDS if remaining.startswith(word)), "")
                if match:
                    matched.append(match)
                    remaining = remaining[len(match):]
                else:
                    break
            if matched and not remaining:
                words.extend(matched)
            else:
                words.append(compact)
        index = end
    return words


def rules_compose(gloss: str) -> str:
    keywords = [w for w in re.split(r"[,\s]+", gloss.strip()) if w]
    if not keywords:
        return ""
    words = _expand_letter_groups(keywords)
    key = " ".join(words).lower()
    key_compact = "".join(words).lower()
    if key in _SINGLE:
        return _SINGLE[key]
    if key_compact in _LETTER_PHRASES:
        return _LETTER_PHRASES[key_compact]

    sentence = " ".join(words)
    sentence = sentence[0].upper() + sentence[1:]
    if not sentence.endswith((".", "!", "?")):
        needs_question = any(w.lower() in _QUESTION_WORDS for w in words)
        sentence += "?" if needs_question else "."
    return sentence


def rules_simplify(text: str) -> str:
    text = text.strip()
    if not text:
        return ""
    return re.split(r"(?<=[.!?])\s+", text)[0].strip()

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

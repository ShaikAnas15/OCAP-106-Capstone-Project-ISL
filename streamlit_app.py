"""ASGI entrypoint for the OCAP-106 ISL chat app on Streamlit Community Cloud.

Streamlit (>=1.53) auto-detects the ``app`` object below and serves it with its
Starlette/ASGI backend. The existing FastAPI app from
``word-level-isl-dev/server/app.py`` — the sign-recognition web UI, the 60-word
ONNX model and the ``/api/*`` routes — is mounted at ``/isl`` on the *same
origin and port* as Streamlit, so a browser can actually reach it. No
``127.0.0.1`` iframe is involved.

The Streamlit page itself (served at ``/``) is ``streamlit_home.py``; it links
to ``/isl/``. The app must be opened as a top-level page because browsers only
grant camera access (``getUserMedia``) to a top-level document, not to a
Streamlit component iframe.

Run locally:
    streamlit run streamlit_app.py
then open http://localhost:8501/isl/ (or use the link on the home page).
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st
from starlette.routing import Mount

# The application code lives in the word-level-isl-dev/ subdirectory.
_APP_DIR = Path(__file__).resolve().parent / "word-level-isl-dev"
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

from server.app import app as _isl_app  # noqa: E402

try:  # Streamlit >= 1.6x exposes the App class at the top level.
    App = st.App
except AttributeError:  # pragma: no cover - older experimental API
    from streamlit.starlette import App  # type: ignore[no-redef]

# Streamlit runs the UI in streamlit_home.py at "/"; the ISL web app is served
# under "/isl/" (its pages use relative URLs, so api/*, model/*, js/* all
# resolve correctly under that prefix).
app = st.App("streamlit_home.py", routes=[Mount("/isl", app=_isl_app)])

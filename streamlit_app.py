"""Streamlit entrypoint for the OCAP-106 ISL chat app.

Runs the FastAPI app (in ``word-level-isl-dev/server/app.py``) in a background
thread and embeds its web UI through Streamlit.

Run:
    streamlit run streamlit_app.py

Notes:
  * The sign recognition runs in the browser (MediaPipe + ONNX), so the camera
    must be allowed in the browser tab that opens.
  * Each browser window is one person: open .../?user=Shiva and .../?user=Friend.
  * On Streamlit Community Cloud the embedded iframe points at localhost, which
    the browser resolves to the user's machine — for true cloud hosting the API
    routes would need proxying through Streamlit (a larger change). Locally this
    runs the complete app unchanged.
"""
from __future__ import annotations

import socket
import sys
import threading
import time
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
import uvicorn

# The application code lives in the word-level-isl-dev/ subdirectory.
sys.path.insert(0, str(Path(__file__).resolve().parent / "word-level-isl-dev"))

from server.app import app as fastapi_app  # noqa: E402


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@st.cache_resource
def _start_server() -> int:
    port = _free_port()
    config = uvicorn.Config(
        fastapi_app,
        host="127.0.0.1",
        port=port,
        log_level="warning",
    )
    server = uvicorn.Server(config)
    threading.Thread(target=server.run, daemon=True).start()
    # Give uvicorn a moment to bind before the iframe tries to load.
    time.sleep(1.5)
    return port


st.set_page_config(page_title="ISL Chat", page_icon="✋", layout="wide")
port = _start_server()

st.title("ISL Chat — Shiva ↔ Friend")
st.caption(
    "Sign on the left, chat on the right. Open a second window as the other "
    "person: add ?user=Shiva or ?user=Friend to the address bar."
)

components.iframe(f"http://127.0.0.1:{port}/", height=880, scrolling=True)

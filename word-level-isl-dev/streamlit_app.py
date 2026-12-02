"""Streamlit wrapper for the OCAP-106 ISL chat app.

Runs the existing FastAPI app (server/app.py) in a background thread and
embeds its web UI through Streamlit. No existing project files are modified.

Run:
    streamlit run streamlit_app.py

Notes:
  * Locally the full app (camera recognition + chat) works inside the iframe.
  * The sign recognition itself runs in the browser (MediaPipe + ONNX), so the
    camera must be allowed in the browser tab that opens.
  * Each browser window is one person: open .../?user=Shiva and .../?user=Friend.
  * On Streamlit Community Cloud the embedded iframe points at localhost, which
    the browser resolves to the user's machine — for true cloud hosting the API
    routes would need proxying through Streamlit (a larger change). Locally this
    runs the complete app unchanged.
"""
from __future__ import annotations

import socket
import threading
import time

import streamlit as st
import streamlit.components.v1 as components
import uvicorn

from server.app import app as fastapi_app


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

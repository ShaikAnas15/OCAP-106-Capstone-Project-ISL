"""Streamlit home page for the ISL app.

The real application (camera recognition, translation and the two-person chat)
is served by the mounted FastAPI app at ``/isl/``. It is opened as its own
top-level page rather than embedded, because browsers only allow camera access
in a top-level document — not inside a Streamlit component iframe.
"""
import streamlit as st

st.set_page_config(page_title="ISL Chat — Shiva ↔ Friend", page_icon="✋", layout="centered")

st.title("ISL Chat — Shiva ↔ Friend")
st.write(
    "Recognise Indian Sign Language from your camera, translate it to English, "
    "and chat. Hand tracking and the sign model run entirely in your browser."
)

st.link_button("Open the ISL app  →", "/isl/", use_container_width=True)

st.caption(
    "Two people, two windows: open the app, then use **Open the other window**, "
    "or append `?user=Friend` (or `?user=Shiva`) to the app URL."
)

with st.expander("Why does it open in a new page?"):
    st.markdown(
        "- Browsers only grant camera access to a top-level page, so the app is "
        "opened directly rather than embedded in an iframe.\n"
        "- Allow camera access when the browser asks, then press **Turn on camera**.\n"
        "- Everything after that — the 60-word sign model, translation and chat — "
        "is served from `/isl/` on this same site."
    )

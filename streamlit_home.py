"""Streamlit home page for the ISL app.

The real application (camera recognition, translation and the two-person chat)
is served by the mounted FastAPI app at ``/isl/``. It is opened as its own
top-level page rather than embedded, because browsers only allow camera access
in a top-level document — not inside a Streamlit component iframe.

On Streamlit Community Cloud every path is wrapped in Cloud's own frame page, so
``/isl/`` shows a spinner inside an iframe. The app itself is reachable directly
at ``/~/+/isl/``, which loads quickly and can use the camera, so the links below
point there when the page is served from ``*.streamlit.app``.
"""
import streamlit as st

USERS = ("Shiva", "Anas")


def app_base() -> str:
    """Absolute URL of the ISL app for this host (direct, skipping Cloud's wrapper)."""
    try:
        headers = st.context.headers
        host = headers.get("host", "") or headers.get("Host", "")
    except AttributeError:  # very old Streamlit
        host = ""
    if host.endswith(".streamlit.app"):
        return f"https://{host}/~/+/isl/"
    if host:
        scheme = "https" if headers.get("x-forwarded-proto", "") == "https" else "http"
        return f"{scheme}://{host}/isl/"
    return "/isl/"


st.set_page_config(page_title="ISL Chat — Shiva ↔ Anas", page_icon="✋", layout="centered")

st.title("ISL Chat — Shiva ↔ Anas")
st.write(
    "Sign in Indian Sign Language, type, or speak — the other person sees the message "
    "and hears it read aloud. Hand tracking and the sign model run entirely in your browser."
)

base = app_base()
cols = st.columns(len(USERS))
for col, user in zip(cols, USERS):
    with col:
        st.link_button(f"Open as {user}  →", f"{base}?user={user}", use_container_width=True)

st.caption("Each person opens their own link, on their own device or in a separate window. Bookmark it:")
for user in USERS:
    st.code(f"{base}?user={user}", language=None)

with st.expander("How to use it"):
    st.markdown(
        "- **Sign:** press **Turn on camera** (allow camera access) and sign. Recognised "
        "sentences are sent automatically and read aloud in the other person's window.\n"
        "- **Fingerspell:** choose **Fingerspell A–Z** to spell any word letter by letter.\n"
        "- **Speak:** press 🎤 next to the message box and talk (Chrome or Edge).\n"
        "- **Type:** write in the message box and press **Send**.\n"
        "- Turn on **Play incoming messages aloud** to hear the other person's messages."
    )

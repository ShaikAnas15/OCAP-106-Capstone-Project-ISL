/* Two-person ISL chat panel.
   Talks to the file-backed chat API in server/chat.py:
     GET  api/chat/messages?since_id=   -> {users, messages}
     POST api/chat/messages             -> {user, text, glosses, kind, source}
     POST api/chat/reset
   Recognised sentences arrive through the "isl:sentence" event that app.js
   dispatches once a translation finishes. */

const $ = (id) => document.getElementById(id);
const POLL_MS = 1500;
const IDENTITY_KEY = "isl-chat-identity";
const AUTOPLAY_KEY = "isl-chat-autoplay";
const AUTOSEND_KEY = "isl-chat-autosend";

const el = {
  messages: $("chat-messages"),
  status: $("chat-status"),
  error: $("chat-error"),
  identityButtons: [...document.querySelectorAll("#chat-identity [data-user]")],
  autoplay: $("chat-autoplay"),
  autosend: $("chat-autosend"),
  clear: $("chat-clear"),
  record: $("chat-record"),
  captured: $("chat-captured"),
  sendSign: $("chat-send-sign"),
  composer: $("chat-composer"),
  input: $("chat-input"),
  openPeer: $("chat-open-peer"),
  camera: $("btn-camera"),
  video: $("video"),
};

const USERS = ["Shiva", "Anas"];

// Each window is one person: the ?user= param wins, else this window's last
// choice (sessionStorage, so it is not shared with other windows), else Shiva.
function initialUser() {
  const fromUrl = new URLSearchParams(location.search).get("user");
  if (USERS.includes(fromUrl)) return fromUrl;
  try {
    const saved = sessionStorage.getItem(IDENTITY_KEY);
    if (USERS.includes(saved)) return saved;
  } catch {
    /* ignore */
  }
  return "Shiva";
}

let me = initialUser();
let lastId = 0;
let staged = null; // {text, glosses} waiting to be sent as a sign message
let autoPlay = localStorage.getItem(AUTOPLAY_KEY) !== "0"; // speak incoming messages by default
let autoSend = localStorage.getItem(AUTOSEND_KEY) !== "0"; // default on

// ---------- helpers ----------
const timeOf = (seconds) =>
  new Date((seconds || 0) * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });

function glossList(value) {
  if (Array.isArray(value)) return value.map(String);
  if (typeof value === "string") return value.split(/\s+/).filter(Boolean);
  return [];
}

function setError(message) {
  el.error.hidden = !message;
  el.error.textContent = message || "";
}

function setStatus(message) {
  el.status.textContent = message;
}

// ---------- speech ----------
let voice = null;

function pickVoice() {
  const voices = window.speechSynthesis ? window.speechSynthesis.getVoices() : [];
  voice =
    voices.find((v) => /en[-_]IN/i.test(v.lang)) ||
    voices.find((v) => /en[-_]GB/i.test(v.lang)) ||
    voices.find((v) => /^en/i.test(v.lang)) ||
    null;
}

if (window.speechSynthesis) {
  pickVoice();
  window.speechSynthesis.onvoiceschanged = pickVoice;
}

function speak(text, interrupt = true) {
  if (!window.speechSynthesis || !text) return;
  // Manual replays cut off whatever is speaking; auto-play queues so every
  // message is heard in turn instead of overwriting the previous one.
  if (interrupt) window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(text);
  if (voice) utterance.voice = voice;
  utterance.rate = 1;
  window.speechSynthesis.speak(utterance);
}

// ---------- rendering ----------
function bubble(message) {
  const own = message.user === me;
  const wrap = document.createElement("div");
  wrap.className = `chat-msg ${own ? "own" : "theirs"}`;
  wrap.dataset.id = String(message.id);

  const meta = document.createElement("div");
  meta.className = "chat-meta";
  const who = document.createElement("span");
  who.className = "chat-who";
  who.textContent = own ? "You" : message.user;
  const when = document.createElement("span");
  when.className = "num";
  when.textContent = timeOf(message.created_at);
  meta.append(who, when);

  const box = document.createElement("div");
  box.className = "chat-bubble";
  if (message.kind === "sign" || message.source === "voice") {
    const tag = document.createElement("span");
    tag.className = "chat-tag";
    tag.textContent = message.kind === "sign" ? "signed" : "spoken";
    box.append(tag);
  }
  const text = document.createElement("span");
  text.className = "chat-text";
  text.textContent = message.text;
  box.append(text);
  const glosses = glossList(message.glosses);
  if (glosses.length) {
    const line = document.createElement("span");
    line.className = "chat-glosses";
    line.textContent = glosses.join(" ");
    box.append(line);
  }

  const play = document.createElement("button");
  play.type = "button";
  play.className = "chat-play";
  play.textContent = "▶ Play";
  play.addEventListener("click", () => speak(message.text));

  wrap.append(meta, box, play);
  return wrap;
}

function isNearBottom() {
  return el.messages.scrollHeight - el.messages.scrollTop - el.messages.clientHeight < 60;
}

function appendMessage(message, speakNew) {
  const stick = isNearBottom();
  el.messages.append(bubble(message));
  if (stick) el.messages.scrollTop = el.messages.scrollHeight;
  if (message.id > lastId) lastId = message.id;
  if (speakNew && autoPlay && message.user !== me) speak(message.text, false);
}

// ---------- api ----------
async function poll({ speakNew = true } = {}) {
  try {
    const res = await fetch(`api/chat/messages?since_id=${lastId}`);
    if (!res.ok) throw new Error(`server returned ${res.status}`);
    const data = await res.json();
    for (const message of data.messages || []) {
      if (message.id <= lastId) continue;
      appendMessage(message, speakNew);
    }
    setStatus(`${(data.users || USERS).join(" ↔ ")} · this window is ${me}`);
  } catch {
    setStatus("Chat server not reachable — retrying…");
  } finally {
    syncRecordLabel();
  }
}

async function send(payload) {
  setError("");
  try {
    const res = await fetch("api/chat/messages", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const detail = await res.json().catch(() => ({}));
      throw new Error(detail.detail || `server returned ${res.status}`);
    }
    appendMessage(await res.json(), false);
    return true;
  } catch (err) {
    setError(`Could not send: ${err.message}`);
    return false;
  }
}

// ---------- staged sign ----------
function stageSign(text, glosses) {
  staged = { text, glosses: glossList(glosses) };
  el.captured.textContent = text;
  el.sendSign.disabled = false;
  if (autoSend) sendStaged();
}

async function sendStaged() {
  if (!staged) return;
  const payload = { user: me, text: staged.text, glosses: staged.glosses, kind: "sign", source: "sign" };
  if (await send(payload)) {
    staged = null;
    el.captured.textContent = "Sent. Sign again to send another message.";
    el.sendSign.disabled = true;
  }
}

// ---------- record / camera ----------
function syncRecordLabel() {
  const live = Boolean(el.video && el.video.srcObject);
  el.record.textContent = live ? "Stop recording" : "Record a sign";
  el.record.classList.toggle("recording", live);
}

el.record.addEventListener("click", () => {
  if (el.camera && !el.camera.disabled) el.camera.click();
});

// ---------- identity ----------
function applyIdentity() {
  for (const button of el.identityButtons) {
    const active = button.dataset.user === me;
    button.classList.toggle("is-active", active);
    button.setAttribute("aria-pressed", String(active));
  }
  try {
    sessionStorage.setItem(IDENTITY_KEY, me); // kept per window, not across windows
  } catch {
    /* ignore */
  }
  const url = new URL(location.href);
  url.searchParams.set("user", me);
  history.replaceState(null, "", url);
  el.openPeer.textContent = `Open ${me === "Shiva" ? "Anas’s" : "Shiva’s"} window`;
}

for (const button of el.identityButtons) {
  button.addEventListener("click", async () => {
    me = button.dataset.user;
    applyIdentity();
    setError("");
    // Reload the whole conversation so own/theirs sides flip for the new user.
    lastId = 0;
    el.messages.replaceChildren();
    await poll({ speakNew: false });
  });
}

// ---------- toolbar ----------
el.autoplay.checked = autoPlay;
el.autoplay.addEventListener("change", () => {
  autoPlay = el.autoplay.checked;
  localStorage.setItem(AUTOPLAY_KEY, autoPlay ? "1" : "0");
});

el.autosend.checked = autoSend;
el.autosend.addEventListener("change", () => {
  autoSend = el.autosend.checked;
  localStorage.setItem(AUTOSEND_KEY, autoSend ? "1" : "0");
});

el.openPeer.addEventListener("click", () => {
  const other = me === "Shiva" ? "Anas" : "Shiva";
  window.open(`${location.pathname}?user=${other}`, "_blank");
});

el.clear.addEventListener("click", async () => {
  try {
    await fetch("api/chat/reset", { method: "POST" });
    el.messages.replaceChildren();
    lastId = 0;
    staged = null;
    el.sendSign.disabled = true;
    el.captured.textContent = "Conversation cleared.";
  } catch (err) {
    setError(`Could not clear: ${err.message}`);
  }
});

el.sendSign.addEventListener("click", sendStaged);

let inputSource = "typed"; // "voice" when the text came from the microphone

el.composer.addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = el.input.value.trim();
  if (!text) return;
  if (await send({ user: me, text, kind: "text", source: inputSource })) {
    el.input.value = "";
    inputSource = "typed";
    el.input.focus();
  }
});
el.input.addEventListener("input", () => (inputSource = "typed"));

// ---------- speak a message (speech to text) ----------
// The hearing person can talk instead of typing; the other window shows the text
// and reads it aloud. Uses the browser's speech recognition (Chrome and Edge).
const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
const mic = $("chat-mic");
if (Recognition && mic) {
  const recognition = new Recognition();
  recognition.lang = "en-IN";
  recognition.interimResults = true;
  recognition.continuous = false;
  let listening = false;
  let finalText = "";

  const setListening = (on) => {
    listening = on;
    mic.setAttribute("aria-pressed", String(on));
    mic.title = on ? "Listening… click to stop" : "Speak a message";
    el.input.placeholder = on ? "Listening…" : "Type a message…";
  };

  recognition.addEventListener("result", (event) => {
    let interim = "";
    for (let i = event.resultIndex; i < event.results.length; i++) {
      const part = event.results[i][0].transcript;
      if (event.results[i].isFinal) finalText += part;
      else interim += part;
    }
    el.input.value = (finalText + interim).trim();
    inputSource = "voice";
  });
  recognition.addEventListener("end", () => {
    setListening(false);
    if (finalText.trim()) el.composer.requestSubmit(); // send what was said
  });
  recognition.addEventListener("error", (event) => {
    setListening(false);
    if (event.error === "not-allowed" || event.error === "service-not-allowed") {
      setError("Microphone access was blocked. Allow it in the browser's site settings.");
    } else if (event.error !== "no-speech" && event.error !== "aborted") {
      setError(`Speech recognition failed: ${event.error}`);
    }
  });

  mic.hidden = false;
  mic.addEventListener("click", () => {
    if (listening) {
      recognition.stop();
      return;
    }
    setError("");
    finalText = "";
    el.input.value = "";
    window.speechSynthesis?.cancel(); // don't transcribe our own read-aloud
    try {
      recognition.start();
      setListening(true);
    } catch {
      /* already started */
    }
  });
}

// Recognised sentences from app.js: {sentence, glosses, labels, source}
document.addEventListener("isl:sentence", (event) => {
  const detail = event.detail || {};
  if (!detail.sentence) return;
  const glosses = glossList(detail.glosses).length
    ? detail.glosses
    : (detail.labels || []).map((label) => String(label).trim().toUpperCase().split(/\s+/).join("-"));
  stageSign(detail.sentence, glosses);
});

// ---------- boot ----------
applyIdentity();
syncRecordLabel();
poll({ speakNew: false });
setInterval(poll, POLL_MS);

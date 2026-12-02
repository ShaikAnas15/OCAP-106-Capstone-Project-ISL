// ISL Chat frontend
// Browser captures the webcam, MediaPipe extracts hand landmarks, the Python
// backend classifies them into Indian Sign Language labels which are turned
// into chat messages (readable as text + playable as audio).

import {
  FilesetResolver,
  GestureRecognizer,
  HandLandmarker,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const MP_WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
// Pretrained gesture recognizer: 8 signs, usable with zero training.
const MP_GESTURE_MODEL =
  "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task";
// Landmark-only fallback, used if the gesture model cannot load.
const MP_MODEL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

// Landmark throttling / smoothing
const SEND_INTERVAL_MS = 70;   // landmarks -> server
const COLLECT_INTERVAL_MS = 130;
const RECORD_SAMPLE_MS = 120;
const MAX_RECORD_FRAMES = 300;
const LIVE_HISTORY_SIZE = 5;
const LIVE_MIN_VOTES = 3;

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

const $ = (id) => document.getElementById(id);
const ui = {
  log: $("log"),
  namePill: $("namePill"),
  connPill: $("connPill"),
  peerPill: $("peerPill"),
  modelPill: $("modelPill"),
  aiPill: $("aiPill"),
  trainToggle: $("trainToggle"),
  trainPanel: $("trainPanel"),
  labelInput: $("labelInput"),
  countInput: $("countInput"),
  captureBtn: $("captureBtn"),
  reloadBtn: $("reloadBtn"),
  trainStatus: $("trainStatus"),
  datasetStats: $("datasetStats"),
  cameraDock: $("cameraDock"),
  recordBtn: $("recordBtn"),
  video: $("video"),
  overlay: $("overlay"),
  recBadge: $("recBadge"),
  predLabel: $("predLabel"),
  predConf: $("predConf"),
  predBar: $("predBar"),
  predTop: $("predTop"),
  signChips: $("signChips"),
  dockHint: $("dockHint"),
  cameraBtn: $("cameraBtn"),
  micBtn: $("micBtn"),
  textInput: $("textInput"),
  sendBtn: $("sendBtn"),
  autoSpeak: $("autoSpeak"),
  aiPolish: $("aiPolish"),
  nameModal: $("nameModal"),
  nameInput: $("nameInput"),
  nameSave: $("nameSave"),
  nameCancel: $("nameCancel"),
};

// Storage can be blocked inside sandboxed previews, so never let it break the app.
const store = {
  get(key) {
    try {
      return sessionStorage.getItem(key);
    } catch {
      return null;
    }
  },
  set(key, value) {
    try {
      sessionStorage.setItem(key, value);
    } catch {
      /* storage unavailable — identity simply won't persist */
    }
  },
};

const state = {
  ws: null,
  wsOpen: false,
  reconnectTimer: null,
  name: "",
  nameRequired: false,
  recognizer: null,
  useGestureRecognizer: false,
  landmarkerReady: false,
  stream: null,
  cameraOn: false,
  cameraStarting: false,
  recording: false,
  identifying: false,
  recordedFrames: [],
  collecting: null, // { label, remaining, total }
  signBuffer: [],
  livePredictions: [],
  lastSendAt: 0,
  lastCollectAt: 0,
  lastRecordAt: 0,
  lastVideoTime: -1,
  status: { model_ready: false, labels: [], samples: {}, total_samples: 0 },
};

// --------------------------------------------------------------------- misc
function announce(text) {
  clearEmptyState();
  const wrap = document.createElement("div");
  wrap.className = "sys-msg";
  wrap.textContent = text;
  ui.log.appendChild(wrap);
  scrollLog();
}

function scrollLog() {
  ui.log.scrollTop = ui.log.scrollHeight;
}

function clearEmptyState() {
  const empty = ui.log.querySelector(".empty-state");
  if (empty) empty.remove();
}

function renderEmptyState() {
  if (ui.log.querySelector(".msg") || ui.log.querySelector(".sys-msg")) return;
  const div = document.createElement("div");
  div.className = "empty-state";
  div.innerHTML = `<p><strong>Sign to talk, or just type.</strong></p>
    <p>Open this page in two windows / two devices on the same network, then:
    open the camera, click <em>Start recording</em>, sign, then click
    <em>Stop &amp; identify</em>. Recognised letters are formed into text and
    spoken aloud. Every message also has a play button.</p>
    <p>The <em>built-in gestures</em> (thumbs up = yes, open palm = hello, and
    more) work out of the box. To add your own signs, use <em>Train model</em>
    to record samples and run <code>python training/train.py</code>.</p>`;
  ui.log.appendChild(div);
}

// ------------------------------------------------------------------ websocket
function connect() {
  if (location.protocol === "file:") {
    ui.connPill.textContent = "open via http://127.0.0.1:8000";
    ui.connPill.dataset.state = "off";
    ui.connPill.title = "This page must be served by the Python backend, not opened from disk.";
    announce(
      "This file was opened directly from disk — the chat cannot connect. " +
        "Start the server and open http://127.0.0.1:8000 instead."
    );
    return;
  }
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const url = `${proto}://${location.host}/ws`;
  ui.connPill.title = `WebSocket: ${url}`;
  const ws = new WebSocket(url);
  state.ws = ws;

  ws.addEventListener("open", () => {
    state.wsOpen = true;
    setConn(true);
    ws.send(JSON.stringify({ type: "join", name: state.name }));
  });

  ws.addEventListener("message", (event) => {
    let data;
    try {
      data = JSON.parse(event.data);
    } catch {
      return;
    }
    handleServerMessage(data);
  });

  ws.addEventListener("close", () => {
    state.wsOpen = false;
    setConn(false);
    clearTimeout(state.reconnectTimer);
    state.reconnectTimer = setTimeout(connect, 1500);
  });

  ws.addEventListener("error", () => ws.close());
}

function send(payload) {
  if (!state.wsOpen || !state.ws) return false;
  state.ws.send(JSON.stringify(payload));
  return true;
}

function handleServerMessage(data) {
  switch (data.type) {
    case "history":
      updateStatus({ ...data.status, online: data.online });
      data.messages.forEach(renderMessage);
      renderEmptyState();
      break;
    case "msg":
      renderMessage(data);
      if (data.sender !== state.name && ui.autoSpeak.checked) speak(data.text);
      else if (data.sender === state.name && data.mode === "sign") speak(data.text);
      break;
    case "presence":
      ui.peerPill.textContent = `online: ${data.online}`;
      ui.peerPill.title = (data.names || []).join(", ");
      break;
    case "prediction":
      onPrediction(data);
      break;
    case "identified":
      onIdentified(data);
      break;
    case "collect_ack":
      onCollectAck(data);
      break;
    case "status":
      updateStatus(data);
      break;
    case "error":
      if (state.identifying) {
        state.identifying = false;
        ui.recordBtn.textContent = "Start recording";
        ui.recordBtn.disabled = !state.cameraOn;
        setHint(data.message || "Could not identify this recording.", true);
      } else {
        ui.trainStatus.textContent = data.message;
      }
      break;
  }
}

// --------------------------------------------------------------------- status
function setConn(open) {
  ui.connPill.textContent = open ? "connected" : "reconnecting…";
  ui.connPill.dataset.state = open ? "on" : "off";
}

function updateStatus(status) {
  state.status = { ...state.status, ...status };
  if (typeof status.online === "number") ui.peerPill.textContent = `online: ${status.online}`;

  const { model_ready, labels, total_samples } = state.status;
  ui.modelPill.textContent = model_ready
    ? `model: ${labels.length} signs`
    : "model: none";
  ui.modelPill.dataset.state = model_ready ? "on" : "off";

  const llm = state.status.llm || {};
  if (llm.name) {
    ui.aiPill.textContent = `ai: ${llm.name}`;
    ui.aiPill.title = llm.detail || "Sentence formation backend";
    ui.aiPill.dataset.state = llm.name === "rules" ? "off" : "on";
  }

  if (!model_ready && ui.cameraDock.classList.contains("hidden")) {
    setHint("No trained model yet — the built-in gestures still work; record samples in “Train model” to add your own signs.");
  }

  const samples = state.status.samples || {};
  const entries = Object.entries(samples).sort((a, b) => a[0].localeCompare(b[0]));
  ui.datasetStats.innerHTML = "";
  const total = document.createElement("span");
  total.textContent = `total: ${total_samples || 0}`;
  ui.datasetStats.appendChild(total);
  entries.forEach(([label, count]) => {
    const chip = document.createElement("span");
    chip.textContent = `${label}: ${count}`;
    ui.datasetStats.appendChild(chip);
  });
}

// ----------------------------------------------------------------- messages
function newId() {
  return crypto.randomUUID
    ? crypto.randomUUID()
    : `${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

function subLine(text) {
  const div = document.createElement("div");
  div.className = "sub";
  div.textContent = text;
  return div;
}

// Messages carry a client id, so an optimistic (pending) bubble is replaced by
// the server's copy instead of being duplicated.
function renderMessage(msg, pending = false) {
  clearEmptyState();
  const id = msg.id != null ? String(msg.id) : "";
  if (id) {
    for (const node of ui.log.querySelectorAll(".msg[data-id]")) {
      if (node.dataset.id === id) node.remove();
    }
  }

  const mine = msg.sender === state.name;
  const wrap = document.createElement("div");
  wrap.className = `msg${mine ? " mine" : ""}${pending ? " pending" : ""}`;
  if (id) wrap.dataset.id = id;

  const time = new Date(msg.ts || Date.now());
  const meta = document.createElement("div");
  meta.className = "msg-meta";
  meta.textContent = pending
    ? `${mine ? "You" : msg.sender} · sending…`
    : `${mine ? "You" : msg.sender} · ${time.toLocaleTimeString([], {
        hour: "2-digit",
        minute: "2-digit",
      })}`;

  const row = document.createElement("div");
  row.className = "bubble-row";

  const bubble = document.createElement("div");
  bubble.className = `bubble${msg.mode === "sign" ? " sign" : ""}`;
  bubble.textContent = msg.text;
  if (msg.mode === "sign") {
    const tag = document.createElement("span");
    tag.className = "sign-tag";
    tag.textContent = "sign";
    bubble.appendChild(tag);
  }
  if (msg.gloss && msg.gloss !== msg.text) {
    bubble.appendChild(subLine(`signs: ${msg.gloss}${msg.ai ? ` · ${msg.ai}` : ""}`));
  }
  if (msg.simple && msg.simple !== msg.text) {
    bubble.appendChild(subLine(`simpler: ${msg.simple}`));
  }

  const play = document.createElement("button");
  play.className = "play-btn";
  play.type = "button";
  play.title = "Play audio";
  play.setAttribute("aria-label", "Play audio");
  play.disabled = pending;
  play.innerHTML =
    '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M11 5 6 9H3v6h3l5 4V5Zm3.5 3.1a1 1 0 0 0-1.4 1.42 3.5 3.5 0 0 1 0 4.96 1 1 0 1 0 1.4 1.42 5.5 5.5 0 0 0 0-7.8Zm2.83-2.83a1 1 0 0 0-1.42 1.41 7.5 7.5 0 0 1 0 10.64 1 1 0 0 0 1.42 1.41 9.5 9.5 0 0 0 0-13.46Z"/></svg>';
  play.addEventListener("click", () => speak(msg.text, play));

  row.append(bubble, play);
  wrap.append(meta, row);
  ui.log.appendChild(wrap);
  scrollLog();
}

// ----------------------------------------------------------------- speech out
let voices = [];
function loadVoices() {
  voices = window.speechSynthesis ? window.speechSynthesis.getVoices() : [];
}
if ("speechSynthesis" in window) {
  loadVoices();
  window.speechSynthesis.onvoiceschanged = loadVoices;
}

function pickVoice() {
  return (
    voices.find((v) => /en-IN/i.test(v.lang)) ||
    voices.find((v) => /^en/i.test(v.lang)) ||
    null
  );
}

function speak(text, button) {
  if (!("speechSynthesis" in window) || !text) return;
  window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(text);
  const voice = pickVoice();
  if (voice) utterance.voice = voice;
  utterance.lang = voice?.lang || "en-IN";
  utterance.rate = 0.98;
  if (button) {
    button.classList.add("playing");
    utterance.onend = () => button.classList.remove("playing");
    utterance.onerror = () => button.classList.remove("playing");
  }
  window.speechSynthesis.speak(utterance);
}

// ------------------------------------------------------------------ speech in
let recognition = null;
let dictating = false;

function initRecognition() {
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SR) return null;
  const rec = new SR();
  rec.lang = "en-IN";
  rec.interimResults = true;
  rec.continuous = false;
  rec.onresult = (event) => {
    let text = "";
    for (const result of event.results) text += result[0].transcript;
    ui.textInput.value = text.trim();
  };
  rec.onend = () => {
    dictating = false;
    ui.micBtn.classList.remove("active-mic");
  };
  rec.onerror = () => {
    dictating = false;
    ui.micBtn.classList.remove("active-mic");
  };
  return rec;
}

// -------------------------------------------------------------------- camera
async function initRecognizer() {
  if (state.landmarkerReady) return;
  setHint("Loading hand tracking model…");
  const fileset = await FilesetResolver.forVisionTasks(MP_WASM);

  // Preferred model: the pretrained gesture recognizer labels signs with no
  // training at all. It fails on some GPUs, so every step has a fallback and
  // the last resort is landmark-only tracking.
  const gestureOptions = {
    baseOptions: { modelAssetPath: MP_GESTURE_MODEL, delegate: "GPU" },
    runningMode: "VIDEO",
    numHands: 2,
  };
  for (const delegate of ["GPU", "CPU"]) {
    gestureOptions.baseOptions.delegate = delegate;
    try {
      state.recognizer = await GestureRecognizer.createFromOptions(fileset, gestureOptions);
      state.useGestureRecognizer = true;
      state.landmarkerReady = true;
      return;
    } catch {
      /* try the next delegate */
    }
  }

  const options = {
    baseOptions: { modelAssetPath: MP_MODEL, delegate: "GPU" },
    runningMode: "VIDEO",
    numHands: 2,
  };
  try {
    state.recognizer = await HandLandmarker.createFromOptions(fileset, options);
  } catch {
    // Some machines cannot use the GPU delegate — fall back to CPU.
    options.baseOptions.delegate = "CPU";
    state.recognizer = await HandLandmarker.createFromOptions(fileset, options);
  }
  state.useGestureRecognizer = false;
  state.landmarkerReady = true;
}

function showDock() {
  ui.cameraDock.classList.remove("hidden");
}

// All camera/model feedback has to land somewhere visible: the dock is opened
// before the camera starts, otherwise a failure would look like a dead button.
function setHint(text, warn = false) {
  ui.dockHint.textContent = text;
  ui.dockHint.classList.toggle("warn", warn);
}

// getUserMedia can stay pending forever when a permission prompt is never
// answered (embedded previews are the usual culprit), so every request races a
// timeout and the UI always gets an answer instead of hanging on "Starting…".
function withTimeout(promise, ms, reason) {
  let timer;
  const timeout = new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error(reason)), ms);
  });
  return Promise.race([promise, timeout]).finally(() => clearTimeout(timer));
}

async function requestCameraStream() {
  const attempts = [
    { video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" }, audio: false },
    { video: true, audio: false },
  ];
  let lastError;
  for (const constraints of attempts) {
    try {
      return await withTimeout(
        navigator.mediaDevices.getUserMedia(constraints),
        20000,
        "TimeoutError"
      );
    } catch (err) {
      lastError = err;
      // A denied permission will not succeed on a second attempt.
      if (err?.name === "NotAllowedError" || err?.name === "SecurityError") break;
    }
  }
  throw lastError || new Error("NotFoundError");
}

function cameraErrorMessage(err) {
  const name = err?.name || "Error";
  const embedded = window.self !== window.top;
  if (name === "NotAllowedError" || name === "SecurityError") {
    return embedded
      ? "Camera is blocked in this embedded preview. Open http://127.0.0.1:8000 directly in Chrome or Edge, allow Camera, then try again."
      : "Camera permission was denied. Click the padlock in the address bar, allow Camera, then reload the page.";
  }
  if (name === "NotFoundError" || name === "OverconstrainedError") {
    return "No usable camera was found. Connect a webcam and try again.";
  }
  if (name === "NotReadableError") {
    return "The camera is in use by another app. Close Zoom/Teams/Camera and try again.";
  }
  if (name === "TimeoutError") {
    return embedded
      ? "The camera request never completed — this preview is blocking it. Open http://127.0.0.1:8000 directly in Chrome or Edge."
      : "Camera request timed out. Close other apps using the camera, then try again.";
  }
  return `Camera unavailable (${name}) — allow camera access, then try again.`;
}

async function startCamera() {
  if (state.cameraOn) return;
  showDock();

  if (!window.isSecureContext) {
    setHint("The camera needs a secure context — open http://127.0.0.1:8000 or use HTTPS.", true);
    return;
  }
  if (!navigator.mediaDevices?.getUserMedia) {
    setHint(
      "This browser or embedded preview blocks camera access — open http://127.0.0.1:8000 in Chrome or Edge.",
      true
    );
    return;
  }

  // A restricted preview frame can hide every device from enumerateDevices even
  // when a camera exists, so this is a hint only — getUserMedia has the final say.
  let sawVideoInput = true;
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    sawVideoInput = devices.some((d) => d.kind === "videoinput");
  } catch {
    /* enumerateDevices can be blocked; the request below still gets a chance. */
  }

  try {
    state.stream = await requestCameraStream();
  } catch (err) {
    if (!sawVideoInput && err?.name === "NotFoundError") {
      setHint("No camera was found on this device. Connect a webcam and try again.", true);
    } else {
      setHint(cameraErrorMessage(err), true);
    }
    return;
  }

  ui.video.srcObject = state.stream;
  try {
    await ui.video.play();
  } catch {
    // Autoplay policies can reject the first attempt; retry muted before giving up.
    try {
      ui.video.muted = true;
      await ui.video.play();
    } catch {
      state.stream.getTracks().forEach((t) => t.stop());
      state.stream = null;
      ui.video.srcObject = null;
      setHint("Camera started but the preview could not play. Click the camera button again.", true);
      return;
    }
  }
  ui.overlay.width = ui.video.videoWidth || 640;
  ui.overlay.height = ui.video.videoHeight || 480;
  state.cameraOn = true;
  requestAnimationFrame(detectLoop);
}

function stopCamera() {
  state.stream?.getTracks().forEach((t) => t.stop());
  state.stream = null;
  state.cameraOn = false;
  ui.cameraDock.classList.add("hidden");
}

function detectLoop() {
  if (!state.cameraOn) return;
  if (state.landmarkerReady && ui.video.readyState >= 2) {
    const now = performance.now();
    if (ui.video.currentTime !== state.lastVideoTime) {
      state.lastVideoTime = ui.video.currentTime;
      const result = state.useGestureRecognizer
        ? state.recognizer.recognizeForVideo(ui.video, now)
        : state.recognizer.detectForVideo(ui.video, now);
      handleDetection(result, now);
    }
  }
  requestAnimationFrame(detectLoop);
}

// MediaPipe's pretrained gesture verdict for this frame, if any.
function topGesture(result) {
  let best = null;
  for (const categories of result?.gestures ?? []) {
    const cat = categories?.[0];
    if (!cat) continue;
    const label = cat.categoryName || cat.displayName || "";
    const score = cat.score ?? 0;
    if (!label || label === "None" || label === "Unknown") continue;
    if (!best || score > best.score) best = { label, score };
  }
  return best;
}

// MediaPipe normalises x by frame width and y by frame height, which squashes
// the hand on a non-square frame. The model was trained in pixel proportions,
// so the frame's width/height travels with every landmark message and the
// backend undoes the squash before classifying.
function frameAspect() {
  const w = ui.video.videoWidth;
  const h = ui.video.videoHeight;
  return w && h ? w / h : 4 / 3;
}

function toHands(result) {
  const landmarks = result?.landmarks ?? result?.handLandmarks ?? [];
  const handedness = result?.handednesses ?? result?.handedness ?? [];
  return landmarks.map((points, i) => {
    const cat = handedness[i]?.[0];
    return {
      handedness: cat?.categoryName || cat?.displayName || "",
      landmarks: points.map((p) => [p.x, p.y, p.z]),
    };
  });
}

function drawOverlay(result) {
  const ctx = ui.overlay.getContext("2d");
  const { width, height } = ui.overlay;
  ctx.clearRect(0, 0, width, height);
  const landmarks = result?.landmarks ?? result?.handLandmarks ?? [];
  if (!landmarks.length) return;

  // Mirror horizontally so the skeleton lines up with the mirrored video.
  ctx.save();
  ctx.translate(width, 0);
  ctx.scale(-1, 1);

  landmarks.forEach((points) => {
    ctx.strokeStyle = "rgba(79,124,255,0.95)";
    ctx.lineWidth = 3;
    HAND_CONNECTIONS.forEach(([a, b]) => {
      const p = points[a];
      const q = points[b];
      if (!p || !q) return;
      ctx.beginPath();
      ctx.moveTo(p.x * width, p.y * height);
      ctx.lineTo(q.x * width, q.y * height);
      ctx.stroke();
    });
    ctx.fillStyle = "rgba(34,211,166,0.95)";
    points.forEach((p) => {
      ctx.beginPath();
      ctx.arc(p.x * width, p.y * height, 4, 0, Math.PI * 2);
      ctx.fill();
    });
  });
  ctx.restore();
}

function handleDetection(result, now) {
  drawOverlay(result);
  const hands = toHands(result);

  if (state.collecting) {
    if (hands.length && now - state.lastCollectAt > COLLECT_INTERVAL_MS) {
      state.lastCollectAt = now;
      send({
        type: "collect",
        label: state.collecting.label,
        session_id: state.collecting.sessionId,
        aspect: frameAspect(),
        hands,
      });
    }
    return;
  }

  if (!state.wsOpen) return;
  if (state.recording) {
    if (
      state.recordedFrames.length < MAX_RECORD_FRAMES &&
      now - state.lastRecordAt >= RECORD_SAMPLE_MS
    ) {
      state.lastRecordAt = now;
      state.recordedFrames.push({ hands });
      const count = state.recordedFrames.length;
      if (count % 8 === 0) {
        setHint(`Recording sign video… ${count} samples captured`);
      }
      if (count >= MAX_RECORD_FRAMES) {
        setHint("Recording limit reached. Click Stop & identify to process this clip.", true);
      }
    }
    return;
  }
  if (!hands.length) {
    resetLivePrediction();
    return;
  }
  if (hands.length && now - state.lastSendAt > SEND_INTERVAL_MS) {
    state.lastSendAt = now;
    send({ type: "landmarks", hands, gesture: topGesture(result), aspect: frameAspect() });
  }
}

// ---------------------------------------------------------------- prediction
function onPrediction(pred) {
  state.livePredictions.push(
    pred.label ? { label: pred.label, score: pred.confidence || 0 } : null
  );
  state.livePredictions = state.livePredictions.slice(-LIVE_HISTORY_SIZE);

  const votes = new Map();
  for (const item of state.livePredictions) {
    if (!item) continue;
    const current = votes.get(item.label) || { count: 0, score: 0 };
    current.count += 1;
    current.score += item.score;
    votes.set(item.label, current);
  }
  const winner = [...votes.entries()].sort(
    (a, b) => b[1].count - a[1].count || b[1].score - a[1].score
  )[0];
  const agreedFrames = winner?.[1].count || 0;
  const stable = agreedFrames >= LIVE_MIN_VOTES;
  const agreement = Math.round((agreedFrames / LIVE_HISTORY_SIZE) * 100);

  ui.predLabel.textContent = stable
    ? winner[0]
    : pred.ready
      ? "Checking…"
      : "show a gesture";
  ui.predConf.textContent = `${agreedFrames}/${LIVE_HISTORY_SIZE}`;
  ui.predConf.title = "Recent-frame agreement, not model accuracy";
  ui.predBar.style.width = `${agreement}%`;

  if (pred.source === "custom" && (pred.top || []).length) {
    const candidates = pred.top.map((t) => t.label).join(" · ");
    ui.predTop.textContent = stable
      ? `Candidates: ${candidates} · stable across ${agreedFrames}/${LIVE_HISTORY_SIZE} frames`
      : `Candidates: ${candidates} · stabilizing ${agreedFrames}/${LIVE_MIN_VOTES}`;
  } else if (pred.source === "gesture" && pred.gesture?.raw) {
    const details = `built-in gesture: ${pred.gesture.raw} · ${Math.round(
      (pred.gesture.score || 0) * 100
    )}%`;
    ui.predTop.textContent = stable
      ? `${details} · stable across ${agreedFrames}/${LIVE_HISTORY_SIZE} frames`
      : `${details} · stabilizing ${agreedFrames}/${LIVE_MIN_VOTES}`;
  } else if (pred.ready) {
    ui.predTop.textContent = `Waiting for a stable prediction (${agreedFrames}/${LIVE_MIN_VOTES} frames)…`;
  } else {
    ui.predTop.textContent = "Built-in gestures active — train a model to add your own signs.";
  }
}

function resetLivePrediction() {
  if (!state.livePredictions.length) return;
  state.livePredictions = [];
  ui.predLabel.textContent = "show a gesture";
  ui.predConf.textContent = `0/${LIVE_HISTORY_SIZE}`;
  ui.predBar.style.width = "0%";
  ui.predTop.textContent = "waiting for hands…";
}

function renderSignChips() {
  ui.signChips.innerHTML = "";
  if (!state.signBuffer.length) {
    const hint = document.createElement("span");
    hint.className = "hint";
    hint.textContent = "recognised signs appear here";
    ui.signChips.appendChild(hint);
    return;
  }
  state.signBuffer.forEach((sign) => {
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.textContent = sign;
    ui.signChips.appendChild(chip);
  });
}

// -------------------------------------------------------------- interaction
function startRecording() {
  if (!state.wsOpen) {
    setHint("Not connected to the server. Reconnect before recording.", true);
    return;
  }
  if (!state.landmarkerReady) {
    setHint("Hand tracking is not ready yet. Close and reopen the camera.", true);
    return;
  }
  state.recording = true;
  state.recordedFrames = [];
  state.signBuffer = [];
  state.lastRecordAt = 0;
  renderSignChips();
  ui.recordBtn.textContent = "Stop & identify";
  ui.recordBtn.classList.add("recording");
  ui.recordBtn.disabled = false;
  ui.cameraBtn.classList.add("recording");
  ui.recBadge.classList.remove("hidden");
  setHint("Recording sign video… hold each letter steady; move your hand away briefly between repeated letters.");
}

function stopRecordingAndIdentify() {
  if (!state.recording) return;
  state.recording = false;
  state.identifying = true;
  const frames = state.recordedFrames;
  state.recordedFrames = [];
  ui.recordBtn.textContent = "Identifying…";
  ui.recordBtn.disabled = true;
  ui.recordBtn.classList.remove("recording");
  ui.cameraBtn.classList.remove("recording");
  ui.recBadge.classList.add("hidden");
  const visibleHands = frames.reduce((count, frame) => count + Number(frame.hands.length > 0), 0);
  if (visibleHands < 2) {
    state.identifying = false;
    ui.recordBtn.textContent = "Start recording";
    ui.recordBtn.disabled = !state.cameraOn;
    setHint("No hand video captured. Keep your hand in view and record again.", true);
    return;
  }
  setHint(`Identifying ${visibleHands} hand samples…`);
  if (!send({ type: "identify_sequence", frames, aspect: frameAspect() })) {
    state.identifying = false;
    ui.recordBtn.textContent = "Start recording";
    ui.recordBtn.disabled = !state.cameraOn;
    setHint("Not connected — recorded signs could not be identified.", true);
    return;
  }
}

// A sent sign message ends the clip, so release the camera and go back to the
// idle state. The user clicks the camera icon again for the next message.
function closeCamera() {
  if (state.recording) {
    state.recording = false;
    state.recordedFrames = [];
  }
  state.identifying = false;
  stopCamera();
  ui.cameraBtn.classList.remove("recording");
  ui.recBadge.classList.add("hidden");
  ui.recordBtn.textContent = "Start recording";
  ui.recordBtn.classList.remove("recording");
  ui.recordBtn.disabled = true;
  state.signBuffer = [];
  renderSignChips();
}

function onIdentified(result) {
  state.identifying = false;
  ui.recordBtn.disabled = !state.cameraOn;
  ui.recordBtn.textContent = "Start recording";
  if (!result.ready) {
    setHint("No trained model is loaded. Reload the model, then try again.", true);
    return;
  }
  const sequence = result.sequence || [];
  state.signBuffer = sequence;
  renderSignChips();
  if (!sequence.length) {
    setHint("No stable signs found. Hold each letter clearly and separate repeated letters with a brief hand-away pause.", true);
    return;
  }
  setHint(
    `Identified ${sequence.length} signs (${Math.round((result.confidence || 0) * 100)}% average confidence). Forming text…`
  );

  const gloss = sequence.join(" ");
  const payload = { type: "chat", text: gloss, mode: "sign", client_id: newId() };
  if (ui.aiPolish.checked) payload.compose = true;
  if (!send(payload)) {
    setHint("Signs identified, but chat is disconnected so the message was not sent.", true);
    return;
  }
  renderMessage(
    { id: payload.client_id, sender: state.name, text: gloss, mode: "sign", ts: Date.now() },
    true
  );
  closeCamera();
}

async function toggleCamera() {
  if (state.cameraStarting) return;
  if (state.cameraOn) {
    if (state.recording) stopRecordingAndIdentify();
    stopCamera();
    ui.recordBtn.disabled = true;
    ui.cameraBtn.classList.remove("recording");
    return;
  }

  state.cameraStarting = true;
  ui.cameraBtn.disabled = true;
  setHint("Starting camera… allow camera access if your browser asks.");
  try {
    await startCamera();
  } finally {
    state.cameraStarting = false;
    ui.cameraBtn.disabled = false;
  }
  if (!state.cameraOn) return;

  if (!state.landmarkerReady) {
    setHint("Loading hand tracking model…");
    try {
      await initRecognizer();
    } catch {
      setHint("Could not load hand tracking (MediaPipe CDN blocked?). Signing cannot start.", true);
      return;
    }
  }
  ui.recordBtn.disabled = state.identifying;
  setHint("Camera ready. Hold letters steady; briefly move your hand away between repeats. Click Start recording.");
}

function sendTypedMessage() {
  const raw = ui.textInput.value.trim();
  if (!raw) return;

  const payload = { type: "chat", text: raw, mode: "text", client_id: newId() };
  if (ui.aiPolish.checked) payload.polish = true;
  if (!send(payload)) {
    announce("Not connected — message not sent.");
    return;
  }
  ui.textInput.value = "";
  renderMessage({ id: payload.client_id, sender: state.name, text: raw, mode: "text", ts: Date.now() }, true);
}

// --------------------------------------------------------------- data capture
async function startCollect() {
  const label = ui.labelInput.value.trim();
  const total = Math.max(5, Math.min(200, Number(ui.countInput.value) || 40));
  if (!label) {
    ui.trainStatus.textContent = "Enter a sign label first (e.g. A).";
    return;
  }

  setHint("Starting camera…");
  await startCamera();
  if (!state.cameraOn) {
    ui.trainStatus.textContent = "Camera is not available — cannot capture samples.";
    return;
  }

  initRecognizer()
    .then(() => {
      ui.captureBtn.disabled = true;
      state.collecting = { label, remaining: total, total, sessionId: newId() };
      setHint(`Capturing “${label}” samples — keep the sign steady`);
      ui.trainStatus.textContent = `Capturing “${label}” 0/${total} — keep the sign steady.`;
    })
    .catch(() => {
      ui.trainStatus.textContent = "Could not load MediaPipe (check your internet connection).";
      setHint("Could not load hand tracking (MediaPipe CDN blocked?).", true);
      ui.captureBtn.disabled = false;
    });
}

function onCollectAck(data) {
  if (!state.collecting) return;
  state.collecting.remaining -= 1;
  const { label, total, remaining } = state.collecting;
  const done = total - remaining;
  ui.trainStatus.textContent = `Capturing “${label}” ${done}/${total} — stored ${data.count} total.`;
  if (remaining <= 0) {
    state.collecting = null;
    ui.captureBtn.disabled = false;
    ui.trainStatus.innerHTML = `Captured ${total} samples for “${label}”. For better webcam accuracy, capture a second take for each label with a slightly different hand angle or distance. Then run <code>python training/train.py</code> and press “Reload model”.`;
    refreshStatus();
  }
}

async function refreshStatus() {
  try {
    const res = await fetch("/api/status");
    updateStatus(await res.json());
  } catch {
    /* ignore */
  }
}

// --------------------------------------------------------------------- setup
function wireEvents() {
  ui.cameraBtn.addEventListener("click", toggleCamera);
  ui.recordBtn.addEventListener("click", () => {
    if (state.identifying) return;
    if (state.recording) stopRecordingAndIdentify();
    else startRecording();
  });
  ui.sendBtn.addEventListener("click", sendTypedMessage);
  ui.textInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") sendTypedMessage();
  });

  ui.micBtn.addEventListener("click", () => {
    if (!recognition) {
      announce("Speech recognition is not supported in this browser.");
      return;
    }
    if (dictating) {
      recognition.stop();
      return;
    }
    dictating = true;
    ui.micBtn.classList.add("active-mic");
    recognition.start();
  });

  ui.trainToggle.addEventListener("click", () => {
    ui.trainPanel.classList.toggle("hidden");
    if (!ui.trainPanel.classList.contains("hidden")) refreshStatus();
  });
  ui.captureBtn.addEventListener("click", startCollect);
  ui.reloadBtn.addEventListener("click", () => {
    send({ type: "reload_model" });
    setTimeout(refreshStatus, 300);
  });

  ui.namePill.addEventListener("click", () => openNameDialog(false));
}

function setDisplayName(name) {
  state.name = (name || "").trim().slice(0, 24) || "User";
  state.nameRequired = false;
  store.set("islName", state.name);
  ui.namePill.textContent = `you: ${state.name}`;
  document.title = `ISL Chat — ${state.name}`;
  if (state.wsOpen) send({ type: "join", name: state.name });
}

function openNameDialog(required = false) {
  state.nameRequired = required;
  ui.nameInput.value = required ? "" : state.name;
  ui.nameCancel.classList.toggle("hidden", required);
  ui.nameModal.classList.remove("hidden");
  ui.nameInput.focus();
}

function closeNameDialog() {
  if (state.nameRequired) return; // a name is needed before using the app
  ui.nameModal.classList.add("hidden");
}

function commitName() {
  const value = ui.nameInput.value.trim();
  if (!value) {
    ui.nameInput.focus();
    return;
  }
  const previous = state.name;
  setDisplayName(value);
  ui.nameModal.classList.add("hidden");
  if (state.wsOpen && previous && previous !== state.name) {
    announce(`You are now “${state.name}”.`);
  }
}

function wireNameDialog() {
  ui.nameSave.addEventListener("click", commitName);
  ui.nameCancel.addEventListener("click", closeNameDialog);
  ui.nameInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") commitName();
    if (e.key === "Escape") closeNameDialog();
  });
  ui.nameModal.addEventListener("click", (e) => {
    if (e.target === ui.nameModal) closeNameDialog();
  });
}

function boot() {
  const stored = (store.get("islName") || "").trim();
  if (stored) setDisplayName(stored);

  recognition = initRecognition();
  wireEvents();
  wireNameDialog();
  renderEmptyState();
  renderSignChips();
  connect();

  if (!stored) openNameDialog(true);
}

boot();

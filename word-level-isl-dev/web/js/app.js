import { alignSentence } from "./align.js";
import { Classifier } from "./classifier.js";
import { POSE_INDICES, frameFeatures } from "./features.js";
import { LetterClassifier, Speller } from "./letters.js";
import { DEFAULT_HAND_SEGMENTER, HandSegmenter } from "./segmenter.js";
import { HandTrace } from "./trace.js";
import { Tracker, drawLandmarks } from "./vision.js";

const SAMPLE_URL = "samples/good-morning-we-alright.webm";
const ALT_MIN = 0.05; // show a runner-up guess on a tile from this probability
// Word models, best first. include_all (every INCLUDE sign) is trained with
// notebooks/kaggle_train.ipynb; the app uses it as soon as its files are in web/model/.
const WORD_MODELS = ["model/include_all", "model/isl60"];
const OPEN_MIN_CONFIDENCE = 0.6; // Gemini open-vocabulary answers below this are ignored

const $ = (id) => document.getElementById(id);
const el = {
  stage: $("stage"),
  backdrop: $("backdrop"),
  viewport: $("viewport"),
  video: $("video"),
  overlay: $("overlay"),
  emptyTitle: $("empty-title"),
  emptyBody: $("empty-body"),
  status: $("status"),
  tiles: $("tiles"),
  links: $("links"),
  sentence: $("sentence"),
  llmLabel: $("llm-label"),
  countdown: $("countdown"),
  translate: $("btn-translate"),
  clear: $("btn-clear"),
  history: $("history"),
  signGroups: $("sign-groups"),
  signCount: $("sign-count"),
  factTracking: $("fact-tracking"),
  factModel: $("fact-model"),
  factTest: $("fact-test"),
  camera: $("btn-camera"),
  cameraSelect: $("camera-select"),
  sample: $("btn-sample"),
  fileLabel: $("btn-file-label"),
  fileInput: $("file-input"),
  settingsBtn: $("btn-settings"),
  settings: $("settings"),
};

// ---------- settings ----------
const DEFAULT_SETTINGS = {
  fps: DEFAULT_HAND_SEGMENTER.fps,
  holdSeconds: DEFAULT_HAND_SEGMENTER.pause,
  minConfidence: 0.5,
  pauseSeconds: 2,
};
const SETTINGS_KEY = "isl-settings-v2";
const SETTINGS_MIGRATION_KEY = "isl-settings-fast-pause-v1";

function loadSettings() {
  try {
    const stored = JSON.parse(localStorage.getItem(SETTINGS_KEY) || "{}");
    const saved = stored && typeof stored === "object" ? stored : {};
    if (!localStorage.getItem(SETTINGS_MIGRATION_KEY)) {
      if (saved.pauseSeconds === 5) {
        saved.pauseSeconds = DEFAULT_SETTINGS.pauseSeconds;
        localStorage.setItem(SETTINGS_KEY, JSON.stringify(saved));
      }
      localStorage.setItem(SETTINGS_MIGRATION_KEY, "1");
    }
    return { ...DEFAULT_SETTINGS, ...saved };
  } catch {
    return { ...DEFAULT_SETTINGS };
  }
}

function saveSettings() {
  try {
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings));
  } catch {
    /* storage unavailable: settings last for this visit only */
  }
}

let settings = loadSettings();

// ---------- state ----------
let tracker = null;
let classifier = null;
let letterClassifier = null; // A–Z fingerspelling; null if letters.json didn't load
let speller = null;
let segmenter = makeSegmenter();
const trace = new HandTrace($("trace"), { raisedAt: -DEFAULT_HAND_SEGMENTER.raiseOn });
let stream = null;
let mode = "sentence";
let lastProcess = 0;
let processedTimes = [];
let lastInferenceMs = null;
let lastFactUpdate = 0;
let llm = { ready: false, model: "", vision: false, visionModel: "" };
let fileRun = 0; // bumped to cancel an in-progress video file
let analysing = false;
const aiPendingByGeneration = new Map();
let nextSignId = 0;
let sentenceGeneration = 0;
let inputGeneration = 0;
let currentWordSignId = null;
let translateAfterAI = null;
let translationRequestId = 0;
let visionFrameHistory = [];
let lastVisionFrameAt = -Infinity;
const visionCanvas = document.createElement("canvas");
const visionContext = visionCanvas.getContext("2d");

/**
 * The band's contents. Sentence mode: the signs collected so far ({label, ranked}),
 * then the translation once it arrives. Word mode: the last sign's ranked guesses.
 */
let band = { signs: [], translation: null, translating: false, lastSignAt: 0, word: null };

/** Sentences and Fingerspell both build a sentence in the band; Single signs doesn't. */
const buildsSentence = () => mode !== "word";

function makeSegmenter() {
  return new HandSegmenter({ fps: settings.fps, pause: settings.holdSeconds });
}

const gloss = (label) => label.trim().toUpperCase().split(/\s+/).join("-");
const pct = (p) => `${Math.round(p * 100)}%`;
const clock = () => new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
const currentAIGeneration = () => `${inputGeneration}:${sentenceGeneration}`;
const pendingAI = (key = currentAIGeneration()) => aiPendingByGeneration.get(key) ?? 0;

function finishAICheck(key) {
  const remaining = pendingAI(key) - 1;
  if (remaining > 0) aiPendingByGeneration.set(key, remaining);
  else aiPendingByGeneration.delete(key);
  if (translateAfterAI === key) {
    translateAfterAI = null;
    if (key === currentAIGeneration() && buildsSentence() && band.signs.length && !band.translation) {
      translateSentence();
    }
  }
}

// ---------- startup ----------
async function init() {
  renderBand();
  try {
    [tracker, classifier] = await Promise.all([Tracker.load(), loadWordModel()]);
  } catch (err) {
    console.error(err);
    el.viewport.querySelector(".empty").classList.add("empty-error");
    showEmpty("The models didn't load.",
      "Hand tracking loads from a CDN, so check the internet connection, then reload. Details are in the browser console.");
    el.factModel.textContent = "Didn't load";
    return;
  }
  showEmpty("Turn on the camera, open a video, or try the sample.",
    "The local model runs in this tab. If Gemini is configured, a few sign frames are sent to Google for visual verification.");
  for (const c of [el.camera, el.sample, el.fileInput]) c.disabled = false;
  el.fileLabel.removeAttribute("aria-disabled");
  try {
    letterClassifier = await LetterClassifier.load();
    speller = new Speller(letterClassifier);
  } catch (err) {
    console.warn("Fingerspelling model didn't load; Fingerspell mode is off.", err);
    const spell = document.querySelector('input[name="mode"][value="spell"]');
    if (spell) {
      spell.disabled = true;
      spell.parentElement.title = "The A–Z letter model didn't load.";
    }
  }
  el.factModel.textContent = modelSummary();
  if (classifier.test) {
    el.factTest.textContent = `${(classifier.test.accuracy * 100).toFixed(1)}% on ${classifier.test.samples} videos`;
  }
  renderSignList();
  listCameras(); // shows names right away if camera permission was granted before
  checkLLM();
  requestAnimationFrame(tick);
}

/** Load the largest word model that is present in web/model/. */
async function loadWordModel() {
  for (const base of WORD_MODELS) {
    let present = false;
    try {
      const res = await fetch(`${base}.json`, { method: "HEAD", cache: "no-store" });
      present = res.ok && (res.headers.get("content-type") ?? "").includes("json");
    } catch {
      /* try the next one */
    }
    if (present) return Classifier.load(base);
  }
  return Classifier.load(WORD_MODELS.at(-1)); // reports the real error if nothing loads
}

function modelSummary(ms = null) {
  const words = `${classifier.labels.length} signs`;
  const letters = letterClassifier ? ` + ${letterClassifier.labels.length} letters` : "";
  return ms === null ? `${words}${letters}, BiLSTM with attention` : `${words}${letters}, ${ms.toFixed(0)} ms per sign`;
}

async function checkLLM() {
  try {
    const health = await (await fetch("api/health")).json();
    llm = {
      ready: Boolean(health.llm),
      model: health.model ?? "",
      vision: Boolean(health.vision),
      visionModel: health.vision_model ?? "",
    };
  } catch {
    llm = { ready: false, model: "", vision: false, visionModel: "" };
  }
  el.llmLabel.textContent = llm.vision
    ? `Gemini checks sign frames (${llm.visionModel})`
    : llm.ready
      ? `English by ${llm.model}; add GEMINI_API_KEY for visual checks`
      : "Add GEMINI_API_KEY for sign-frame checks and English translation";
  el.llmLabel.title = llm.vision ? "Sampled sign frames are sent to Google Gemini for verification." : "";
  el.llmLabel.dataset.tone = llm.vision || llm.ready ? "" : "off";
}

function renderSignList() {
  const letterCount = letterClassifier?.labels.length ?? 0;
  el.signCount.textContent = letterCount
    ? `${classifier.labels.length} + ${letterCount} letters`
    : String(classifier.labels.length);
  const groups = new Map();
  classifier.labels.forEach((label, i) => {
    const cat = classifier.categories[i];
    if (!groups.has(cat)) groups.set(cat, []);
    groups.get(cat).push(label);
  });
  if (letterCount) groups.set("Fingerspelling (A–Z)", letterClassifier.labels);
  el.signGroups.replaceChildren(
    ...[...groups].map(([cat, labels]) => {
      const div = document.createElement("div");
      div.className = "sign-group";
      const h3 = document.createElement("h3");
      h3.textContent = cat;
      const ul = document.createElement("ul");
      ul.append(...labels.map((label) => {
        const li = document.createElement("li");
        li.textContent = label;
        li.dataset.label = label;
        return li;
      }));
      div.append(h3, ul);
      return div;
    }),
  );
}

// ---------- sources ----------
const CAMERA_KEY = "isl-camera";

function savedCamera() {
  try {
    return localStorage.getItem(CAMERA_KEY) || "";
  } catch {
    return "";
  }
}

/** Fill the camera picker. Device names are only available after camera permission is granted. */
async function listCameras() {
  let cameras = [];
  try {
    cameras = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
  } catch {
    /* enumerateDevices unavailable: keep the picker as it is */
  }
  const current = stream?.getVideoTracks()[0]?.getSettings().deviceId || savedCamera();
  if (!cameras.length || !cameras[0].deviceId) {
    // Some browsers briefly report no cameras while one is in use; keep the list we have.
    for (const option of el.cameraSelect.options) option.selected = option.value === current;
    return;
  }
  el.cameraSelect.replaceChildren(
    ...cameras.map((cam, i) => {
      const option = document.createElement("option");
      option.value = cam.deviceId;
      option.textContent = cam.label || `Camera ${i + 1}`;
      option.selected = cam.deviceId === current;
      return option;
    }),
  );
  el.cameraSelect.disabled = false;
}

const CAMERA_ERRORS = {
  NotAllowedError: ["Camera access was blocked.",
    "Allow camera access for this page in the browser's site settings, then press Turn on camera again."],
  NotReadableError: ["That camera is busy.",
    "Another app (Zoom, Teams, the Camera app) may be using it. Close that app, or choose another camera."],
  NotFoundError: ["No camera was found.", "Connect a camera, or try the sample instead."],
};
const CAMERA_UNAVAILABLE = ["That camera isn't available.",
  "It may have been unplugged or switched off. Choose another camera."];

/**
 * deviceId: a specific camera, or "" for the browser's default.
 * chosen: true when the person just picked this camera (show an error if it fails);
 * false for a remembered camera (quietly fall back to the default if it's gone).
 */
async function startCamera(deviceId = savedCamera(), chosen = false) {
  stopSource();
  const video = { width: { ideal: 1280 }, height: { ideal: 720 } };
  if (deviceId) video.deviceId = { exact: deviceId };
  else video.facingMode = "user";
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video, audio: false });
  } catch (err) {
    stream = null;
    const missing = err.name === "OverconstrainedError" || err.name === "NotFoundError";
    if (deviceId && missing && !chosen) {
      try {
        localStorage.removeItem(CAMERA_KEY);
      } catch {
        /* ignore */
      }
      return startCamera("");
    }
    const [title, body] = deviceId && missing
      ? CAMERA_UNAVAILABLE
      : CAMERA_ERRORS[err.name] ?? ["The camera couldn't start.", `${err.name}: ${err.message}`];
    showEmpty(title, body);
    listCameras();
    return;
  }
  el.video.srcObject = stream;
  el.video.loop = false;
  el.stage.dataset.mirror = "true"; // display only; features use the unmirrored frame
  await el.video.play();
  el.viewport.dataset.state = "live";
  el.stage.dataset.live = "true";
  el.camera.textContent = "Turn off camera";
  el.camera.setAttribute("aria-pressed", "true");
  listCameras();
}

el.cameraSelect.addEventListener("change", () => {
  const id = el.cameraSelect.value;
  try {
    localStorage.setItem(CAMERA_KEY, id);
  } catch {
    /* remembered for this visit only */
  }
  startCamera(id, true);
});
navigator.mediaDevices?.addEventListener?.("devicechange", () => listCameras());

const once = (target, event) =>
  new Promise((resolve, reject) => {
    target.addEventListener(event, resolve, { once: true });
    target.addEventListener("error", reject, { once: true });
  });

/**
 * Step through a video (a File or a URL) at a fixed rate (settings.fps) instead of
 * playing it, so results don't depend on device speed and match scripts/infer_video.py.
 */
async function openVideo(source) {
  stopSource();
  const run = fileRun;
  const v = el.video;
  v.src = typeof source === "string" ? source : URL.createObjectURL(source);
  el.stage.dataset.mirror = "false";
  try {
    await once(v, "loadeddata");
  } catch {
    return; // reported by the "error" listener
  }
  el.viewport.dataset.state = "live";
  el.stage.dataset.live = "true";
  analysing = true;
  const step = 1 / settings.fps;
  for (let t = 0; t <= v.duration; t += step) {
    v.currentTime = t;
    await once(v, "seeked");
    if (run !== fileRun) return; // another source was opened
    await processFrame(performance.now(), t);
    setStatus(`Reading the video, ${Math.min(100, Math.round((t / v.duration) * 100))}%`);
  }
  analysing = false;
  const segment = segmenter.flush(); // the clip may end mid-sign
  trace.end();
  if (mode === "spell") {
    const word = speller?.finishWord(); // the clip may end mid-word
    if (word) recordSpelledWord(word);
  } else if (segment) {
    await classify(segment, visionFramesForSegment(v.currentTime, segment.length));
  }
  setStatus("Finished. Try it with the camera next.");
  if (buildsSentence() && band.signs.length && !band.translation) {
    const key = currentAIGeneration();
    if (pendingAI(key)) translateAfterAI = key;
    else translateSentence();
  }
}

el.video.addEventListener("error", () => {
  if (!el.video.getAttribute("src")) return; // cleared on purpose
  stopSource();
  showEmpty("This video can't be played in the browser.",
    "Its format isn't supported. Try an MP4 (H.264) or WebM file, for example one recorded on a phone.");
});

function stopSource() {
  fileRun++; // cancels a video being read
  inputGeneration++;
  analysing = false;
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
  if (el.video.src.startsWith("blob:")) URL.revokeObjectURL(el.video.src);
  el.video.removeAttribute("src");
  el.video.srcObject = null;
  el.camera.textContent = "Turn on camera";
  el.camera.setAttribute("aria-pressed", "false");
  segmenter.reset();
  speller?.reset();
  visionFrameHistory = [];
  lastVisionFrameAt = -Infinity;
  trace.reset();
  setStatus("");
  el.stage.dataset.live = "false";
  el.factTracking.textContent = "Not running";
  el.overlay.getContext("2d").clearRect(0, 0, el.overlay.width, el.overlay.height);
}

function showEmpty(title, body) {
  el.viewport.dataset.state = "empty";
  el.emptyTitle.textContent = title;
  el.emptyBody.textContent = body;
}

// ---------- main loop ----------
function tick(now) {
  requestAnimationFrame(tick);
  const v = el.video;
  const playing = v.readyState >= 2 && !v.paused && !v.ended;
  if (playing && now - lastProcess >= 1000 / settings.fps - 2) {
    lastProcess = now;
    processFrame(now);
  }

  const busy = mode === "spell" ? Boolean(speller?.active) : segmenter.active;
  const waiting = buildsSentence() && band.signs.length && !band.translation && !band.translating && !busy;
  const left = settings.pauseSeconds - (now - band.lastSignAt) / 1000;
  const checking = pendingAI();
  el.countdown.textContent = checking
    ? `Gemini checking ${checking} sign${checking === 1 ? "" : "s"}…`
    : waiting && left > 0
      ? `Translating in ${left.toFixed(1)} s, or keep signing`
      : "";
  if (waiting && left <= 0 && !analysing && !checking) translateSentence();
}

/** t: the frame's time in seconds for the trace (video time for a file). */
function processFrame(now, t = now / 1000) {
  const v = el.video;
  if (el.overlay.width !== v.videoWidth) {
    el.overlay.width = v.videoWidth;
    el.overlay.height = v.videoHeight;
  }
  const detection = tracker.detect(v);
  drawLandmarks(el.overlay, detection, cssColors());
  backdropCtx.drawImage(v, 0, 0, el.backdrop.width, el.backdrop.height); // tiny frame, blurred by CSS

  if (llm.vision) rememberVisionFrame(v, t);
  const pose12 = detection.pose ? POSE_INDICES.map((i) => [detection.pose[i].x, detection.pose[i].y]) : null;
  const segment = segmenter.push(frameFeatures(detection.pose, detection.hands), pose12);
  trace.push(t, pose12 && segmenter.height !== null ? -segmenter.height : null, segmenter.active);
  if (mode === "spell") {
    spellFrame(detection.hands, v.videoWidth && v.videoHeight ? v.videoWidth / v.videoHeight : 4 / 3, t);
  } else if (!analysing) {
    if (segmenter.active) setStatus("Signing", "signing");
    else if (el.status.dataset.tone !== "unsure") setStatus(pose12 ? "Raise a hand to sign" : "Step back so your shoulders are in view");
  }

  processedTimes.push(now);
  while (processedTimes.length && now - processedTimes[0] > 1000) processedTimes.shift();
  if (now - lastFactUpdate > 500) {
    lastFactUpdate = now;
    el.factTracking.textContent = analysing
      ? `${tracker.delegate}, reading the video at ${settings.fps} frames/s`
      : `${tracker.delegate}, ${processedTimes.length} frames/s`;
  }
  // In Fingerspell mode letters come from spellFrame; the word model stays idle.
  return segment && mode !== "spell"
    ? classify(segment, visionFramesForSegment(t, segment.length))
    : Promise.resolve();
}

// ---------- fingerspelling ----------
function spellFrame(hands, aspect, t) {
  if (!speller) return;
  const { letter, word } = speller.push(hands, aspect, t);
  if (letter) {
    if (band.translation) startNewSentence();
    trace.label(letter.letter, true);
    flashSign(letter.letter);
    renderBand();
  }
  if (word) recordSpelledWord(word);
  if (analysing) return;
  const cur = speller.current;
  if (speller.active || cur) {
    const so = speller.active ? `Spelling ${speller.word.split("").join(" ")}` : "Spelling";
    setStatus(cur ? `${so} · ${cur.label} ${pct(cur.prob)}` : `${so} · drop your hands to finish the word`, "signing");
  } else {
    setStatus(hands.length ? "Hold each letter steady" : "Raise a hand and spell a word, letter by letter");
  }
}

function recordSpelledWord({ word, prob }) {
  if (band.translation) startNewSentence();
  const sign = {
    id: ++nextSignId,
    order: nextSignId,
    generation: sentenceGeneration,
    inputGeneration,
    mode,
    label: word,
    ranked: [{ label: word, prob }],
    acceptedLocally: true,
    source: "fingerspelling",
  };
  recordSentenceSign(sign);
  addHistory(word, `spelled, ${pct(prob)} sure`);
}

function startNewSentence() {
  band = { signs: [], translation: null, translating: false, lastSignAt: 0, word: null };
  sentenceGeneration++;
}

function rememberVisionFrame(video, time) {
  if (!video.videoWidth || time - lastVisionFrameAt < 0.25) return;
  const scale = Math.min(480 / video.videoWidth, 360 / video.videoHeight, 1);
  visionCanvas.width = Math.max(1, Math.round(video.videoWidth * scale));
  visionCanvas.height = Math.max(1, Math.round(video.videoHeight * scale));
  visionContext.drawImage(video, 0, 0, visionCanvas.width, visionCanvas.height);
  const data = visionCanvas.toDataURL("image/jpeg", 0.58).split(",", 2)[1];
  visionFrameHistory.push({ time, data });
  while (visionFrameHistory.length && visionFrameHistory[0].time < time - 8) {
    visionFrameHistory.shift();
  }
  lastVisionFrameAt = time;
}

function visionFramesForSegment(endTime, frameCount) {
  const startTime = endTime - frameCount / settings.fps - 0.3;
  let frames = visionFrameHistory
    .filter((frame) => frame.time >= startTime && frame.time <= endTime + 0.05)
    .map((frame) => frame.data);
  if (frames.length > 8) {
    frames = Array.from({ length: 8 }, (_, i) =>
      frames[Math.round((i * (frames.length - 1)) / 7)],
    );
  }
  return frames;
}

const backdropCtx = el.backdrop.getContext("2d");

let colorCache = null;
function cssColors() {
  if (!colorCache) {
    const s = getComputedStyle(document.documentElement);
    colorCache = { left: s.getPropertyValue("--left"), right: s.getPropertyValue("--right"), pose: s.getPropertyValue("--pose") };
  }
  return colorCache;
}

function setStatus(text, tone = "") {
  el.status.textContent = text;
  el.status.dataset.tone = tone;
}

// ---------- recognition ----------
async function classify(frames, visualFrames = []) {
  const inputAtStart = inputGeneration;
  const modeAtStart = mode;
  const { ranked, ms } = await classifier.predict(frames);
  if (inputAtStart !== inputGeneration || modeAtStart !== mode) return;
  lastInferenceMs = ms;
  el.factModel.textContent = modelSummary(ms);
  const top = ranked[0];
  const confident = top.prob >= settings.minConfidence;
  trace.label(confident ? gloss(top.label) : `unsure (${pct(top.prob)})`, confident);
  if (mode === "sentence" && band.translation) {
    band = { signs: [], translation: null, translating: false, lastSignAt: 0, word: null };
    sentenceGeneration++;
  }
  const sign = {
    id: ++nextSignId,
    order: nextSignId,
    generation: sentenceGeneration,
    inputGeneration,
    mode: mode,
    label: top.label,
    ranked: ranked.slice(0, 3),
    acceptedLocally: confident,
    source: "local",
  };
  if (mode === "word") {
    currentWordSignId = sign.id;
    band.word = confident ? sign.ranked : null;
    renderBand();
    if (confident) addHistory(gloss(top.label), `${pct(top.prob)} sure`);
  } else if (confident) {
    recordSentenceSign(sign);
  } else {
    setStatus(`Local model unsure (${pct(top.prob)} ${gloss(top.label)}).`, "unsure");
  }

  if (llm.vision && visualFrames.length >= 2) {
    void verifySignWithGemini(sign, visualFrames);
  } else if (!confident) {
    setStatus(`Not sure (${pct(top.prob)} ${gloss(top.label)}). Sign it again.`, "unsure");
    setTimeout(() => el.status.dataset.tone === "unsure" && setStatus(""), 3000);
  }
}

function recordSentenceSign(sign) {
  if (sign.generation !== sentenceGeneration || band.translation || band.translating) return;
  const index = band.signs.findIndex((item) => item.id === sign.id);
  if (index >= 0) band.signs[index] = sign;
  else band.signs.push(sign);
  band.signs.sort((a, b) => a.order - b.order);
  band.lastSignAt = performance.now();
  renderBand();
  flashSign(sign.label);
  document.dispatchEvent(new CustomEvent("isl:sign", { detail: { label: sign.label } }));
}

async function verifySignWithGemini(sign, frames) {
  const generationKey = `${sign.inputGeneration}:${sign.generation}`;
  aiPendingByGeneration.set(generationKey, pendingAI(generationKey) + 1);
  try {
    const response = await fetch("api/recognize-sign", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        frames,
        labels: classifier.labels,
        candidates: sign.ranked.map((guess) => guess.label),
      }),
    });
    if (!response.ok) {
      let detail = "";
      try {
        detail = (await response.json()).detail ?? "";
      } catch {
        /* Keep the HTTP status if the server returned non-JSON. */
      }
      throw new Error(detail || `Gemini returned ${response.status}`);
    }
    const result = await response.json();
    const confidence = Number(result.confidence);
    if (result.label === "Unknown" || confidence < 0.7) {
      // The local model wasn't sure either: the sign may be outside the trained
      // vocabulary, so ask Gemini to name it freely.
      if (!sign.acceptedLocally && (await recognizeOpenSign(sign, frames, generationKey))) return;
      setVisionFeedback("Gemini couldn't confirm this sign; keeping the local result.", generationKey, "off");
      return;
    }

    applyGeminiLabel(sign, result.label, confidence, "Gemini");
    setVisionFeedback(`Gemini identified ${result.label} (${pct(confidence)}).`, generationKey);
  } catch (error) {
    console.warn("Gemini visual check failed; keeping the local prediction.", error);
    setVisionFeedback(`Gemini check failed: ${error.message}`, generationKey, "off");
  } finally {
    finishAICheck(generationKey);
  }
}

/** Put Gemini's label on a sign (replacing the local guess in the band). */
function applyGeminiLabel(sign, label, confidence, source) {
  if (sign.inputGeneration !== inputGeneration || sign.generation !== sentenceGeneration) return false;
  const corrected = {
    ...sign,
    label,
    ranked: [
      { label, prob: confidence },
      ...sign.ranked.filter((guess) => guess.label !== label).slice(0, 2),
    ],
    source,
    acceptedLocally: true,
  };
  if (sign.mode === "word") {
    if (currentWordSignId !== sign.id) return false;
    band.word = corrected.ranked;
    renderBand();
  } else {
    const exists = band.signs.some((item) => item.id === sign.id);
    if (exists || !sign.acceptedLocally) recordSentenceSign(corrected);
  }
  flashSign(label);
  return true;
}

/**
 * Open-vocabulary fallback: Gemini names the sign without a fixed list, so signs
 * outside the trained vocabulary still come through. Returns true if it was used.
 */
async function recognizeOpenSign(sign, frames, generationKey) {
  try {
    const response = await fetch("api/recognize-open", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ frames }),
    });
    if (!response.ok) return false;
    const result = await response.json();
    const text = String(result.text ?? "").trim();
    const confidence = Number(result.confidence);
    if (!text || /^unknown$/i.test(text) || !(confidence >= OPEN_MIN_CONFIDENCE)) return false;
    const label = text[0].toUpperCase() + text.slice(1);
    if (!applyGeminiLabel(sign, label, confidence, "Gemini (open vocabulary)")) return false;
    if (sign.mode === "word") addHistory(gloss(label), `Gemini, ${pct(confidence)} sure`);
    setVisionFeedback(`Not in the trained signs; Gemini read it as ${label} (${pct(confidence)}).`, generationKey);
    return true;
  } catch (error) {
    console.warn("Gemini open-vocabulary check failed.", error);
    return false;
  }
}

function setVisionFeedback(message, key, tone = "") {
  if (key !== currentAIGeneration()) return;
  el.llmLabel.textContent = message;
  el.llmLabel.dataset.tone = tone;
}

function flashSign(label) {
  const li = el.signGroups.querySelector(`[data-label="${CSS.escape(label)}"]`);
  if (!li) return;
  li.dataset.hit = "true";
  setTimeout(() => (li.dataset.hit = "false"), 2500);
}

// ---------- the band ----------
function tile({ label, prob, alt, removable, onRemove, used, cls }) {
  const li = document.createElement("li");
  li.className = `tile ${cls ?? ""}`;
  const name = document.createElement("span");
  name.className = "tile-name";
  name.textContent = gloss(label);
  li.append(name);
  if (removable) {
    const x = document.createElement("button");
    x.type = "button";
    x.className = "tile-x";
    x.textContent = "×";
    x.setAttribute("aria-label", `Remove ${label}`);
    x.addEventListener("click", onRemove);
    li.append(x);
  } else {
    li.append(document.createElement("span"));
  }
  const conf = document.createElement("span");
  conf.className = "tile-conf";
  const bar = document.createElement("i");
  bar.style.width = `${(prob * 100).toFixed(1)}%`;
  conf.append(bar);
  const sub = document.createElement("span");
  sub.className = "tile-alt num";
  sub.textContent = alt;
  if (used) li.dataset.used = used;
  li.append(conf, sub);
  return li;
}

function renderBand() {
  if (mode === "word") return renderWord();
  const t = band.translation;
  const alignment = t ? alignSentence(t.sentence, band.signs.map((s) => ({
    label: s.label,
    alternatives: s.ranked.slice(1).filter((r) => r.prob >= ALT_MIN).map((r) => r.label),
  }))) : null;

  const spelling = mode === "spell" && speller?.active && !t
    ? tile({ label: speller.word, prob: speller.letters.at(-1).prob, alt: "spelling…", cls: "dim" })
    : null;
  el.tiles.replaceChildren(...band.signs.map((s, i) => {
    const [first, second] = s.ranked;
    const used = alignment?.signs[i].used;
    const readAs = used && used !== s.label ? used : null;
    return tile({
      label: s.label,
      prob: first.prob,
      alt: readAs ? `read as ${gloss(readAs)}` :
        second && second.prob >= ALT_MIN ? `${pct(first.prob)}, then ${gloss(second.label)} ${pct(second.prob)}` : pct(first.prob),
      used: readAs ?? undefined,
      removable: !t && !band.translating,
      onRemove: () => {
        band.signs.splice(i, 1);
        renderBand();
      },
    });
  }));
  if (spelling) el.tiles.append(spelling);

  el.sentence.replaceChildren();
  el.sentence.dataset.state = "";
  if (t) {
    alignment.words.forEach((w, i) => {
      const span = document.createElement("span");
      span.className = `w${w.sign === null ? " added" : ""}`;
      if (w.sign !== null) span.dataset.sign = w.sign;
      span.style.animationDelay = `${i * 60}ms`;
      span.textContent = w.text;
      el.sentence.append(span, " ");
    });
  } else if (band.translating) {
    el.sentence.dataset.state = "pending";
    el.sentence.textContent = "Translating…";
  } else {
    el.sentence.dataset.state = "placeholder";
    el.sentence.textContent = mode === "spell"
      ? band.signs.length || speller?.active
        ? "Lower your hands to finish a word. Pause to translate."
        : "Spell a word letter by letter, then lower your hands. To repeat a letter, move your hand out of view in between."
      : band.signs.length
        ? "Keep signing, or pause to translate."
        : "Sign a word, pause, then sign the next. The English appears here.";
  }
  el.translate.disabled = !band.signs.length || Boolean(t) || band.translating;
  el.clear.disabled = !band.signs.length || band.translating;
  requestAnimationFrame(() => drawLinks(Boolean(t)));
}

function renderWord() {
  const ranked = band.word;
  el.links.replaceChildren();
  el.sentence.replaceChildren();
  if (!ranked) {
    el.tiles.replaceChildren();
    el.sentence.dataset.state = "placeholder";
    el.sentence.textContent = "Sign one word and pause. Its name and the model's top guesses appear here.";
    return;
  }
  el.tiles.replaceChildren(...ranked.slice(0, 3).map((r, i) =>
    tile({ label: r.label, prob: r.prob, alt: pct(r.prob), cls: i === 0 ? "first" : "dim" })));
  el.sentence.dataset.state = "";
  const span = document.createElement("span");
  span.className = "w";
  span.textContent = ranked[0].label;
  el.sentence.append(span);
}

/** A line from each sign tile to the first word it became. */
function drawLinks(animate) {
  const svg = el.links;
  svg.replaceChildren();
  if (!buildsSentence() || !band.translation) return;
  // When the tiles wrap onto several rows (phones, long sentences) lines would cross
  // tiles and words; the order and the lighter added words still read without them.
  if (new Set([...el.tiles.children].map((t) => t.offsetTop)).size > 1) return;
  const box = svg.getBoundingClientRect();
  svg.setAttribute("viewBox", `0 0 ${box.width} ${box.height}`);
  [...el.tiles.children].forEach((tileEl, i) => {
    const word = el.sentence.querySelector(`.w[data-sign="${i}"]`);
    if (!word) return;
    const a = tileEl.getBoundingClientRect();
    const b = word.getBoundingClientRect();
    const x1 = a.left + a.width / 2 - box.left;
    const y1 = a.bottom - box.top;
    const x2 = b.left + Math.min(b.width / 2, 40) - box.left;
    const y2 = b.top - box.top + b.height * 0.18;
    const mid = (y1 + y2) / 2;
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("d", `M${x1},${y1} C${x1},${mid} ${x2},${mid} ${x2},${y2}`);
    svg.append(path);
    if (animate) {
      path.style.setProperty("--len", path.getTotalLength());
      path.style.animationDelay = `${150 + i * 90}ms`;
      path.classList.add("draw");
    }
  });
}
addEventListener("resize", () => drawLinks(false));
document.fonts?.ready.then(() => drawLinks(false));

// ---------- translation ----------
async function translateSentence() {
  if (!band.signs.length || band.translating || band.translation) return;
  const generationKey = currentAIGeneration();
  if (pendingAI(generationKey)) {
    translateAfterAI = generationKey;
    return;
  }
  const generationAtStart = sentenceGeneration;
  const inputAtStart = inputGeneration;
  const requestId = ++translationRequestId;
  band.translating = true;
  renderBand();
  const labels = band.signs.map((s) => s.label);
  const alternatives = band.signs.map((s) => s.ranked.map((r) => [r.label, Number(r.prob.toFixed(4))]));
  let result;
  try {
    const res = await fetch("api/translate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ labels, alternatives }),
    });
    if (!res.ok) throw new Error(`server returned ${res.status}`);
    result = await res.json();
  } catch (err) {
    result = { sentence: labels.join(" "), glosses: labels.map(gloss).join(" "), source: "fallback", error: String(err) };
  }
  if (requestId !== translationRequestId) return;
  if (generationAtStart !== sentenceGeneration || inputAtStart !== inputGeneration || !buildsSentence()) {
    band.translating = false;
    renderBand();
    return;
  }
  band.translating = false;
  band.translation = result;
  renderBand();
  addHistory(result.sentence, result.glosses);
  document.dispatchEvent(new CustomEvent("isl:sentence", {
    detail: { sentence: result.sentence, glosses: result.glosses, labels, source: result.source },
  }));
  if (result.source !== "llm" && llm.ready) {
    el.llmLabel.textContent = `Translation failed, so the signs are shown as written (${result.error ?? "unknown error"})`;
    el.llmLabel.dataset.tone = "off";
  }
}

function addHistory(text, sub) {
  const li = document.createElement("li");
  li.innerHTML = '<span class="h-text"></span><span class="h-time num"></span><span class="h-sub"></span>';
  li.children[0].textContent = text;
  li.children[1].textContent = clock();
  li.children[2].textContent = sub;
  el.history.prepend(li);
  while (el.history.children.length > 12) el.history.lastChild.remove();
}

// ---------- controls ----------
el.camera.addEventListener("click", () => {
  if (stream) {
    stopSource();
    showEmpty("Camera is off.", "Turn it back on, open a video, or try the sample.");
  } else {
    startCamera();
  }
});

el.sample.addEventListener("click", () => openVideo(SAMPLE_URL));

el.fileInput.addEventListener("change", () => {
  const file = el.fileInput.files?.[0];
  if (file) openVideo(file);
  el.fileInput.value = "";
});

el.translate.addEventListener("click", translateSentence);
el.clear.addEventListener("click", () => {
  inputGeneration++;
  sentenceGeneration++;
  translationRequestId++;
  translateAfterAI = null;
  speller?.reset();
  band = { signs: [], translation: null, translating: false, lastSignAt: 0, word: null };
  renderBand();
});

document.querySelectorAll('input[name="mode"]').forEach((input) =>
  input.addEventListener("change", () => {
    mode = input.value;
    inputGeneration++;
    sentenceGeneration++;
    translationRequestId++;
    translateAfterAI = null;
    currentWordSignId = null;
    speller?.reset();
    setStatus("");
    document.body.dataset.mode = mode;
    band = { signs: [], translation: null, translating: false, lastSignAt: 0, word: null };
    renderBand();
  }),
);

// Settings dialog
const settingsForm = el.settings.querySelector("form");

function syncSettingsForm() {
  for (const [key, value] of Object.entries(settings)) {
    const input = settingsForm.elements[key];
    if (input) input.value = value;
    const out = settingsForm.querySelector(`output[data-for="${key}"]`);
    if (out) out.textContent = key === "minConfidence" ? pct(value) : key.endsWith("Seconds") ? `${value} s` : String(value);
  }
}

settingsForm.addEventListener("input", (e) => {
  if (!e.target.name) return;
  settings[e.target.name] = Number(e.target.value);
  saveSettings();
  segmenter = makeSegmenter();
  syncSettingsForm();
});

$("btn-reset-settings").addEventListener("click", () => {
  settings = { ...DEFAULT_SETTINGS };
  saveSettings();
  segmenter = makeSegmenter();
  syncSettingsForm();
});

el.settingsBtn.addEventListener("click", () => {
  syncSettingsForm();
  el.settings.showModal();
});

init();

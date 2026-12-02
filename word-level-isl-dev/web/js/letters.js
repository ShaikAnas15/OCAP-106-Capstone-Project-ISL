// A–Z fingerspelling in the browser.
//
// The letter model is the MLP from backend/models/isl_model.joblib, exported to
// web/model/letters.json by scripts/export_letters.py. Features are a direct port of
// backend/recognition.py (hand_features / build_features) so the browser sees the
// same 126 values the model was trained on.

const LANDMARKS = 21;
const PER_HAND = LANDMARKS * 3;
const FEATURE_SIZE = PER_HAND * 2;
// MediaPipe joints used as (base, tip) of each finger, as in recognition.FINGER_JOINTS.
const FINGER_JOINTS = [[2, 4], [5, 8], [9, 12], [13, 16], [17, 20]];

const norm = (x, y) => Math.hypot(x, y);

/** Palm centre + five (base, tip) fingers -> 21 points in a stable order. */
function composeHandPoints(centre, fingers) {
  let ref = fingers[0];
  for (const f of fingers) {
    if (norm(f[1][0] - f[0][0], f[1][1] - f[0][1]) > norm(ref[1][0] - ref[0][0], ref[1][1] - ref[0][1])) ref = f;
  }
  let rx = ref[1][0] - centre[0];
  let ry = ref[1][1] - centre[1];
  const rn = Math.max(norm(rx, ry), 1e-6);
  rx /= rn;
  ry /= rn;
  const angle = ([, tip]) => {
    let dx = tip[0] - centre[0];
    let dy = tip[1] - centre[1];
    const dn = Math.max(norm(dx, dy), 1e-6);
    dx /= dn;
    dy /= dn;
    return Math.atan2(rx * dy - ry * dx, rx * dx + ry * dy);
  };
  const ordered = fingers.map((f) => ({ f, a: angle(f) })).sort((p, q) => p.a - q.a).map((p) => p.f);
  const points = [centre];
  for (const [base, tip] of ordered) {
    for (const step of [0, 1 / 3, 2 / 3, 1]) {
      points.push([base[0] + (tip[0] - base[0]) * step, base[1] + (tip[1] - base[1]) * step]);
    }
  }
  return points.slice(0, LANDMARKS);
}

/** Centre on the palm, scale to unit size, pad to 3-D: 63 values. */
function canonical(points) {
  let mx = 0;
  let my = 0;
  for (const [x, y] of points) {
    mx += x;
    my += y;
  }
  mx /= points.length;
  my /= points.length;
  let scale = 1e-6;
  for (const [x, y] of points) scale = Math.max(scale, norm(x - mx, y - my));
  const out = new Float32Array(PER_HAND);
  points.forEach(([x, y], i) => {
    out[i * 3] = (x - mx) / scale;
    out[i * 3 + 1] = (y - my) / scale;
  });
  return out;
}

/** One MediaPipe hand ([{x,y,z}] x 21) -> 63 features; aspect = frame width / height. */
export function handFeatures(landmarks, aspect) {
  const xy = landmarks.map((p) => [p.x * aspect, p.y]);
  let cx = 0;
  let cy = 0;
  for (const [x, y] of xy) {
    cx += x;
    cy += y;
  }
  const centre = [cx / xy.length, cy / xy.length];
  const fingers = FINGER_JOINTS.map(([b, t]) => [xy[b], xy[t]]);
  return canonical(composeHandPoints(centre, fingers));
}

/** Up to two hands [{landmarks, label}] -> 126 features, left-hand slot first. */
export function letterFeatures(hands, aspect) {
  const vec = new Float32Array(FEATURE_SIZE);
  const unlabeled = [];
  let left = false;
  let right = false;
  for (const hand of hands.slice(0, 2)) {
    if (hand.landmarks?.length !== LANDMARKS) continue;
    const feats = handFeatures(hand.landmarks, aspect);
    const label = String(hand.label ?? "").toLowerCase();
    if (label.startsWith("l")) {
      vec.set(feats, 0);
      left = true;
    } else if (label.startsWith("r")) {
      vec.set(feats, PER_HAND);
      right = true;
    } else unlabeled.push(feats);
  }
  for (const feats of unlabeled) {
    if (!left) {
      vec.set(feats, 0);
      left = true;
    } else if (!right) {
      vec.set(feats, PER_HAND);
      right = true;
    }
  }
  return vec;
}

export class LetterClassifier {
  static async load(url = "model/letters.json") {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`letter model: HTTP ${res.status}`);
    return new LetterClassifier(await res.json());
  }

  constructor(meta) {
    this.labels = meta.labels;
    this.layers = meta.layers.map((l) => ({
      weights: l.weights.map((row) => Float32Array.from(row)),
      bias: Float32Array.from(l.bias),
    }));
  }

  /** features: Float32Array(126) -> Float32Array of letter probabilities. */
  predict(features) {
    let h = features;
    this.layers.forEach((layer, li) => {
      const out = new Float32Array(layer.bias.length);
      for (let o = 0; o < out.length; o++) {
        const w = layer.weights[o];
        let s = layer.bias[o];
        for (let i = 0; i < w.length; i++) s += w[i] * h[i];
        out[o] = li < this.layers.length - 1 ? Math.max(0, s) : s;
      }
      h = out;
    });
    let max = -Infinity;
    for (const v of h) max = Math.max(max, v);
    let sum = 0;
    for (let i = 0; i < h.length; i++) {
      h[i] = Math.exp(h[i] - max);
      sum += h[i];
    }
    for (let i = 0; i < h.length; i++) h[i] /= sum;
    return h;
  }
}

// Same thresholds as backend/recognition.py identify_sequence.
export const DEFAULT_SPELLER = {
  smooth: 5, // frames averaged before calling a letter (radius 2)
  frameThreshold: 0.45,
  marginThreshold: 0.08,
  letterThreshold: 0.55,
  holdSeconds: 0.45, // a letter must be held this long to count
  wordGapSeconds: 1.0, // hands out of view this long ends the word
};

/**
 * Turns a stream of per-frame letter probabilities into letters and words.
 * A letter is emitted once while it is held; to repeat it (the two Ls in HELLO),
 * briefly move the hand out of view. Hands out of view for wordGapSeconds end the word.
 */
export class Speller {
  constructor(classifier, options = {}) {
    this.classifier = classifier;
    this.o = { ...DEFAULT_SPELLER, ...options };
    this.reset();
  }

  reset() {
    this.window = [];
    this.run = null; // {index, rows: Float32Array[], since}
    this.lastEmitted = null;
    this.letters = []; // [{letter, prob}]
    this.handsGoneAt = null;
    this.current = null; // {label, prob} for the live status
  }

  /** True while a word is being spelled (letters collected, not yet finished). */
  get active() {
    return this.letters.length > 0;
  }

  get word() {
    return this.letters.map((l) => l.letter).join("");
  }

  /**
   * hands: [{landmarks, label}] for one frame; aspect: width / height; t: seconds.
   * Returns {letter?: {letter, prob}, word?: {word, prob}}.
   */
  push(hands, aspect, t) {
    const events = {};
    if (!hands.length) {
      this.window = [];
      this.run = null;
      this.lastEmitted = null;
      this.current = null;
      if (this.handsGoneAt === null) this.handsGoneAt = t;
      if (this.letters.length && t - this.handsGoneAt >= this.o.wordGapSeconds) events.word = this.finishWord();
      return events;
    }
    this.handsGoneAt = null;

    this.window.push(this.classifier.predict(letterFeatures(hands, aspect)));
    while (this.window.length > this.o.smooth) this.window.shift();
    const avg = new Float32Array(this.window[0].length);
    for (const row of this.window) for (let i = 0; i < avg.length; i++) avg[i] += row[i] / this.window.length;

    let best = 0;
    let second = -1;
    for (let i = 1; i < avg.length; i++) {
      if (avg[i] > avg[best]) {
        second = best;
        best = i;
      } else if (second < 0 || avg[i] > avg[second]) second = i;
    }
    const prob = avg[best];
    const margin = prob - (second >= 0 ? avg[second] : 0);
    this.current = { label: this.classifier.labels[best], prob };
    if (prob < this.o.frameThreshold || margin < this.o.marginThreshold) {
      this.run = null;
      return events;
    }

    if (this.run?.index === best) this.run.rows.push(avg);
    else this.run = { index: best, rows: [avg], since: t };

    if (t - this.run.since >= this.o.holdSeconds && this.run.index !== this.lastEmitted) {
      // The whole held run votes, as in the backend.
      const mean = new Float32Array(avg.length);
      for (const row of this.run.rows) for (let i = 0; i < mean.length; i++) mean[i] += row[i] / this.run.rows.length;
      let winner = 0;
      for (let i = 1; i < mean.length; i++) if (mean[i] > mean[winner]) winner = i;
      this.lastEmitted = this.run.index;
      if (mean[winner] >= this.o.letterThreshold) {
        const letter = { letter: this.classifier.labels[winner], prob: mean[winner] };
        this.letters.push(letter);
        events.letter = letter;
      }
    }
    return events;
  }

  /** End the current word (e.g. at the end of a video). Returns {word, prob} or null. */
  finishWord() {
    if (!this.letters.length) return null;
    const result = {
      word: this.word,
      prob: this.letters.reduce((s, l) => s + l.prob, 0) / this.letters.length,
    };
    this.letters = [];
    this.lastEmitted = null;
    return result;
  }
}

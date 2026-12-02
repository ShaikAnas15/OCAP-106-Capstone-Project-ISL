"""Export the A-Z fingerspelling model (backend/models/isl_model.joblib) for the web app.

The letter model is a small scikit-learn MLP over the 126-value hand features built by
backend/recognition.py. Its weights are written to JSON so web/js/letters.js can run it
in the browser with no extra runtime.

    python scripts/export_letters.py                       # uses ../backend/models/isl_model.joblib
    python scripts/export_letters.py --model path/to/isl_model.joblib --out web/model/letters.json
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT.parent / "backend" / "models" / "isl_model.joblib"
DEFAULT_OUT = ROOT / "web" / "model" / "letters.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    model = joblib.load(args.model)
    if type(model).__name__ != "MLPClassifier":
        raise SystemExit(f"expected an MLPClassifier, got {type(model).__name__}")
    if model.activation != "relu" or model.out_activation_ != "softmax":
        raise SystemExit(f"unsupported activations: {model.activation} / {model.out_activation_}")

    layers = [
        {
            # weights stored as [out][in] so the browser does one dot product per output
            "weights": np.round(w.T, 6).tolist(),
            "bias": np.round(b, 6).tolist(),
        }
        for w, b in zip(model.coefs_, model.intercepts_)
    ]
    payload = {
        "labels": [str(c) for c in model.classes_],
        "feature_dim": int(model.n_features_in_),
        "activation": "relu",
        "layers": layers,
        "source": args.model.name,
    }

    # Self-check: a plain NumPy forward pass must reproduce sklearn's probabilities.
    rng = np.random.default_rng(0)
    x = rng.normal(size=(8, model.n_features_in_)).astype(np.float32)
    h = x
    for i, layer in enumerate(layers):
        h = h @ np.asarray(layer["weights"]).T + np.asarray(layer["bias"])
        if i < len(layers) - 1:
            h = np.maximum(h, 0)
    h = np.exp(h - h.max(axis=1, keepdims=True))
    h /= h.sum(axis=1, keepdims=True)
    err = float(np.abs(h - model.predict_proba(x)).max())
    if err > 1e-3:
        raise SystemExit(f"export check failed: max probability error {err:.2e}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"{len(payload['labels'])} letters, layers {[len(l['bias']) for l in layers]} -> {args.out} "
          f"({args.out.stat().st_size / 1024:.0f} KB, max error {err:.1e})")


if __name__ == "__main__":
    main()

"""Load a versioned model bundle and turn a validated input into a recommendation."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import joblib
import pandas as pd

from . import RAW_FEATURES
from .explain import Explainer
from .fuzzy import build_features

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def save_bundle(model, classes, feature_mode, metrics, models_dir=MODELS_DIR, stamp=None):
    models_dir = Path(models_dir)
    models_dir.mkdir(exist_ok=True)
    stamp = stamp or date.today().isoformat()
    path = models_dir / f"model-{stamp}.joblib"
    joblib.dump({"model": model, "classes": list(classes), "feature_mode": feature_mode}, path)
    (models_dir / f"model-{stamp}.metrics.json").write_text(json.dumps(metrics, indent=2, default=float) + "\n")
    (models_dir / "latest.json").write_text(json.dumps({"model": path.name}) + "\n")
    return path


class Recommender:
    def __init__(self, bundle_path):
        b = joblib.load(bundle_path)
        self.model, self.classes, self.feature_mode = b["model"], b["classes"], b["feature_mode"]
        self.version = Path(bundle_path).name
        self.explainer = Explainer(self.model)

    @classmethod
    def load_latest(cls, models_dir=MODELS_DIR):
        models_dir = Path(models_dir)
        name = json.loads((models_dir / "latest.json").read_text())["model"]
        return cls(models_dir / name)

    def recommend(self, values: dict, n_top=3, n_shap=3):
        row = pd.DataFrame([{k: values[k] for k in RAW_FEATURES}])
        X = build_features(row, self.feature_mode)
        proba = self.model.predict_proba(X)[0]
        order = proba.argsort()[::-1]
        best = int(order[0])
        contrib = self.explainer.contributions(X, best)
        feats = list(X.columns)
        top = sorted(range(len(feats)), key=lambda i: abs(contrib[i]), reverse=True)[:n_shap]
        return {
            "crop": self.classes[best],
            "confidence": round(float(proba[best]), 4),
            "top_3": [{"crop": self.classes[int(i)], "probability": round(float(proba[i]), 4)}
                      for i in order[:n_top]],
            "shap": [{"feature": feats[i], "value": round(float(X.iloc[0, i]), 4),
                      "contribution": round(float(contrib[i]), 4)} for i in top],
            "model_version": self.version,
        }

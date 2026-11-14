"""Train the serving model chosen by CV (results/headline.json) and save a versioned bundle.

    python scripts/train.py [--stamp YYYY-MM-DD]

The model is fit on the 80% training split only, so the metrics stored next to it (held-out test
accuracy / macro-F1) describe exactly this artifact. It is the best *tree* model by CV macro-F1,
because the API explains predictions with SHAP TreeExplainer.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402

from crop_reco import TARGET, data, evaluation as ev  # noqa: E402
from crop_reco.fuzzy import build_features  # noqa: E402
from crop_reco.models import make_model  # noqa: E402
from crop_reco.serving import save_bundle  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--stamp")
args = ap.parse_args()

head = json.loads((data.ROOT / "results" / "headline.json").read_text())["best_tree_model"]
name, mode = head["model"], head["features"]
df = data.load_csv(data.find_original())
classes = sorted(df[TARGET].unique())
train, test = data.split(df)
model = make_model(name).fit(build_features(train, mode), ev.encode(train[TARGET], classes))
pred = model.predict(build_features(test, mode))
y = ev.encode(test[TARGET], classes)
metrics = dict(model=name, features=mode, trained_on_rows=len(train), test_rows=len(test),
               test_accuracy=float(accuracy_score(y, pred)),
               test_macro_f1=float(f1_score(y, pred, average="macro")),
               selection="best tree model by 5-fold CV macro-F1 on the training split (results/headline.json)")
print(save_bundle(model, classes, mode, metrics, stamp=args.stamp), metrics)

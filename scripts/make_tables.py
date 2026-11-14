"""Render results/*.csv|json into markdown tables (results/tables.md). Usage: python scripts/make_tables.py"""
import json
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parent.parent / "results"
NAMES = {"logistic_regression": "Logistic Regression", "random_forest": "Random Forest",
         "xgboost": "XGBoost", "knn": "KNN"}
ORDER = list(NAMES)
pc = lambda x: f"{100 * x:.2f}%"
pt = lambda x: f"{100 * x:+.2f}"
out = []

s = pd.read_csv(R / "cv_summary.csv")
out.append("### CV (5-fold stratified, training split, 1,760 rows): mean ± std over folds\n")
out.append("| Model | Features | Accuracy | Macro-F1 |\n|---|---|---|---|")
for m in ORDER:
    for f in ("raw", "raw+fuzzy", "fuzzy"):
        r = s[(s.model == m) & (s.features == f)].iloc[0]
        out.append(f"| {NAMES[m]} | {f} | {pc(r.acc_mean)} ± {100*r.acc_std:.2f} | {pc(r.f1_mean)} ± {100*r.f1_std:.2f} |")

for fname, title in (("ablation_cv5.csv", "5-fold"), ("ablation_repeated5x3.csv", "5-fold x 3 repeats (15 folds)")):
    a = pd.read_csv(R / fname).set_index("model")
    out.append(f"\n### Ablation, {title}: macro-F1 (raw+fuzzy minus raw), percentage points, mean ± std of paired fold differences\n")
    out.append("| Model | Δ macro-F1 (pts) | Folds better / worse (of n) |\n|---|---|---|")
    for m in ORDER:
        r = a.loc[m]
        out.append(f"| {NAMES[m]} | {pt(r.f1_diff_mean)} ± {100*r.f1_diff_std:.2f} | {int(r.folds_improved)} / {int(r.folds_worse)} (of {int(r.n_folds)}) |")

t = pd.read_csv(R / "test_results.csv")
lift = {d["model"]: d for d in json.loads((R / "test_fuzzy_lift.json").read_text())}
out.append("\n### Held-out test set (440 rows, scored once): accuracy / macro-F1\n")
out.append("| Model | raw | raw+fuzzy | fuzzy only | Δ macro-F1 raw+fuzzy − raw (pts, 95% bootstrap CI) |\n|---|---|---|---|---|")
for m in ORDER:
    cells = []
    for f in ("raw", "raw+fuzzy", "fuzzy"):
        r = t[(t.model == m) & (t.features == f)].iloc[0]
        cells.append(f"{pc(r.test_accuracy)} / {r.test_macro_f1:.4f}")
    l = lift[m]
    lo, hi = l["f1_lift_ci95"]
    out.append(f"| {NAMES[m]} | {' | '.join(cells)} | {pt(l['f1_lift'])} [{100*lo:+.2f}, {100*hi:+.2f}] |")

h = json.loads((R / "headline.json").read_text())["best_overall"]
out.append(f"\n**CV-selected model:** {NAMES[h['model']]} on `{h['features']}` features (CV macro-F1 {pc(h['cv_macro_f1_mean'])}); "
           f"test accuracy {pc(h['test_accuracy'])} (95% CI {pc(h['accuracy_ci95'][0])}–{pc(h['accuracy_ci95'][1])}), "
           f"test macro-F1 {h['test_macro_f1']:.4f} (95% CI {h['macro_f1_ci95'][0]:.4f}–{h['macro_f1_ci95'][1]:.4f}).")
(R / "tables.md").write_text("\n".join(out) + "\n")
print("\n".join(out))

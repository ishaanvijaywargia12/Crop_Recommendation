"""Run the honest evaluation. Usage (from project root, after `source scripts/dev_env.sh`):

    python scripts/evaluate.py cv        # needs the ORIGINAL Crop_recommendation.csv; writes results/
    python scripts/evaluate.py leakage   # reproduces the old inflated number on the augmented file
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold, train_test_split  # noqa: E402

from crop_reco import TARGET  # noqa: E402
from crop_reco import data, evaluation as ev  # noqa: E402
from crop_reco.fuzzy import build_features  # noqa: E402
from crop_reco.models import MODEL_NAMES, SEED, make_model  # noqa: E402

ROOT = data.ROOT


def write_json(path: Path, obj):
    path.write_text(json.dumps(obj, indent=2, default=float) + "\n")


def run_cv(args):
    path = Path(args.data) if args.data else data.find_original()
    out = Path(args.out_dir) if args.out_dir else ROOT / "results"
    if args.data and not args.out_dir:
        sys.exit("--data override requires --out-dir (never overwrite results/ with non-original data)")
    out.mkdir(parents=True, exist_ok=True)
    df = data.load_csv(path)
    classes = sorted(df[TARGET].unique())
    summary_data = dict(source=str(path.name), rows=len(df), n_classes=len(classes),
                        rows_per_class_min=int(df[TARGET].value_counts().min()),
                        rows_per_class_max=int(df[TARGET].value_counts().max()),
                        exact_duplicate_rows=int(df.duplicated().sum()),
                        missing_values=int(df.isna().sum().sum()))
    train, test = data.split(df)
    summary_data.update(train_rows=len(train), test_rows=len(test), seed=SEED, test_size=data.TEST_SIZE)
    # Any exact feature overlap between train and test (should be ~0 on the original file)
    feats = data.RAW_FEATURES
    overlap = test.merge(train.drop_duplicates(feats)[feats], on=feats, how="inner")
    summary_data["test_rows_with_exact_feature_match_in_train"] = int(len(overlap))
    write_json(out / "data_summary.json", summary_data)
    print(summary_data)

    # ---- model selection / ablation: 5-fold CV on the TRAINING split only ----
    folds = ev.cv_scores(train, classes, n_splits=5, repeats=1)
    folds.to_csv(out / "cv_folds.csv", index=False)
    summary = ev.summarize_cv(folds)
    summary.to_csv(out / "cv_summary.csv", index=False)
    abl = ev.ablation(folds)
    abl.to_csv(out / "ablation_cv5.csv", index=False)
    print(summary.to_string(index=False)), print(abl.to_string(index=False))

    # robustness: same ablation with 5 x 3 repeated stratified CV (15 folds)
    rep = ev.cv_scores(train, classes, n_splits=5, repeats=3)
    rep.to_csv(out / "cv_folds_repeated5x3.csv", index=False)
    ev.ablation(rep).to_csv(out / "ablation_repeated5x3.csv", index=False)

    # ---- selection rule (CV macro-F1 only) ----
    (best_m, best_f), (tree_m, tree_f) = ev.select(summary)

    # ---- held-out test set, scored once ----
    preds = ev.fit_and_predict_test(train, test, classes)
    yte = ev.encode(test[TARGET], classes)
    rows = []
    for (name, mode), p in preds.items():
        acc = accuracy_score(yte, p)
        f1 = f1_score(yte, p, average="macro")
        rows.append(dict(model=name, features=mode, test_accuracy=acc, test_macro_f1=f1))
    test_df = pd.DataFrame(rows)
    # paired lift on test (raw+fuzzy minus raw) with bootstrap CI over test rows
    lift = []
    for name in MODEL_NAMES:
        ci = ev.bootstrap_ci(yte, preds[(name, "raw+fuzzy")], preds[(name, "raw")])
        a = test_df[(test_df.model == name) & (test_df.features == "raw+fuzzy")].iloc[0]
        b = test_df[(test_df.model == name) & (test_df.features == "raw")].iloc[0]
        lift.append(dict(model=name, f1_lift=a.test_macro_f1 - b.test_macro_f1,
                         f1_lift_ci95=ci["macro_f1_ci95"], acc_lift=a.test_accuracy - b.test_accuracy,
                         acc_lift_ci95=ci["accuracy_ci95"]))
    test_df.to_csv(out / "test_results.csv", index=False)
    write_json(out / "test_fuzzy_lift.json", lift)

    headline = dict(selection_rule="max CV macro-F1 (5-fold, training split only), features in {raw, raw+fuzzy}",
                    best_overall=dict(model=best_m, features=best_f),
                    best_tree_model=dict(model=tree_m, features=tree_f))
    for key, (m, f) in (("best_overall", (best_m, best_f)), ("best_tree_model", (tree_m, tree_f))):
        p = preds[(m, f)]
        headline[key].update(
            cv_macro_f1_mean=float(summary[(summary.model == m) & (summary.features == f)].f1_mean.iloc[0]),
            test_accuracy=float(accuracy_score(yte, p)), test_macro_f1=float(f1_score(yte, p, average="macro")),
            **ev.bootstrap_ci(yte, p))
    write_json(out / "headline.json", headline)
    write_json(out / "run_info.json", dict(python=platform.python_version(), numpy=np.__version__,
                                          pandas=pd.__version__, command=" ".join(sys.argv)))
    print(test_df.to_string(index=False)), print(json.dumps(headline, indent=2))


def run_leakage(args):
    """Reproduce the notebook's setup: random split of the 21x augmented file. Shows the inflation."""
    path = Path(args.data) if args.data else ROOT / "Augmented_Crop_recommendation.csv"
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    df = data.load_csv(path)
    classes = sorted(df[TARGET].unique())
    y = ev.encode(df[TARGET], classes)
    X = build_features(df, "raw")
    tr, te = train_test_split(np.arange(len(df)), test_size=0.2, stratify=y, random_state=SEED)
    rf = make_model("random_forest").fit(X.iloc[tr], y[tr])
    p = rf.predict(X.iloc[te])
    feats = data.RAW_FEATURES
    dup = df.iloc[te].merge(df.iloc[tr].drop_duplicates(feats)[feats], on=feats, how="inner")
    # nearest-neighbour closeness in standardised space (how near-copied are test rows?)
    mu, sd = X.iloc[tr].mean(), X.iloc[tr].std()
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=1).fit(((X.iloc[tr] - mu) / sd).to_numpy())
    dist, _ = nn.kneighbors(((X.iloc[te] - mu) / sd).to_numpy())
    res = dict(file=path.name, rows=len(df), split="random stratified 80/20, seed 42 (as in the old notebook)",
               model="RandomForest(300)", test_accuracy=float(accuracy_score(y[te], p)),
               test_macro_f1=float(f1_score(y[te], p, average="macro")),
               test_rows_with_exact_feature_match_in_train=int(len(dup)),
               share_exact_match=float(len(dup) / len(te)),
               median_nn_dist_std_units=float(np.median(dist)), p90_nn_dist_std_units=float(np.percentile(dist, 90)))
    write_json(out / "leakage_demo.json", res)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cv", "leakage"])
    ap.add_argument("--data")
    ap.add_argument("--out-dir")
    a = ap.parse_args()
    run_cv(a) if a.cmd == "cv" else run_leakage(a)

"""Leakage-free evaluation: split first, CV only on the training part, test set touched once."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

from . import TARGET
from .fuzzy import build_features
from .models import MODEL_NAMES, SEED, TREE_MODELS, make_model

MODES = ("raw", "raw+fuzzy", "fuzzy")


def encode(labels: pd.Series, classes):
    idx = {c: i for i, c in enumerate(classes)}
    return labels.map(idx).to_numpy()


def _scores(y_true, y_pred):
    return accuracy_score(y_true, y_pred), f1_score(y_true, y_pred, average="macro")


def cv_scores(train: pd.DataFrame, classes, n_splits=5, repeats=1, seed=SEED) -> pd.DataFrame:
    """Per-fold accuracy / macro-F1 for every model x feature mode, on identical folds."""
    y = encode(train[TARGET], classes)
    if repeats == 1:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    else:
        cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=repeats, random_state=seed)
    folds = list(cv.split(train, y))
    rows = []
    for mode in MODES:
        X = build_features(train, mode)
        for name in MODEL_NAMES:
            for i, (tr, va) in enumerate(folds):
                model = make_model(name, seed).fit(X.iloc[tr], y[tr])
                acc, f1 = _scores(y[va], model.predict(X.iloc[va]))
                rows.append(dict(model=name, features=mode, fold=i, accuracy=acc, macro_f1=f1))
    return pd.DataFrame(rows)


def summarize_cv(folds: pd.DataFrame) -> pd.DataFrame:
    g = folds.groupby(["model", "features"])
    out = g.agg(acc_mean=("accuracy", "mean"), acc_std=("accuracy", "std"),
                f1_mean=("macro_f1", "mean"), f1_std=("macro_f1", "std"),
                n_folds=("fold", "count")).reset_index()
    return out


def ablation(folds: pd.DataFrame) -> pd.DataFrame:
    """Paired per-fold macro-F1 / accuracy difference: (raw+fuzzy) minus raw, same folds."""
    rows = []
    for name in MODEL_NAMES:
        a = folds[(folds.model == name) & (folds.features == "raw")].sort_values("fold")
        b = folds[(folds.model == name) & (folds.features == "raw+fuzzy")].sort_values("fold")
        d_f1 = b.macro_f1.to_numpy() - a.macro_f1.to_numpy()
        d_acc = b.accuracy.to_numpy() - a.accuracy.to_numpy()
        rows.append(dict(model=name, n_folds=len(d_f1),
                         f1_diff_mean=d_f1.mean(), f1_diff_std=d_f1.std(ddof=1),
                         acc_diff_mean=d_acc.mean(), acc_diff_std=d_acc.std(ddof=1),
                         folds_improved=int((d_f1 > 0).sum()), folds_worse=int((d_f1 < 0).sum())))
    return pd.DataFrame(rows)


def select(summary: pd.DataFrame):
    """Selection uses CV macro-F1 only. Returns (best overall, best tree model) as (model, features)."""
    s = summary[summary.features != "fuzzy"].sort_values("f1_mean", ascending=False)
    best = s.iloc[0]
    best_tree = s[s.model.isin(TREE_MODELS)].iloc[0]
    return (best.model, best.features), (best_tree.model, best_tree.features)


def fit_and_predict_test(train, test, classes, seed=SEED):
    """Fit every model x mode on the full training split; predict the held-out test split once."""
    ytr = encode(train[TARGET], classes)
    preds = {}
    for mode in MODES:
        Xtr, Xte = build_features(train, mode), build_features(test, mode)
        for name in MODEL_NAMES:
            preds[(name, mode)] = make_model(name, seed).fit(Xtr, ytr).predict(Xte)
    return preds


def bootstrap_ci(y_true, pred_a, pred_b=None, n=2000, seed=SEED):
    """95% bootstrap CI over test rows for macro-F1 / accuracy of pred_a (or of a-minus-b if pred_b given)."""
    rng = np.random.default_rng(seed)
    N = len(y_true)
    acc, f1 = [], []
    for _ in range(n):
        i = rng.integers(0, N, N)
        a_acc, a_f1 = _scores(y_true[i], pred_a[i])
        if pred_b is not None:
            b_acc, b_f1 = _scores(y_true[i], pred_b[i])
            a_acc, a_f1 = a_acc - b_acc, a_f1 - b_f1
        acc.append(a_acc), f1.append(a_f1)
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return dict(accuracy_ci95=q(acc), macro_f1_ci95=q(f1))

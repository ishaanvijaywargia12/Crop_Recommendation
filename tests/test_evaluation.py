import numpy as np

from crop_reco import TARGET
from crop_reco import data, evaluation as ev
from crop_reco.models import MODEL_NAMES


def test_split_is_stratified_disjoint_and_80_20(df):
    train, test = data.split(df)
    assert len(train) + len(test) == len(df)
    assert abs(len(test) / len(df) - 0.2) < 0.02
    assert set(train.index).isdisjoint(test.index)
    assert train[TARGET].value_counts().nunique() <= 2          # classes stay balanced


def test_split_is_deterministic(df):
    a, _ = data.split(df)
    b, _ = data.split(df)
    assert list(a.index) == list(b.index)


def test_cv_uses_identical_folds_and_ablation_pairs(df):
    train, _ = data.split(df)
    classes = sorted(df[TARGET].unique())
    folds = ev.cv_scores(train, classes, n_splits=3)
    assert set(folds.model) == set(MODEL_NAMES) and set(folds.features) == set(ev.MODES)
    assert folds.groupby(["model", "features"]).size().nunique() == 1
    ab = ev.ablation(folds)
    assert len(ab) == len(MODEL_NAMES) and (ab.n_folds == 3).all()
    s = ev.summarize_cv(folds)
    (best, _), (tree, _) = ev.select(s)
    assert tree in ("random_forest", "xgboost")


def test_bootstrap_ci_brackets_point_estimate():
    y = np.array([0, 1] * 50)
    p = y.copy()
    p[:10] = 1 - p[:10]
    ci = ev.bootstrap_ci(y, p, n=200)
    lo, hi = ci["accuracy_ci95"]
    assert lo <= 0.9 <= hi

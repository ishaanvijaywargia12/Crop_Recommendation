from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SEED = 42
TREE_MODELS = ("random_forest", "xgboost")
MODEL_NAMES = ("logistic_regression", "random_forest", "xgboost", "knn")


def make_model(name: str, seed: int = SEED):
    """Fixed, untuned hyper-parameters (library defaults except where noted). Targets must be ints."""
    if name == "logistic_regression":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1)
    if name == "xgboost":
        return XGBClassifier(
            n_estimators=300, learning_rate=0.1, max_depth=6, objective="multi:softprob",
            tree_method="hist", random_state=seed, n_jobs=4, verbosity=0,
        )
    if name == "knn":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
    raise ValueError(f"unknown model: {name}")

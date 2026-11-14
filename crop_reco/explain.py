"""Per-prediction SHAP explanations from a fitted tree model."""
from __future__ import annotations

import numpy as np
import shap


class Explainer:
    def __init__(self, model):
        self.model = model
        self.tree = shap.TreeExplainer(model)

    def contributions(self, X, class_index: int):
        """SHAP values of one row for one class, as a 1-D array aligned with X's columns."""
        sv = self.tree.shap_values(X)
        if isinstance(sv, list):          # older shap: list of (n_rows, n_features) per class
            return np.asarray(sv[class_index])[0]
        sv = np.asarray(sv)               # newer shap: (n_rows, n_features, n_classes)
        return sv[0, :, class_index]

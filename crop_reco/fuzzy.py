"""Fuzzy 'comfort' feature layer built with scikit-fuzzy.

For each of the 7 raw inputs we define three fuzzy sets (low / optimal / high) as trapezoids over
a fixed universe of discourse. The feature is the membership degree in "optimal" (0 = hostile,
1 = fully comfortable). The ranges are generic agronomic heuristics fixed *before* any model was
evaluated; nothing here is fitted to data, so the layer cannot leak information across a split.
See docs/method.md.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import skfuzzy as fuzz

from . import RAW_FEATURES

# name: (universe_min, universe_max, (a, b, c, d)) where
#   low     = trapmf [min, min, a, b]   (1 below a, falls to 0 at b)
#   optimal = trapmf [a, b, c, d]       (rises a->b, flat b->c, falls c->d)
#   high    = trapmf [c, d, max, max]   (0 below c, rises to 1 at d)
SPECS = {
    "N": (0.0, 150.0, (20.0, 40.0, 100.0, 120.0)),
    "P": (0.0, 150.0, (15.0, 30.0, 80.0, 100.0)),
    "K": (0.0, 210.0, (20.0, 40.0, 100.0, 130.0)),
    "temperature": (0.0, 50.0, (14.0, 20.0, 30.0, 36.0)),
    "humidity": (0.0, 100.0, (40.0, 55.0, 85.0, 95.0)),
    "ph": (0.0, 14.0, (5.5, 6.0, 7.5, 8.0)),
    "rainfall": (0.0, 350.0, (40.0, 80.0, 200.0, 260.0)),
}

FUZZY_FEATURES = [
    "n_comfort",
    "p_comfort",
    "k_comfort",
    "temp_comfort",
    "humidity_comfort",
    "ph_comfort",
    "rain_comfort",
]
_FEATURE_FOR = dict(zip(RAW_FEATURES, FUZZY_FEATURES))
assert list(SPECS) == RAW_FEATURES and len(FUZZY_FEATURES) == 7


def _universe(name: str) -> np.ndarray:
    lo, hi, _ = SPECS[name]
    return np.linspace(lo, hi, 2001)


def membership_functions(name: str) -> dict:
    """Return {'universe', 'low', 'optimal', 'high'} membership arrays for one raw input."""
    lo, hi, (a, b, c, d) = SPECS[name]
    x = _universe(name)
    return {
        "universe": x,
        "low": fuzz.trapmf(x, [lo, lo, a, b]),
        "optimal": fuzz.trapmf(x, [a, b, c, d]),
        "high": fuzz.trapmf(x, [c, d, hi, hi]),
    }


def comfort(name: str, values) -> np.ndarray:
    """Degree (0-1) to which `values` belong to the 'optimal' set of `name` (exact trapezoid, no grid)."""
    _, _, abcd = SPECS[name]
    return np.asarray(fuzz.trapmf(np.asarray(values, dtype=float), list(abcd)), dtype=float)


def fuzzy_features(df: pd.DataFrame) -> pd.DataFrame:
    """The 7 comfort features for a frame holding the raw inputs. Stateless (no fitting)."""
    out = {_FEATURE_FOR[n]: comfort(n, df[n].to_numpy()) for n in RAW_FEATURES}
    return pd.DataFrame(out, index=df.index)


def build_features(df: pd.DataFrame, mode: str = "raw") -> pd.DataFrame:
    """mode: 'raw' (7 inputs), 'raw+fuzzy' (7 + 7 comfort features) or 'fuzzy' (7 comfort only)."""
    raw = df[RAW_FEATURES]
    if mode == "raw":
        return raw.copy()
    fz = fuzzy_features(df)
    if mode == "raw+fuzzy":
        return pd.concat([raw, fz], axis=1)
    if mode == "fuzzy":
        return fz
    raise ValueError(f"unknown feature mode: {mode}")

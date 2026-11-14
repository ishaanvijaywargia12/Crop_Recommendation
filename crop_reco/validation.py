"""Input validation for the API. Ranges = observed range of the original dataset, widened a bit."""
from __future__ import annotations

from . import RAW_FEATURES

# (min, max) accepted for each input
RANGES = {
    "N": (0.0, 200.0),
    "P": (0.0, 200.0),
    "K": (0.0, 300.0),
    "temperature": (0.0, 50.0),
    "humidity": (0.0, 100.0),
    "ph": (0.0, 14.0),
    "rainfall": (0.0, 400.0),
}
assert list(RANGES) == RAW_FEATURES


def validate(payload):
    """Return (clean_values_dict, errors_list). Unknown keys are ignored; booleans/strings rejected."""
    errors = []
    if not isinstance(payload, dict):
        return {}, ["request body must be a JSON object"]
    clean = {}
    for name, (lo, hi) in RANGES.items():
        if name not in payload:
            errors.append(f"missing field: {name}")
            continue
        v = payload[name]
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            errors.append(f"{name} must be a number")
            continue
        v = float(v)
        if v != v or v in (float("inf"), float("-inf")):
            errors.append(f"{name} must be finite")
        elif not lo <= v <= hi:
            errors.append(f"{name} must be between {lo:g} and {hi:g}")
        else:
            clean[name] = v
    return clean, errors

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from . import RAW_FEATURES, TARGET

ROOT = Path(__file__).resolve().parent.parent
ORIGINAL_CANDIDATES = [ROOT / "Crop_recommendation.csv", ROOT / "data" / "Crop_recommendation.csv"]
SEED = 42
TEST_SIZE = 0.2


def find_original() -> Path:
    for p in ORIGINAL_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError(
        "Original Kaggle file Crop_recommendation.csv not found in the project folder "
        "(Kaggle: atharvaingle/crop-recommendation-dataset). Evaluation needs it."
    )


def load_csv(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = set(RAW_FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    return df[RAW_FEATURES + [TARGET]].reset_index(drop=True)


def split(df: pd.DataFrame, seed: int = SEED, test_size: float = TEST_SIZE):
    """Stratified 80/20 split. Done on the *original* rows, before any augmentation."""
    return train_test_split(df, test_size=test_size, stratify=df[TARGET], random_state=seed)

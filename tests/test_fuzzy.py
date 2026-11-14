import numpy as np
import pandas as pd
import pytest

from crop_reco import RAW_FEATURES
from crop_reco.fuzzy import FUZZY_FEATURES, SPECS, build_features, comfort, fuzzy_features, membership_functions


def test_seven_features_named_and_bounded(df):
    f = fuzzy_features(df)
    assert list(f.columns) == FUZZY_FEATURES and len(FUZZY_FEATURES) == 7
    assert f.to_numpy().min() >= 0.0 and f.to_numpy().max() <= 1.0
    assert not f.isna().any().any()


@pytest.mark.parametrize("name,value,expected", [
    ("ph", 6.5, 1.0), ("ph", 6.0, 1.0), ("ph", 7.5, 1.0),
    ("ph", 5.75, 0.5), ("ph", 5.5, 0.0), ("ph", 4.0, 0.0), ("ph", 9.0, 0.0),
    ("rainfall", 500.0, 0.0), ("rainfall", 120.0, 1.0), ("temperature", 25.0, 1.0),
])
def test_known_memberships(name, value, expected):
    assert comfort(name, [value])[0] == pytest.approx(expected, abs=1e-3)


@pytest.mark.parametrize("name", RAW_FEATURES)
def test_low_optimal_high_form_a_partition(name):
    mf = membership_functions(name)
    total = mf["low"] + mf["optimal"] + mf["high"]
    assert np.allclose(total, 1.0)
    lo, hi, _ = SPECS[name]
    assert mf["optimal"][0] == 0 and mf["optimal"][-1] == 0


def test_features_are_stateless_row_wise(df):
    full = fuzzy_features(df)
    one = fuzzy_features(df.iloc[[5]])
    assert np.allclose(full.iloc[5].to_numpy(), one.iloc[0].to_numpy())


def test_build_features_modes(df):
    assert build_features(df, "raw").shape[1] == 7
    assert build_features(df, "raw+fuzzy").shape[1] == 14
    assert list(build_features(df, "fuzzy").columns) == FUZZY_FEATURES
    with pytest.raises(ValueError):
        build_features(df, "nope")

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from crop_reco import RAW_FEATURES, TARGET  # noqa: E402
from crop_reco.fuzzy import build_features  # noqa: E402
from crop_reco.models import make_model  # noqa: E402
from crop_reco.serving import Recommender, save_bundle  # noqa: E402

CENTRES = {  # three crops with clearly different conditions (synthetic, for wiring tests only)
    "rice": [90, 45, 40, 23, 82, 6.5, 220],
    "apple": [20, 130, 200, 22, 92, 5.9, 110],
    "chickpea": [40, 68, 80, 18, 17, 7.3, 80],
}


def synthetic(n_per_class=60, seed=0):
    rng = np.random.default_rng(seed)
    scale = np.array([8, 8, 8, 1.5, 3, 0.2, 15])
    rows = []
    for crop, c in CENTRES.items():
        x = rng.normal(c, scale, size=(n_per_class, 7))
        d = pd.DataFrame(x, columns=RAW_FEATURES)
        d[TARGET] = crop
        rows.append(d)
    df = pd.concat(rows, ignore_index=True)
    df[["N", "P", "K"]] = df[["N", "P", "K"]].clip(lower=0)
    df["humidity"] = df["humidity"].clip(0, 100)
    return df


@pytest.fixture(scope="session")
def df():
    return synthetic()


@pytest.fixture(scope="session")
def recommender(tmp_path_factory, df):
    classes = sorted(df[TARGET].unique())
    y = df[TARGET].map({c: i for i, c in enumerate(classes)}).to_numpy()
    model = make_model("random_forest").fit(build_features(df, "raw+fuzzy"), y)
    d = tmp_path_factory.mktemp("models")
    save_bundle(model, classes, "raw+fuzzy", {"note": "test"}, models_dir=d, stamp="test")
    return Recommender.load_latest(d)


class FakeForum:
    def __init__(self):
        self.items = [{"_id": "1", "title": "Hello", "content": "World", "comments": [],
                       "created_at": "2024-01-01T00:00:00"}]
        self.comments = []

    def posts(self):
        return self.items

    def add_post(self, title, content):
        self.items.append({"_id": "2", "title": title, "content": content, "comments": [], "created_at": "x"})

    def add_comment(self, post_id, comment):
        self.comments.append((post_id, comment))
        return True


@pytest.fixture()
def client(recommender):
    from app import create_app
    app = create_app(recommender=recommender, forum=FakeForum())
    app.config["TESTING"] = True
    return app.test_client()

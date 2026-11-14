# AI Crop Recommendation (fuzzy comfort features, SHAP explanations)

Recommends one of 22 crops from soil (N, P, K, pH) and climate (temperature, humidity, rainfall) inputs. Flask web app + REST API with per-prediction SHAP explanations and a MongoDB farmer forum.

**Live link:** not deployed yet (Render blueprint is prepared in `render.yaml`; steps in [RESULTS.md](RESULTS.md)).

## Why the numbers changed

The original notebook reported 99.89% accuracy, but on a file where the 2,200 real rows were augmented ~21x and split *randomly*: near-copies of a row landed in both train and test. Re-running that setup gives 99.89% again, with 7.2% of test rows exactly present in train (`results/leakage_demo.json`). The notebook and `crop_recommendation_project.py` are kept as **legacy**; the results below replace them.

## Evaluation protocol (no leakage)

1. Start from the original 2,200-row Kaggle `Crop_recommendation.csv` (22 crops × 100).
2. Stratified 80/20 split first (seed 42): 1,760 train / 440 test. No augmentation anywhere.
3. Model and feature-set selection: stratified 5-fold CV on the training split only (accuracy and macro-F1).
4. The 440-row test set is scored once; nothing is selected on it.

## Fuzzy comfort features

Seven features (`n_comfort`, `p_comfort`, `k_comfort`, `temp_comfort`, `humidity_comfort`, `ph_comfort`, `rain_comfort`): each input's membership in an "optimal" fuzzy set (scikit-fuzzy trapezoids over fixed agronomic-heuristic ranges, not fitted to data). Details: [docs/method.md](docs/method.md).

![membership functions](docs/membership_functions.png)

## Results (model × with/without fuzzy)

#### CV (5-fold stratified, training split, 1,760 rows): mean ± std over folds

| Model | Features | Accuracy | Macro-F1 |
|---|---|---|---|
| Logistic Regression | raw | 96.82% ± 0.74 | 96.78% ± 0.76 |
| Logistic Regression | raw+fuzzy | 98.01% ± 0.67 | 97.99% ± 0.67 |
| Logistic Regression | fuzzy | 80.85% ± 1.46 | 80.41% ± 1.52 |
| Random Forest | raw | 99.38% ± 0.62 | 99.37% ± 0.62 |
| Random Forest | raw+fuzzy | 99.20% ± 0.62 | 99.20% ± 0.62 |
| Random Forest | fuzzy | 87.90% ± 1.74 | 87.86% ± 1.72 |
| XGBoost | raw | 99.20% ± 0.37 | 99.20% ± 0.37 |
| XGBoost | raw+fuzzy | 99.20% ± 0.31 | 99.20% ± 0.31 |
| XGBoost | fuzzy | 86.70% ± 2.04 | 86.68% ± 1.98 |
| KNN | raw | 96.53% ± 1.35 | 96.50% ± 1.39 |
| KNN | raw+fuzzy | 96.53% ± 1.34 | 96.45% ± 1.44 |
| KNN | fuzzy | 79.83% ± 0.85 | 79.32% ± 1.08 |

#### Ablation, 5-fold: macro-F1 (raw+fuzzy minus raw), percentage points, mean ± std of paired fold differences

| Model | Δ macro-F1 (pts) | Folds better / worse (of n) |
|---|---|---|
| Logistic Regression | +1.21 ± 0.68 | 5 / 0 (of 5) |
| Random Forest | -0.17 ± 0.16 | 0 / 3 (of 5) |
| XGBoost | -0.00 ± 0.20 | 1 / 1 (of 5) |
| KNN | -0.05 ± 0.81 | 2 / 3 (of 5) |

#### Ablation, 5-fold x 3 repeats (15 folds): macro-F1 (raw+fuzzy minus raw), percentage points, mean ± std of paired fold differences

| Model | Δ macro-F1 (pts) | Folds better / worse (of n) |
|---|---|---|
| Logistic Regression | +0.99 ± 0.79 | 14 / 1 (of 15) |
| Random Forest | -0.21 ± 0.32 | 0 / 7 (of 15) |
| XGBoost | -0.00 ± 0.22 | 4 / 4 (of 15) |
| KNN | -0.35 ± 0.90 | 5 / 10 (of 15) |

#### Held-out test set (440 rows, scored once): accuracy / macro-F1

| Model | raw | raw+fuzzy | fuzzy only | Δ macro-F1 raw+fuzzy − raw (pts, 95% bootstrap CI) |
|---|---|---|---|---|
| Logistic Regression | 97.27% / 0.9725 | 98.18% / 0.9817 | 79.77% / 0.7961 | +0.92 [-0.63, +2.62] |
| Random Forest | 99.32% / 0.9932 | 99.32% / 0.9932 | 87.05% / 0.8708 | +0.00 [-0.66, +0.67] |
| XGBoost | 98.86% / 0.9885 | 99.09% / 0.9908 | 84.55% / 0.8455 | +0.23 [+0.00, +0.79] |
| KNN | 97.95% / 0.9793 | 95.91% / 0.9576 | 80.00% / 0.7969 | -2.17 [-3.81, -0.70] |

**CV-selected model:** Random Forest on `raw` features (CV macro-F1 99.37%); test accuracy 99.32% (95% CI 98.41%–100.00%), test macro-F1 0.9932 (95% CI 0.9846–1.0000).


Reading: honest accuracy is ~99% for tree models on this (easy, in-distribution) dataset. The fuzzy features did **not** improve the tree models; they help logistic regression by about 1 point. The served model is the CV-selected Random Forest on the 7 raw inputs. Full write-up, caveats and the commands behind every number: [RESULTS.md](RESULTS.md).

## API

```bash
curl -X POST http://localhost:8000/api/recommend -H 'Content-Type: application/json' \
  -d '{"N":90,"P":42,"K":43,"temperature":20.9,"humidity":82,"ph":6.5,"rainfall":203}'
```

Returns `{crop, confidence, top_3: [{crop, probability}], shap: [{feature, value, contribution}] (top 3 features), model_version}`. Out-of-range or missing inputs return HTTP 422 `{error: "validation_failed", details: [...]}`; a non-JSON body returns 400. `GET /healthz` reports the loaded model version. The existing pages (`/`, `/farming-practices`, form `POST /predict`) and the forum (`/post`, `/add_comment/<id>`) still work; if MongoDB is unreachable the forum is empty instead of crashing the site.

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt   # Python 3.9, pinned
source scripts/dev_env.sh          # macOS only: OpenMP runtime for xgboost
.venv/bin/python -m pytest -q
.venv/bin/python scripts/evaluate.py cv      # ~35 min; writes results/
.venv/bin/python scripts/train.py            # writes models/model-<date>.joblib + metrics json
MONGO_URI=mongodb://localhost:27017/ .venv/bin/python app.py
```

Docker: `docker build -t crop-recommendation . && docker run -p 8000:8000 -e MONGO_URI=... crop-recommendation`.

CI: `.github/workflows/ci.yml` runs pytest, then builds the image and smoke-tests it. Deployment: `render.yaml` (Render Blueprint, free web service, secret `MONGO_URI`).

## Layout

`crop_reco/` (fuzzy features, data, models, evaluation, SHAP, serving, validation) · `scripts/` (evaluate, train, tables, plots) · `tests/` · `models/` (versioned model + metrics) · `results/` (raw measurements) · `docs/method.md`.

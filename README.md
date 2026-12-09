# Crop Recommendation: leakage-free evaluation, fuzzy comfort features, SHAP API

Recommends one of 22 crops from soil and climate readings (N, P, K, temperature, humidity, pH, rainfall). The interesting part is the evaluation: the original 99.89% accuracy turned out to be data leakage, so the evaluation was rebuilt from scratch, a fuzzy-logic feature layer was tested with an ablation, and the chosen model is served through a Flask API that explains each prediction with SHAP.

[![CI](https://github.com/ishaanvijaywargia12/Crop_Recommendation/actions/workflows/ci.yml/badge.svg)](https://github.com/ishaanvijaywargia12/Crop_Recommendation/actions/workflows/ci.yml) ![Python](https://img.shields.io/badge/Python-3.9-blue) ![tests](https://img.shields.io/badge/pytest-37%20tests-informational) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-orange)

## Highlights

- **Found leakage behind the original 99.89%.** The 46,200-row training file was the 2,200 real rows copied about 21 times and split randomly; 7.2% of test rows had an exact feature match in training.
- **Rebuilt evaluation on the original 2,200 rows:** split first, model selection by stratified 5-fold CV on the training split only, test set scored once. Random Forest: **99.32% test accuracy, 0.9932 macro-F1** on 440 held-out rows (95% bootstrap CI 98.41-100%).
- **Ablation of a 7-feature scikit-fuzzy comfort layer:** no gain for the tree models, about +1 point macro-F1 for logistic regression. Reported as measured.
- **Flask REST API** returns the crop, confidence, top-3 crops and the top-3 SHAP feature contributions per prediction, with input range validation. Dockerized with gunicorn; 37 pytest tests.

## What it does

- Takes seven numeric inputs and returns the most suitable of 22 crops (rice, maize, chickpea, cotton, coffee and others from the public Kaggle crop recommendation dataset, 100 rows per crop).
- `POST /api/recommend` returns JSON with `crop`, `confidence`, `top_3`, `shap` (top 3 features with value and contribution) and `model_version`. Missing or out-of-range inputs return HTTP 422 with a list of problems; a non-JSON body returns 400. `GET /healthz` reports the loaded model.
- The original web pages (`/`, `/farming-practices`, form `POST /predict`) and the MongoDB farmer forum (`/post`, `/add_comment/<id>`) still work. If MongoDB is unreachable the forum shows as empty instead of crashing the site.
- `scripts/evaluate.py leakage` reproduces the old inflated number so the leakage claim can be checked.

## Architecture

```mermaid
flowchart LR
    subgraph offline ["Offline evaluation and training"]
        D["Crop_recommendation.csv<br/>2,200 rows, 22 crops"] --> S["Stratified 80/20 split<br/>seed 42"]
        S -->|"1,760 train rows"| CV["Stratified 5-fold CV<br/>LR, RF, XGBoost, KNN"]
        FZ["Fuzzy comfort layer<br/>7 features, scikit-fuzzy"] -->|"raw vs raw+fuzzy"| CV
        CV -->|"pick max CV macro-F1"| TR["scripts/train.py<br/>versioned joblib + metrics JSON"]
        S -->|"440 test rows, scored once"| TS["Held-out test report"]
        CV --> TS
    end
    subgraph serve ["Serving: Flask + gunicorn in Docker"]
        API["POST /api/recommend"] --> V["Range validation<br/>422 on bad input"]
        V --> M["Random Forest<br/>7 raw inputs"]
        M --> SH["SHAP TreeExplainer<br/>top-3 contributions"]
        WEB["HTML pages + forum"] --> DB["MongoDB<br/>MONGO_URI"]
    end
    TR -->|"models/latest.json"| M
```

- **Split before anything else.** The stratified 80/20 split runs on the original rows before any feature work, and no augmentation is used anywhere. The check in `results/data_summary.json` shows 0 test rows with an exact feature match in training.
- **Selection rule fixed in advance:** maximise 5-fold CV macro-F1 over model x {raw, raw+fuzzy}, on the training split only. The test set is reported for every model but nothing is selected on it.
- **Fuzzy features are not fitted to data.** Each input gets low / optimal / high trapezoid sets over fixed heuristic ranges, so the layer cannot leak information across a split. Method and plots: [docs/method.md](docs/method.md).
- **Serve the best tree model.** SHAP TreeExplainer needs a tree model; the CV winner (Random Forest on raw inputs) is also the best model overall, so nothing was given up.
- **Versioned models.** `scripts/train.py` writes `models/model-<date>.joblib` plus a metrics JSON, and `models/latest.json` points the API at it.
- **The forum is optional.** The connection string comes from the `MONGO_URI` environment variable (it used to be hard-coded), and the forum fails soft when the database is down.

## Results

All numbers come from code in this repo, run with Python 3.9.6 on macOS arm64; raw outputs are in [results/](results/), and [RESULTS.md](RESULTS.md) maps every number to its file and command.

| Result | Value | How it was measured | Evidence |
|---|---|---|---|
| Old setup (leaky) | 99.89% accuracy; 7.2% of test rows (667) exactly present in train | Random Forest, random 80/20 split of the 46,200-row augmented file, as in the old notebook. `scripts/evaluate.py leakage` | [results/leakage_demo.json](results/leakage_demo.json) |
| Honest split | 1,760 train / 440 test, 0 exact overlaps | Original 2,200 rows, stratified, seed 42 | [results/data_summary.json](results/data_summary.json) |
| Selected model, CV | Random Forest, raw inputs: 99.38% accuracy, 99.37% macro-F1 | Stratified 5-fold CV on the 1,760 training rows. `scripts/evaluate.py cv` | [results/cv_summary.csv](results/cv_summary.csv) |
| Selected model, test | 99.32% accuracy (95% CI 98.41-100%), 0.9932 macro-F1 (95% CI 0.9846-1.0000) | 440 held-out rows, scored once; bootstrap CIs | [results/headline.json](results/headline.json), [models/model-2026-11-15.metrics.json](models/model-2026-11-15.metrics.json) |
| Fuzzy ablation | See table below | Same folds with and without the 7 fuzzy features; 5-fold and 5x3 repeated CV, plus a bootstrap CI on the test set | [results/ablation_cv5.csv](results/ablation_cv5.csv), [results/ablation_repeated5x3.csv](results/ablation_repeated5x3.csv), [results/test_fuzzy_lift.json](results/test_fuzzy_lift.json) |

**Fuzzy-feature ablation: macro-F1 change from adding the 7 comfort features (raw+fuzzy minus raw), in points**

| Model | 5-fold CV (mean ± std of paired fold differences) | 5x3 repeated CV | Held-out test (95% bootstrap CI) |
|---|---|---|---|
| Logistic Regression | +1.21 ± 0.68 (better in 5 of 5 folds) | +0.99 ± 0.79 (14 of 15) | +0.92 [-0.63, +2.62] |
| Random Forest | -0.17 ± 0.16 | -0.21 ± 0.32 | +0.00 [-0.66, +0.67] |
| XGBoost | -0.00 ± 0.20 | -0.00 ± 0.22 | +0.23 [+0.00, +0.79] |
| KNN | -0.05 ± 0.81 | -0.35 ± 0.90 | -2.17 [-3.81, -0.70] |

Reading: the comfort features help logistic regression by about one point and make no meaningful difference for the tree models; on the test set they hurt KNN. On their own (no raw inputs) they reach only 79.8-87.9% CV accuracy, so they keep less information than the raw readings. The full model x feature-set table (accuracy and macro-F1, CV and test) is in [RESULTS.md](RESULTS.md) and [results/tables.md](results/tables.md).

One test error moves accuracy by 0.23 points, so test-set differences under about one point are noise. Hyper-parameters are fixed and untuned (RF 300 trees; XGBoost 300 trees, depth 6, learning rate 0.1; KNN k=5; scaled logistic regression).

## Quickstart

Requires Python 3.9 (dependencies are pinned for it in `requirements.txt` / `requirements.lock.txt`).

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
source scripts/dev_env.sh                     # macOS only: OpenMP runtime for xgboost
.venv/bin/python -m pytest -q                 # 37 tests, a few seconds

# Run the API with Docker (gunicorn on port 8000; the forum needs MONGO_URI)
docker build -t crop-recommendation .
docker run -p 8000:8000 -e MONGO_URI=... crop-recommendation

curl -X POST http://localhost:8000/api/recommend -H 'Content-Type: application/json' \
  -d '{"N":90,"P":42,"K":43,"temperature":20.9,"humidity":82,"ph":6.5,"rainfall":203}'
```

Without Docker: `MONGO_URI=mongodb://localhost:27017/ .venv/bin/python app.py` starts the Flask development server on Flask's default port 5000.

Reproduce the numbers (from the project root, after `source scripts/dev_env.sh`):

```bash
.venv/bin/python scripts/evaluate.py leakage   # the old inflated setup -> results/leakage_demo.json
.venv/bin/python scripts/evaluate.py cv        # full CV, ablation and test run, about 35 min -> results/
.venv/bin/python scripts/train.py              # train the selected model -> models/model-<date>.joblib
.venv/bin/python scripts/make_tables.py        # Markdown tables -> results/tables.md
.venv/bin/python scripts/plot_membership.py    # docs/membership_functions.png
```

Environment variables: `MONGO_URI` (forum only), `PORT` (container, default 8000), `FLASK_DEBUG=1` (optional, local only).

## Tests

```bash
.venv/bin/python -m pytest -q    # 37 passed
```

37 tests in `tests/`: fuzzy membership functions (including that low + optimal + high sum to 1), input validation, split and CV wiring, and the API end to end with a synthetic model and a fake forum store. The forum was not tested against a live MongoDB.

## Tech stack

| Area | Tools |
|---|---|
| Modelling | scikit-learn (Logistic Regression, Random Forest, KNN), XGBoost, pandas, NumPy |
| Fuzzy features | scikit-fuzzy |
| Explanations | SHAP (TreeExplainer) |
| Serving | Flask, gunicorn, Docker (python:3.9-slim) |
| Storage | MongoDB via pymongo (forum only) |
| Testing | pytest |
| CI and deploy | GitHub Actions (pytest in `python:3.9-slim`, then Docker build and smoke test); Render Blueprint prepared, not deployed |

## Limitations

- **Easy, in-distribution dataset.** The Kaggle data is clean and balanced (100 rows per crop). About 99% here is not evidence of accuracy on real farms.
- **Not deployed.** `render.yaml` is ready but nothing is live.
- **CI covers tests and the container, not deployment.** [.github/workflows/ci.yml](.github/workflows/ci.yml) runs the 37 tests inside `python:3.9-slim` (the same Python as the image), then builds the Docker image and smoke-tests `/healthz` and `/api/recommend`. Python 3.9 is end-of-life; the pins were kept because the saved model was trained with them.
- **Fuzzy ranges are heuristics,** not validated by an agronomist: one feature per input, no rule base, no per-crop sets, no sensitivity analysis of the ranges.
- **Single test split** (seed 42) and untuned hyper-parameters. Repeated CV checks only the ablation's robustness.
- **Legacy files.** `Crop_Recommendation_Project.ipynb` and `crop_recommendation_project.py` are the original work and still show the leaky 99.9% numbers. They are kept for reference; the results above replace them.

## Repository layout

```
app.py                  Flask app: pages, forum, /api/recommend, /healthz
crop_reco/              data loading, fuzzy features, models, evaluation, SHAP, serving, validation
scripts/                evaluate.py, train.py, make_tables.py, plot_membership.py, dev_env.sh
tests/                  pytest suite (37 tests)
models/                 versioned model bundle + metrics JSON + latest.json
results/                raw measurements behind every number
docs/method.md          fuzzy comfort layer: membership functions and design
RESULTS.md              full results, provenance and caveats
Dockerfile, render.yaml, .github/workflows/ci.yml
```

# RESULTS: Crop Recommendation upgrade (2026-11-15)

Everything below was produced by code in this repo that I ran on 2026-11-15 (Python 3.9.6, macOS arm64; logistic regression cross-checked on Linux in Docker with identical numbers). Raw outputs are in `results/`. Plan followed: `plans/crop.md` in the JobHunt folder.

## Headline (read this first)

1. **The old 99.89% was inflated by leakage, as suspected.** Re-running the old setup (random 80/20 split of the 46,200-row augmented file, Random Forest) gives 99.89% accuracy; 7.2% of those test rows have an *exact* feature match in the training half, and the median test row lies 0.097 standard deviations from its nearest training row. The first 2,200 rows of the augmented file are identical to the original Kaggle file, so the augmented data is the original plus copies.
2. **Honest numbers are still very high: ~99%.** Original 2,200 rows, stratified 80/20 split with no augmentation (0 exact feature overlaps between train and test), model chosen by 5-fold CV on the training split only: **Random Forest, 99.32% test accuracy, 0.9932 macro-F1** (440 test rows; 95% bootstrap CI 98.41–100.00% / 0.9846–1.0000). Caveat: this dataset is easy and in-distribution (100 rows per crop); it is not evidence of field accuracy.
3. **The fuzzy "comfort" features do not give the +3 points the plan hoped for.** For the best models (Random Forest, XGBoost) the lift is about zero (CV −0.17 and −0.00 points). Logistic Regression gains about +1 point in CV (+0.9 on test, CI includes 0). KNN is not helped (−2.2 on test). **No bullet should claim a +3-point lift.**

## What was built

| Item | Where |
|---|---|
| Leakage-free evaluation (split before anything else; CV on train only; test set scored once; no augmentation) | `crop_reco/data.py`, `crop_reco/evaluation.py`, `scripts/evaluate.py` |
| LR / RF / XGBoost / KNN, fixed untuned hyper-parameters | `crop_reco/models.py` |
| scikit-fuzzy comfort layer: 7 features, trapezoid low/optimal/high sets | `crop_reco/fuzzy.py`, `docs/method.md`, `docs/membership_functions.png` |
| Ablation (same folds, with vs without fuzzy), 5-fold and 5x3 repeated, test-set bootstrap CI | `results/ablation_*.csv`, `results/test_fuzzy_lift.json` |
| Flask `POST /api/recommend` → `{crop, confidence, top_3, shap[3], model_version}`, range validation, JSON errors; existing pages + MongoDB forum kept; `/healthz` | `app.py`, `crop_reco/validation.py`, `crop_reco/explain.py`, `crop_reco/serving.py` |
| Versioned model + metrics JSON | `models/model-2026-11-15.joblib`, `.metrics.json`, `latest.json` |
| pytest (37 tests: fuzzy functions, validation, split/CV wiring, API with a synthetic model) | `tests/` |
| Dockerfile (python:3.9-slim, gunicorn), `.dockerignore` | built and run locally |
| GitHub Actions: pytest, then docker build + smoke test | `.github/workflows/ci.yml` (never run: nothing pushed) |
| Render Blueprint (prepared, not deployed) | `render.yaml` |
| README with method, protocol, results table | `README.md` |

Other changes: `mongo_setup.py` now reads `MONGO_URI` from the environment (it had a hard-coded Atlas password); the form route `/predict` uses the new model and validates input; the forum no longer crashes the page when MongoDB is unreachable; `add_comment` now converts the post id to an `ObjectId` (the old code compared against a string and could never match); the old `model.pkl` (trained on the leaky split) was removed from the tree; `.venv/` and `.DS_Store` added to `.gitignore` (`venv/` was already ignored).

## Evaluation protocol

- Data: original `Crop_recommendation.csv`, 2,200 rows, 22 crops × 100, no missing values, no duplicate rows (`results/data_summary.json`).
- Split: `train_test_split(test_size=0.2, stratify=label, random_state=42)` → 1,760 train / 440 test.
- Model selection and ablation: stratified 5-fold CV (shuffle, seed 42) on the 1,760 training rows only. Selection rule fixed in advance: maximise CV macro-F1 over model × {raw, raw+fuzzy}. The served model is the best *tree* model by that rule (SHAP TreeExplainer needs a tree model); here it is also the best overall.
- Test set: every model × feature set is fit on the training split and scored once on the 440 held-out rows. It is reported for completeness; nothing was selected on it.
- Hyper-parameters are fixed and untuned (RF 300 trees, XGBoost 300 trees depth 6 lr 0.1, KNN k=5, LR with scaling). No augmentation was used anywhere.
- Test-set resolution: one error = 0.23 accuracy points. Differences below ~1 point on the test set are within noise (see the CIs).

## Results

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


## Where each number comes from

| Number | File | Command (project root, after `source scripts/dev_env.sh`) |
|---|---|---|
| 99.89% / 7.2% exact matches / 0.097 NN distance (leaky setup) | `results/leakage_demo.json` | `.venv/bin/python scripts/evaluate.py leakage` |
| Data checks, split sizes, 0 train/test overlaps | `results/data_summary.json` | `.venv/bin/python scripts/evaluate.py cv` |
| CV accuracy / macro-F1 per model and feature set | `results/cv_summary.csv`, `results/cv_folds.csv` | `... evaluate.py cv` |
| Ablation, 5-fold and 5x3 | `results/ablation_cv5.csv`, `results/ablation_repeated5x3.csv` | `... evaluate.py cv` |
| Test accuracy / macro-F1, fuzzy lift with CI, headline model | `results/test_results.csv`, `results/test_fuzzy_lift.json`, `results/headline.json` | `... evaluate.py cv` |
| Served model's test metrics | `models/model-2026-11-15.metrics.json` | `.venv/bin/python scripts/train.py` |
| Markdown tables above | `results/tables.md` | `.venv/bin/python scripts/make_tables.py` |
| 37 tests passed | (pytest output) | `.venv/bin/python -m pytest -q` |

The full `evaluate.py cv` run took about 35 minutes on this machine (XGBoost with 22 classes dominates).

## Targets vs reality (plan's resume bullets)

| Target bullet | Reality | Safe to claim? |
|---|---|---|
| Crop recommendation engine (scikit-learn, XGBoost), 22 crops | Built and evaluated (LR, RF, XGBoost, KNN; 22 crops) | Yes |
| Fuzzy-logic "emotion" feature layer, 7 suitability features | 7 comfort features (scikit-fuzzy), documented in `docs/method.md`. Ranges are my own heuristics, not agronomist-validated. | Yes, with "comfort"/suitability wording; avoid implying validated agronomy |
| Real held-out data, stratified 5-fold CV | Yes: 20% held-out test from the original rows, split before anything else; 5-fold CV on the rest | Yes |
| **97% accuracy, 0.96 macro-F1** | **99.32% accuracy, 0.9932 macro-F1** (RF, 440-row test set, 95% CI 98.4–100%); CV 99.38% / 99.37%. Target was too low. | Yes, use the measured numbers, with the "easy dataset" caveat |
| **Fuzzy features add +3 points macro-F1** | **Not true.** RF −0.17 (CV) / 0.00 (test); XGBoost −0.00 (CV) / +0.23 (test); LR +1.21 (CV) / +0.92 (test, CI −0.6 to +2.6); KNN −0.05 (CV) / −2.17 (test). | **No.** At most: "helps logistic regression by ~1 point; no gain for tree models" |
| Flask REST API with per-prediction SHAP explanations | Built; run in Docker and returned crop, confidence, top-3 crops, top-3 SHAP features | Yes |
| MongoDB farmer forum | Existing forum kept and hardened (env-based URI, ObjectId fix, graceful when unreachable). Tests use a fake store; **not tested against a live MongoDB.** | Yes ("kept"), don't claim it was re-tested |
| Dockerized | Image builds and serves the API (checked locally) | Yes |
| Deployed on Render | **Not deployed.** `render.yaml` ready. | No, until you deploy |
| CI/CD | Workflow written; **never run** (nothing pushed). Render auto-deploy untested. | No, until CI is green |
| (Plan) "patent" | Method documented in `docs/method.md`; no application exists | Only "method documented for a patent application" |

Suggested wording that is true today: *"Built a 22-crop recommendation engine (scikit-learn, XGBoost) with a scikit-fuzzy comfort feature layer; exposed the leakage in the original 99.9% result (21x augmented data) and rebuilt evaluation on the original data: 99.3% accuracy / 0.993 macro-F1 on a held-out test set with stratified 5-fold CV. Ablation found no gain from the fuzzy features for tree models (about +1 point for logistic regression). Flask API with per-prediction SHAP explanations; Dockerized with GitHub Actions CI."* Add "deployed on Render" only after step 5 below, and "CI" only once the workflow has run green.

## Not done / limitations

- **No deployment, no push, no accounts** (as instructed). Render, Atlas, GitHub Actions are unrun.
- CI has not run; the container was smoke-tested only locally. The Docker image was not tested with a live MongoDB.
- README screenshots and the live link are missing (nothing deployed).
- The fuzzy layer is one feature per input only: no rule base, no per-crop sets, no sensitivity analysis of the ranges.
- Hyper-parameters were not tuned; a single split seed (42) was used for the test set. Repeated-CV gives a robustness check for the ablation only.
- The dataset is the public Kaggle one (clean, balanced, in-distribution). I did not check its license (the repo already contained a copy of the augmented file); confirm on Kaggle before keeping `Crop_recommendation.csv` in a public repo.
- Python 3.9 was used (approved substitute for 3.11+); 3.9 is past end-of-life upstream. The Docker image also uses 3.9 so pins match the trained model.
- The old notebook (`Crop_Recommendation_Project.ipynb`) and `crop_recommendation_project.py` are untouched and still show the leaky 99.9% numbers; the README labels them legacy.
- macOS dev quirk: xgboost needs an OpenMP runtime; `scripts/dev_env.sh` reuses the one bundled with scikit-learn (not needed on Linux/Docker). numpy 2.0.2 prints spurious matmul RuntimeWarnings on macOS for logistic regression; I checked results are identical on Linux.
- The old `venv/` folder (broken, pointed at a `~/Downloads` path and Python 3.13) was left in place and is git-ignored; use `.venv/`.

## Your steps (I did none of these)

1. **Rotate the MongoDB Atlas password** that was hard-coded in `mongo_setup.py`. It is in git history (commit `95577fc`, which came from `origin`, so it is probably already on GitHub); treat it as exposed.
2. Review and push: `git push` (remote `origin` = ishaanvijaywargia12/Crop_Recommendation). Watch the GitHub Actions run; fix anything red.
3. MongoDB Atlas (free tier): create a cluster and DB user, allow Render's access (Network Access), copy the connection string.
4. Render: New → Blueprint → connect the repo (`render.yaml` is picked up); set the secret `MONGO_URI` when prompted. The free plan sleeps when idle (first request is slow).
5. Verify: open `/healthz`, then `curl -X POST <url>/api/recommend -H 'Content-Type: application/json' -d '{"N":90,"P":42,"K":43,"temperature":20.9,"humidity":82,"ph":6.5,"rainfall":203}'`. Add the live URL and screenshots to `README.md`.
6. Update JobHunt `projects.json` `target_bullets` with the measured numbers (see the table above; remove the +3-point claim) before setting `"status": "done"`.

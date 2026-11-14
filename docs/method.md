# Method: fuzzy "comfort" feature layer

Code: [`crop_reco/fuzzy.py`](../crop_reco/fuzzy.py) (scikit-fuzzy 0.5.0). Plot: [`membership_functions.png`](membership_functions.png) (`python scripts/plot_membership.py`).
Measured effect: see [`RESULTS.md`](../RESULTS.md) and `results/ablation_*.csv`.

## Idea

A crop does not switch from "bad" to "good" at a hard threshold: a soil pH of 5.9 is almost as good as 6.0, and 5.5 is clearly worse. Fuzzy sets express that gradual transition. Each of the 7 raw inputs (N, P, K, temperature, humidity, pH, rainfall) is mapped to a degree of **comfort** in [0, 1]: 1 = comfortably inside the optimal range, 0 = clearly outside it, values in between near the edges.

## Membership functions

Every input has three fuzzy sets built from one trapezoid quadruple `(a, b, c, d)`:

- `low` = trapmf `[min, min, a, b]` (1 below `a`, falling to 0 at `b`)
- `optimal` = trapmf `[a, b, c, d]` (rising `a`→`b`, flat `b`→`c`, falling `c`→`d`)
- `high` = trapmf `[c, d, max, max]` (0 below `c`, rising to 1 at `d`)

By construction `low + optimal + high = 1` everywhere (a Ruspini partition; tested in `tests/test_fuzzy.py`).

| Input | Feature | (a, b, c, d) | Optimal plateau |
|---|---|---|---|
| N | `n_comfort` | 20, 40, 100, 120 | 40–100 |
| P | `p_comfort` | 15, 30, 80, 100 | 30–80 |
| K | `k_comfort` | 20, 40, 100, 130 | 40–100 |
| temperature (°C) | `temp_comfort` | 14, 20, 30, 36 | 20–30 |
| humidity (%) | `humidity_comfort` | 40, 55, 85, 95 | 55–85 |
| pH | `ph_comfort` | 5.5, 6.0, 7.5, 8.0 | 6.0–7.5 |
| rainfall (mm) | `rain_comfort` | 40, 80, 200, 260 | 80–200 |

## The seven features

`feature = membership of the input in "optimal"`, computed with `skfuzzy.trapmf` (exact, no grid). That is one feature per input, as in the plan. No rule base combining inputs was used (the plan allows either); see "Not done".

## Why this cannot leak

The ranges are fixed constants written down **before any model was run or evaluated**; they are not estimated from data (I only looked at the min/max of the raw columns to choose the universe of discourse). The transform is row-wise and stateless, so it can be computed once for the whole table without information passing between train and test rows. The ranges are broad, crop-agnostic heuristics chosen by the author, **not agronomist-reviewed and not cited from a source**; they were never tuned on results.

## How it was evaluated

Same 5 stratified folds of the training split, same models and seeds, three feature sets: `raw` (7 inputs), `raw+fuzzy` (14), `fuzzy` (7 comfort features only). The ablation is the paired per-fold macro-F1 difference `raw+fuzzy − raw`, with a 5×3 repeated-CV robustness check and a bootstrap CI on the held-out test set (`scripts/evaluate.py cv`).

## What the measurements say

(Numbers: `results/tables.md`.)

- **Tree models (Random Forest, XGBoost): no gain** (about −0.2 to 0.0 macro-F1 points in CV). Trees can already carve a band `lo < x < hi` out of a raw feature, so a band-shaped feature adds nothing.
- **Logistic Regression: +1.0 to +1.2 points** in CV (better in 5/5 and 14/15 folds); +0.9 on test, but the test CI includes 0 ([−0.6, +2.6]). A linear model cannot make a bump from a monotone input, which is a plausible reason the comfort features help it. That explanation is a hypothesis, not something I tested.
- **KNN: no gain in CV, worse on the test set** (−2.2 points, CI excludes 0). Untested hypothesis: seven extra correlated columns distort Euclidean distances.
- **The 7 comfort features alone** keep 80–88% macro-F1 (22 classes), so they retain much of the information, but not enough to match the raw inputs.

So the layer is best described as a compact, interpretable representation that helps a linear model modestly and does not improve the best (tree) models. The served model therefore uses raw features (chosen by CV before looking at the test set).

## Not done

- No rule base combining several inputs (e.g. "warm AND humid AND rainy → comfortable").
- Per-crop membership functions (crop-specific optima) were not tried; they would be 22 × 7 features, not 7.
- No agronomist review of the ranges; no sensitivity analysis of the plateau edges.

## Patent note

This document describes the method; it supports a patent application but is not one. Do not write "patent filed/pending" unless an application number exists.

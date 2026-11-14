### CV (5-fold stratified, training split, 1,760 rows): mean ± std over folds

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

### Ablation, 5-fold: macro-F1 (raw+fuzzy minus raw), percentage points, mean ± std of paired fold differences

| Model | Δ macro-F1 (pts) | Folds better / worse (of n) |
|---|---|---|
| Logistic Regression | +1.21 ± 0.68 | 5 / 0 (of 5) |
| Random Forest | -0.17 ± 0.16 | 0 / 3 (of 5) |
| XGBoost | -0.00 ± 0.20 | 1 / 1 (of 5) |
| KNN | -0.05 ± 0.81 | 2 / 3 (of 5) |

### Ablation, 5-fold x 3 repeats (15 folds): macro-F1 (raw+fuzzy minus raw), percentage points, mean ± std of paired fold differences

| Model | Δ macro-F1 (pts) | Folds better / worse (of n) |
|---|---|---|
| Logistic Regression | +0.99 ± 0.79 | 14 / 1 (of 15) |
| Random Forest | -0.21 ± 0.32 | 0 / 7 (of 15) |
| XGBoost | -0.00 ± 0.22 | 4 / 4 (of 15) |
| KNN | -0.35 ± 0.90 | 5 / 10 (of 15) |

### Held-out test set (440 rows, scored once): accuracy / macro-F1

| Model | raw | raw+fuzzy | fuzzy only | Δ macro-F1 raw+fuzzy − raw (pts, 95% bootstrap CI) |
|---|---|---|---|---|
| Logistic Regression | 97.27% / 0.9725 | 98.18% / 0.9817 | 79.77% / 0.7961 | +0.92 [-0.63, +2.62] |
| Random Forest | 99.32% / 0.9932 | 99.32% / 0.9932 | 87.05% / 0.8708 | +0.00 [-0.66, +0.67] |
| XGBoost | 98.86% / 0.9885 | 99.09% / 0.9908 | 84.55% / 0.8455 | +0.23 [+0.00, +0.79] |
| KNN | 97.95% / 0.9793 | 95.91% / 0.9576 | 80.00% / 0.7969 | -2.17 [-3.81, -0.70] |

**CV-selected model:** Random Forest on `raw` features (CV macro-F1 99.37%); test accuracy 99.32% (95% CI 98.41%–100.00%), test macro-F1 0.9932 (95% CI 0.9846–1.0000).

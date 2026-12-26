# `scripts/models/` — Clinical Baselines, 7 ML Families & OOF Ensembles

All trainers save phase-scoped `.joblib` bundles to `models/{slug}_phase{1|2}.joblib` and upsert rows into `reports/generated/model_leaderboard_all_phases.csv` (preserving earlier phases when `--reset-leaderboard` is used).

## Model Lineup

1. `baselines/train.py` — Prevalence Prior, Age+Sex Demographic Baseline, Clinical Risk Tier Baseline.
2. `logistic_regression/train.py` — Median Imputer + StandardScaler + L2 Logistic Regression.
3. `knn/train.py` — Stratified 18k Prototype Cap + StandardScaler + Distance-Weighted KNN.
4. `svm/train.py` — Nystroem RBF Kernel Approximation (300d) + L2 Margin Classifier.
5. `decision_tree/train.py` — Leaf-regularized Clinical Decision Tree.
6. `random_forest/train.py` — Parallel Bagged Random Forest (`class_weight` tuned).
7. `gradient_boosting/train.py` — Histogram Gradient Boosted Decision Trees (`HistGradientBoostingClassifier`).
8. `xgboost/train.py` — Regularized Histogram `XGBClassifier` (`L1/L2` + column subsampling).
9. `ensemble/train.py` — Adaptive OOF pruning + `Soft-Vote`, `Optimal Weighted (OOF SLSQP)`, and `Stacking (Logit-OOF)`. Pass `--evaluate-test` to run the one-time **Best Single vs. Best Ensemble** Locked Test showdown, Subgroup Fairness Audit, and `20% → 100%` Learning Curve benchmark.

## Run Order

```bash
cd 02_HealthML
uv run python scripts/models/baselines/train.py --reset-leaderboard \
  && uv run python scripts/models/logistic_regression/train.py \
  && uv run python scripts/models/knn/train.py \
  && uv run python scripts/models/svm/train.py \
  && uv run python scripts/models/decision_tree/train.py \
  && uv run python scripts/models/random_forest/train.py \
  && uv run python scripts/models/gradient_boosting/train.py \
  && uv run python scripts/models/xgboost/train.py \
  && uv run python scripts/models/ensemble/train.py
```

When satisfied with Validation performance, unlock the Test set + Learning Curve benchmark:

```bash
uv run python scripts/models/ensemble/train.py --evaluate-test
```

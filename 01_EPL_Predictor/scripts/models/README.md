# Model Training Templates (Phase 1)

Follow this disciplined modeling order so every experiment is honest and comparable:

1. **`baselines/train.py`** — Always run first! Establishes the minimum bar (Most-Frequent Class, Home-Advantage prior, Elo-only Logistic Regression) and the external ceiling (Bookmaker implied probabilities).
2. **`logistic_regression/train.py`** — Strong, naturally well-calibrated linear baseline. Often surprisingly competitive on football data!
3. **`knn/train.py`** — Distance-based non-linear benchmark (requires scaling & careful feature selection).
4. **`svm/train.py`** — Margin-based classifier (requires scaling & probability calibration).
5. **`decision_tree/train.py`** — Interpretable single tree (watch out for overfitting without depth limits).
6. **`random_forest/train.py`** — Bagged tree ensemble capturing feature interactions.
7. **`gradient_boosting/train.py`** — Sequential boosted trees (`HistGradientBoostingClassifier` handles NaNs natively!).
8. **`xgboost/train.py`** — Regularized gradient boosting (add `xgboost` to `requirements.txt` when ready).
9. **`ensemble/train.py`** — Soft-Voting and time-respecting Stacking combining your best diverse base models.

## Golden Rules Across Every `train.py`

- **Use `sklearn.pipeline.Pipeline`** so imputation (`SimpleImputer`) and scaling (`StandardScaler`) are fit strictly inside Train (`2021-22`–`2023-24`).
- **Tune hyperparameters ONLY on Validation (`2024-25`)** optimizing **Multiclass Log Loss** (primary metric).
- **Log every run** to `logs/` and append results to `reports/generated/experiment_leaderboard.csv`.
- **Save artifacts** (`models/<model_name>_phase1.joblib` + Validation predictions CSV) so `04_plot_model_comparison.py` and `ensemble/train.py` can load them cleanly.
- **Keep Test (`2025-26`) locked** until you finish comparing all models on Validation!

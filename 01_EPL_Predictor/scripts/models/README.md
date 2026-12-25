# Model Training & Principled Test Showdown (Phase 1)

## 1. Validation Tuning Order (`2024-25`)

1. `baselines/train.py --reset-leaderboard` — Wipes stale artifacts and establishes Most-Frequent, Train-Prior floor, Elo-Only LogReg, and Bookmaker Odds ceiling.
2. `logistic_regression/train.py` — Regularized multinomial LogReg (`alpha` tuned on `top15` & `compact22`).
3. `knn/train.py` — Scaled `SelectKBest` K-Nearest Neighbours.
4. `svm/train.py` — `WarmExpandingSplit(3)` calibrated RBF & Linear SVM.
5. `decision_tree/train.py` — Large-leaf regularized Decision Tree.
6. `random_forest/train.py` — 400-tree regularized Random Forest.
7. `gradient_boosting/train.py` — `HistGradientBoostingClassifier` (`early_stopping=False`).
8. `xgboost/train.py` — Shallow L2-regularized `XGBClassifier`.
9. `ensemble/train.py` — Auto-pruned Equal Soft-Vote, Diversity-Regularized OOF-Weighted Soft-Vote, and Centered-Logit Time-OOF Stacking.

## 2. Principled Test Finalist Showdown (`2025-26`)

Run `uv run python scripts/models/ensemble/train.py --evaluate-test` after reviewing Validation results:
- Automatically advances two principled finalists from Validation (`2024-25`): **Best Single Model** vs. **Best Ensemble**.
- Refits both on all 4 development seasons (`2021-22`–`2024-25`), evaluates both side-by-side against Bookmaker Odds on `2025-26`, crowns the Test Champion, and writes `reports/generated/test_finalists_summary.json` + `models/test_preds_champion_2025_26.csv` to power `05_plot_test_and_champion.py` and `simulation/monte_carlo.py`.

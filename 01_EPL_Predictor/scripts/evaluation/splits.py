# ==============================================================================
# FILE: scripts/evaluation/splits.py
# PURPOSE: Chronological Train / Validation / Test splits for Phase 1 (5 Seasons)
# ==============================================================================
#
# PHASE 1 SPLIT POLICY (STRICTLY CHRONOLOGICAL — NEVER RANDOMLY SHUFFLE!):
#   - Train      : 2021-22, 2022-23, 2023-24   (3 seasons = 1,140 matches)
#   - Validation : 2024-25                     (1 season  =   380 matches)
#   - Test       : 2025-26                     (1 season  =   380 matches)
#
# ==============================================================================
# LOGGING CHECKLIST
# ==============================================================================
# - Initialize logger -> logs/splits.log (or inherit caller's logger).
# - Every time a split is created, log:
#     * Split name, season list, row count, date min -> date max
#     * Class distribution (% Home Win, % Draw, % Away Win) per split
#
# ==============================================================================
# STEP 1 — FIXED CHRONOLOGICAL SPLIT (`get_phase1_splits`)
# ==============================================================================
# - Input: `matches_features` DataFrame and `feature_cols` list.
# - Filter rows cleanly using `config.TRAIN_SEASONS`, `config.VAL_SEASONS`,
#   and `config.TEST_SEASONS`.
# - Return `(X_train, y_train, X_val, y_val, X_test, y_test)` PLUS metadata slices
#   (`meta_train`, `meta_val`, `meta_test`) containing match_id, date, teams, odds.
# - MANDATORY ASSERTIONS (prevent silent temporal leakage):
#     * Assert `meta_train["date"].max() < meta_val["date"].min()`
#     * Assert `meta_val["date"].max()   < meta_test["date"].min()`
#     * Assert zero overlapping `match_id`s across Train, Val, and Test.
#     * Assert `len(X_train) + len(X_val) + len(X_test) == len(df)`.
#
# ==============================================================================
# STEP 2 — OPTIONAL EXPANDING-WINDOW CV INSIDE TRAIN (`get_train_val_folds`)
# ==============================================================================
# - Useful when tuning hyperparameters with `GridSearchCV` / `RandomizedSearchCV`
#   or generating out-of-fold predictions for Stacking WITHOUT touching 2025-26:
#     * Fold 1: Train [2021-22]           -> Val [2022-23]
#     * Fold 2: Train [2021-22, 2022-23]  -> Val [2023-24]
#     * Fold 3: Train [2021-22..2023-24]  -> Val [2024-25]
# - Alternatively use `sklearn.model_selection.TimeSeriesSplit(n_splits=4)`
#   strictly on the chronologically sorted Train+Val data (NEVER including Test!).
#
# ==============================================================================
# STEP 3 — FINAL TEST GUARDRAIL
# ==============================================================================
# - Consider adding a boolean parameter `allow_test: bool = False` (or a clear
#   WARNING log whenever `X_test` is accessed) so you never accidentally peek at
#   `2025-26` during feature engineering or hyperparameter tuning!

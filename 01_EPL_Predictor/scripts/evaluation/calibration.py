# ==============================================================================
# FILE: scripts/evaluation/calibration.py
# PURPOSE: Probability calibration checks (ECE, reliability curves) & recalibration
# ==============================================================================
#
# WHY CALIBRATION MATTERS:
#   A model is well-calibrated when matches predicted at 60% Home Win actually
#   result in a Home Win ~60% of the time. Tree models (Random Forest, XGBoost)
#   and SVMs often output overconfident or underconfident probabilities — which
#   distorts Monte Carlo league simulations (e.g., giving Man City 99% title odds
#   when reality is 65%).
#
# ==============================================================================
# LOGGING CHECKLIST
# ==============================================================================
# - Initialize logger -> logs/calibration.log
# - Log Expected Calibration Error (ECE) BEFORE and AFTER calibration for each
#   class (Home, Draw, Away) and overall macro ECE.
# - Log Validation log loss BEFORE and AFTER calibration — ONLY keep calibration
#   if it genuinely improves Validation log loss / ECE!
#
# ==============================================================================
# STEP 1 — COMPUTE EXPECTED CALIBRATION ERROR (`compute_ece`)
# ==============================================================================
# - For each class c in {H, D, A}:
#     * Bin predicted probabilities `y_proba[:, c]` into M=10 equal-width (or
#       equal-frequency quantile) bins in [0, 1].
#     * In each bin b:
#         - `conf_b` = mean predicted probability in bin b
#         - `acc_b`  = actual fraction of class c occurrences in bin b
#         - `n_b`    = number of samples in bin b
#     * ECE_c = sum_b (n_b / N) * |acc_b - conf_b|
# - Return per-class ECE and macro average ECE, plus bin arrays for plotting in
#   scripts/visualization/04_plot_model_comparison.py.
#
# ==============================================================================
# STEP 2 — POST-HOC PROBABILITY CALIBRATION (STRICTLY LEAKAGE-FREE!)
# ==============================================================================
# - NEVER fit a calibrator on the same Training data the model already memorized!
# - Safe approaches:
#     * Method A (Preferred): Use `CalibratedClassifierCV(estimator, method="sigmoid",
#       cv=TimeSeriesSplit(...))` on Train, then evaluate on Validation (2024-25).
#     * Method B (Post-hoc): Fit base model on Train (2021-22..2023-24), fit
#       Platt/sigmoid calibration (or Temperature Scaling) on Validation (2024-25),
#       and verify on Test (2025-26).
# - Note: Prefer `"sigmoid"` (Platt scaling) or Temperature Scaling over
#   `"isotonic"` when calibration set has only 380 matches — isotonic regression
#   can easily overfit small sample sizes!

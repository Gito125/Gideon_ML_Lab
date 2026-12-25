# ==============================================================================
# FILE: scripts/visualization/04_plot_model_comparison.py
# PURPOSE: Publication-grade model leaderboards, confusion matrices & calibration
# ==============================================================================
#
# INPUTS:
#   - reports/generated/experiment_leaderboard.csv
#   - Saved Validation (and final Test) probability predictions from scripts/models/
# OUTPUTS (saved to visualizations/ at 300 DPI):
#   - 13_model_leaderboard_val.png
#   - 14_confusion_matrices_top_models.png
#   - 15_calibration_reliability_curves.png
#   - 16_permutation_feature_importance.png
#
# ==============================================================================
# CHART 13 — MODEL LEADERBOARD VS BASELINES (`13_model_leaderboard_val.png`)
# ==============================================================================
# - 1x2 side-by-side horizontal bar chart sorted from BEST (top) to WORST (bottom):
#     * Left panel:  **Multiclass Log Loss** (lower is better!)
#     * Right panel: **Macro F1 Score** (higher is better!)
# - Highlight the best model in bold Deep Blue, other candidate models in muted
#   steel blue, and baselines in light gray.
# - Add TWO crisp vertical dashed reference lines on the Log Loss panel:
#     1. "Home-Advantage Baseline" (floor you MUST beat)
#     2. "Bookmaker Odds Benchmark" (realistic real-world ceiling!)
# - Annotate exact 3-decimal metric values at the end of every bar.
#
# ==============================================================================
# CHART 14 — NORMALIZED CONFUSION MATRICES (`14_confusion_matrices_top_models.png`)
# ==============================================================================
# - Side-by-side 1x3 grid comparing your top 3 models on Validation (`2024-25`).
# - Normalize rows to percentages (recall per true class) AND display both
#   percentage AND raw match count in every cell, e.g.: `"68.4%\n(119)"`!
# - Use a clean sequential colormap (`Blues`) with `vmin=0, vmax=1`.
# - Label rows `Actual (H, D, A)` and columns `Predicted (H, D, A)`.
# - Pay special attention to the middle row (`Actual Draw`) — most naive models
#   collapse on Draws!
#
# ==============================================================================
# CHART 15 — CALIBRATION RELIABILITY DIAGRAMS (`15_calibration_reliability_curves.png`)
# ==============================================================================
# - 1x3 grid: one panel for Home Win (`H`), one for Draw (`D`), one for Away Win (`A`).
# - On each panel:
#     * Diagonal dashed line `y = x` labeled "Perfect Calibration".
#     * Plot 2–3 top models (and uncalibrated vs. calibrated version of your winner)
#       using bin-mean predicted probability (X) vs. observed outcome frequency (Y).
#     * Annotate each curve's ECE value in the legend (e.g., "LogReg (ECE=0.024)").
#     * Add a small bottom histogram/rug showing how many predictions fall in each
#       probability bin (so readers see which points have high sample support!).
#
# ==============================================================================
# CHART 16 — PERMUTATION FEATURE IMPORTANCE (`16_permutation_feature_importance.png`)
# ==============================================================================
# - Compute `sklearn.inspection.permutation_importance` on Validation (`2024-25`)
#   scoring with `neg_log_loss` (n_repeats=20, random_state=42) for your best model.
# - Plot Top 15 features as a horizontal bar/dot-whisker chart showing mean
#   increase in log loss when each feature is shuffled, with ±1 std error bars!
# - Why permutation importance > built-in tree Gini importance?
#   It works identically across Logistic Regression, SVM, Random Forest, and
#   XGBoost, and measures true impact on Validation log loss!

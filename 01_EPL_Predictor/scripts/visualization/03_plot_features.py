# ==============================================================================
# FILE: scripts/visualization/03_plot_features.py
# PURPOSE: Feature correlations, predictive power, and Train/Val/Test drift check
# ==============================================================================
#
# INPUT:
#   - data/processed/matches_features.parquet
# OUTPUTS (saved to visualizations/ at 300 DPI):
#   - 09_feature_correlation_heatmap.png
#   - 10_top_features_by_outcome.png
#   - 11_elo_diff_win_probability_curve.png
#   - 12_train_val_test_drift_check.png
#
# ==============================================================================
# CHART 9 — LOWER-TRIANGLE CORRELATION HEATMAP (`09_feature_correlation_heatmap.png`)
# ==============================================================================
# - Compute Spearman correlation matrix across your numeric `FEATURE_COLS` on
#   Train ONLY (`2021-22`..`2023-24`).
# - Mask the upper triangle (`np.triu`) so you don't duplicate cells.
# - Use a diverging colorblind-safe colormap (`coolwarm` or `RdBu_r`) centered at
#   `vmin=-1, vmax=1, center=0`.
# - Annotate correlations with `fmt=".2f"` (keep to top ~15–20 key features if
#   you have 40+ features so text stays crisp and readable!).
# - Purpose: Identify redundant collinear features before fitting Logistic Regression
#   and KNN!
#
# ==============================================================================
# CHART 10 — FEATURE SEPARATION ACROSS OUTCOMES (`10_top_features_by_outcome.png`)
# ==============================================================================
# - 2x3 small-multiples grid of violin + inner box plots (or ridge plots) for your
#   6 strongest pre-match features:
#     1. `clubelo_diff_pre`
#     2. `elo_diff_pre`
#     3. `diff_roll5_xg_diff`
#     4. `diff_roll10_gd`
#     5. `expected_threat_diff`
#     6. `diff_roll5_ppg`
# - X-axis: Actual match outcome (`H`, `D`, `A`) using your semantic colors.
# - Add horizontal median markers and annotate the mean for each outcome.
# - Purpose: Shows visually which features cleanly separate Home Wins, Draws, and
#   Away Wins (and reveals why Draws are always the hardest class!).
#
# ==============================================================================
# CHART 11 — EMPIRICAL OUTCOME PROBABILITY VS ELO DIFF (`11_elo_diff_win_probability_curve.png`)
# ==============================================================================
# - Bin `clubelo_diff_pre` into 8–10 quantile bins (from big away favorite to big
#   home favorite).
# - Plot empirical Home Win %, Draw %, and Away Win % per bin as three smooth
#   lines with markers + 95% binomial confidence bands.
# - Notice the classic football pattern: Draw probability peaks around `elo_diff ~ -50`
#   (when Away team is slightly stronger, offsetting Home advantage!).
#
# ==============================================================================
# CHART 12 — TEMPORAL DRIFT CHECK: TRAIN VS VAL VS TEST (`12_train_val_test_drift_check.png`)
# ==============================================================================
# - 2x2 grid of overlapping KDE plots comparing distributions across Train
#   (`2021-22`–`2023-24`), Val (`2024-25`), and Test (`2025-26`) for 4 key features
#   (e.g., `clubelo_diff_pre`, `home_roll5_xg_for`, `home_roll5_sot_for`, `home_rest_days`).
# - Purpose: Confirms there are no broken scaling bugs or sudden data-schema shifts
#   in `2024-25` or `2025-26`!

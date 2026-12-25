# ==============================================================================
# FILE: scripts/visualization/01_plot_eda.py
# PURPOSE: Publication-quality Exploratory Data Analysis (EDA) charts for Phase 1
# ==============================================================================
#
# INPUT:
#   - data/processed/matches_clean.parquet
# OUTPUTS (saved to visualizations/ at 300 DPI):
#   - 01_outcomes_by_season.png
#   - 02_goals_and_xg_distributions.png
#   - 03_home_advantage_metrics.png
#   - 04_missing_data_audit.png
#
# ==============================================================================
# GLOBAL STYLING HELPER TO WRITE FIRST (or share in a viz_style.py helper)
# ==============================================================================
# - Configure `plt.rcParams`: clean sans-serif font, `figure.dpi = 150`,
#   `savefig.dpi = 300`, `axes.spines.top = False`, `axes.spines.right = False`,
#   subtle dashed gridlines (`grid.alpha = 0.25`).
# - Define your semantic color dictionary:
#     HOME_COLOR = "#0072B2"   (Deep Blue)
#     DRAW_COLOR = "#999999"   (Neutral Slate)
#     AWAY_COLOR = "#D55E00"   (Vermilion)
# - Log every saved figure path and dimensions via `logging_setup.py`.
#
# ==============================================================================
# CHART 1 — 100% STACKED BAR: MATCH OUTCOME MIX BY SEASON (`01_outcomes_by_season.png`)
# ==============================================================================
# - X-axis: 5 seasons ("2021-22" .. "2025-26") with subtle shading or brackets
#   labeling Train (first 3), Val (2024-25), and Test (2025-26).
# - Y-axis: Percentage of matches (0% to 100%).
# - Bars: Stacked segments for Home Win, Draw, Away Win using your semantic colors.
# - Direct annotations: Print exact `%` (e.g., "45.8%") inside each bar segment!
# - Add a thin horizontal reference line at the 5-season average Home Win %.
# - Title: Clear insight (e.g., "Home Wins Consistently Lead Across All 5 EPL Seasons")
#   + Subtitle ("Phase 1: 2021-22 to 2025-26 | 380 matches per season (n = 1,900)").
#
# ==============================================================================
# CHART 2 — TWO-PANEL DISTRIBUTION: GOALS & xG HOME VS AWAY (`02_goals_and_xg_distributions.png`)
# ==============================================================================
# - Figure size: (13, 5.5), 1 row x 2 columns (`sharey=False`).
# - Left Panel (Discrete Goals): Side-by-side bar chart comparing Home Goals vs.
#   Away Goals frequencies (0, 1, 2, 3, 4, 5+ goals) with mean dashed vertical lines
#   annotated (e.g., "Home mean: 1.62 | Away mean: 1.31").
# - Right Panel (Continuous xG): Overlapping translucent KDE / histogram of
#   `home_xg` vs `away_xg` (`alpha=0.45`, crisp outline edge) with vertical median
#   lines and direct text annotations.
#
# ==============================================================================
# CHART 3 — HOME ADVANTAGE BREAKDOWN (`03_home_advantage_metrics.png`)
# ==============================================================================
# - Dumbbell / lollipop comparison chart across key match metrics:
#     Goals, xG, Shots, Shots on Target, Corners, Points per Game.
# - For each metric, plot Home average (Blue dot) vs. Away average (Vermilion dot)
#   connected by a crisp gray line, with the `+diff` annotated on the right!
# - Why this chart is great: Immediately proves to any reader *why* Home/Away
#   venue-specific features matter so much in EPL modeling.
#
# ==============================================================================
# CHART 4 — DATA COMPLETENESS & MISSINGNESS AUDIT (`04_missing_data_audit.png`)
# ==============================================================================
# - Clean horizontal bar chart (or season x column heatmap) showing % non-null
#   coverage across OpenFootball, Football-Data stats, ClubElo, and Understat xG.
# - Highlight any column with < 100% completeness in warm amber so you spot data
#   gaps before feature engineering.

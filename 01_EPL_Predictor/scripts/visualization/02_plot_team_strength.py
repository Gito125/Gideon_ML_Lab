# ==============================================================================
# FILE: scripts/visualization/02_plot_team_strength.py
# PURPOSE: Visualize Elo trajectories, xG vs Goals quality, and promoted clubs
# ==============================================================================
#
# INPUT:
#   - data/processed/matches_features.parquet (and matches_clean.parquet)
# OUTPUTS (saved to visualizations/ at 300 DPI):
#   - 05_elo_trajectories_top_clubs.png
#   - 06_custom_elo_vs_clubelo_scatter.png
#   - 07_xg_vs_goals_quadrant.png
#   - 08_promoted_clubs_elo_curve.png
#
# ==============================================================================
# CHART 5 — MULTI-SEASON ELO TRAJECTORIES (`05_elo_trajectories_top_clubs.png`)
# ==============================================================================
# - Figure size: (14, 6.5).
# - X-axis: Match date across 2021-22 to 2025-26, with subtle vertical dashed
#   dividers marking each summer off-season boundary + Train/Val/Test regions!
# - Y-axis: Pre-match ClubElo (or Custom Elo) rating.
# - Plot all 20+ clubs in very light gray (`#DDDDDD`, linewidth=0.8) as background
#   context ("spaghetti-to-spotlight" technique!).
# - Highlight 5–6 focal clubs (e.g., Man City, Arsenal, Liverpool, Chelsea,
#   Aston Villa, Man United) in bold distinct colors with DIRECT END-OF-LINE TEXT
#   LABELS on the right edge (no messy floating legend box!).
# - Add a subtle horizontal reference line at league average Elo.
#
# ==============================================================================
# CHART 6 — CUSTOM ELO VS CLUBELO VALIDATION (`06_custom_elo_vs_clubelo_scatter.png`)
# ==============================================================================
# - Scatter plot (or hexbin) comparing your custom `home_elo_pre` (X-axis) against
#   external `home_clubelo_pre` (Y-axis), colored by season.
# - Add a dashed regression fit line and annotate Pearson `r` and Spearman `rho`
#   in a clean corner callout box.
# - Purpose: Visually validates your custom Elo implementation against a gold-
#   standard external rating!
#
# ==============================================================================
# CHART 7 — ATTACK VS DEFENSE xG QUADRANT (`07_xg_vs_goals_quadrant.png`)
# ==============================================================================
# - Pick a single completed season (e.g., Validation season `2024-25` or 5-season avg).
# - X-axis: `xG For per Match` (Attack strength — higher is better).
# - Y-axis: `xG Against per Match` (Defense strength — INVERT Y-axis so UP =
#   stronger defense / fewer xG conceded!).
# - Draw dashed median crosshairs dividing the chart into 4 clear quadrants:
#     * Top-Right:    "Elite (Strong Attack + Strong Defense)"
#     * Top-Left:     "Defensive / Low-Event"
#     * Bottom-Right: "Chaotic / High-Scoring"
#     * Bottom-Left:  "Relegation Danger Zone"
# - Size or color dots by actual league points, and label every club cleanly
#   (adjust text offsets slightly to avoid overlapping labels!).
#
# ==============================================================================
# CHART 8 — NEWLY PROMOTED CLUBS COLD-START CURVE (`08_promoted_clubs_elo_curve.png`)
# ==============================================================================
# - X-axis: Matchday 1 to 38.
# - Y-axis: Average Elo (or rolling PPG) of newly promoted clubs vs. established
#   mid-table clubs, with shaded ±1 standard deviation bands (`fill_between`).
# - Purpose: Shows how fast promoted teams adapt and visually justifies your
#   Championship prior & `is_promoted` feature!

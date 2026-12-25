# ==============================================================================
# FILE: scripts/simulation/monte_carlo.py
# PURPOSE: Level B — Monte Carlo Premier League Season Simulator (10,000+ runs)
# ==============================================================================
#
# INPUT:
#   - Calibrated match probabilities for a 380-match season (e.g., final Test
#     predictions `models/test_preds_final_2025_26.csv` with P(H), P(D), P(A))
#   - Actual completed results (for backtesting how closely your simulated table
#     matches the real 2025-26 Premier League table!)
# OUTPUTS:
#   - reports/generated/simulated_table_2025_26.csv
#   - visualizations/17_simulated_league_table_2025_26.png (optional chart!)
#
# ==============================================================================
# LOGGING CHECKLIST
# ==============================================================================
# - Initialize logger -> logs/monte_carlo.log
# - Log season simulated, number of simulations (e.g. N_SIMS = 10_000), random
#   seed, and runtime in seconds.
# - Verify all 380 match probability rows sum to 1.0 before simulating.
#
# ==============================================================================
# STEP 1 — VECTORIZED MONTE CARLO SAMPLING (FAST IN NUMPY!)
# ==============================================================================
# - Do NOT use nested Python `for` loops for 10,000 x 380 = 3.8M draws — vectorize!
# - Draw a NumPy array `U` of shape `(N_SIMS, 380)` from Uniform(0, 1) using
#   `np.random.default_rng(seed=42)`.
# - For each match m with probabilities `(p_H, p_D, p_A)`:
#     * If `U[:, m] < p_H`          -> Home Win (Home +3 pts, Away +0 pts)
#     * Else if `U[:, m] < p_H+p_D` -> Draw     (Home +1 pt,  Away +1 pt)
#     * Else                        -> Away Win (Home +0 pts, Away +3 pts)
# - Accumulate total points per club across all 380 matches into an array of
#   shape `(N_SIMS, 20)`.
#
# ==============================================================================
# STEP 2 — TIE-BREAKING RULES (PREMIER LEAGUE OFFICIAL ORDER)
# ==============================================================================
# - Premier League ranks clubs by:
#     1. Points (descending)
#     2. Goal Difference (descending) — note: if you only simulate H/D/A outcomes
#        without simulating goal counts, break point ties randomly (or add a
#        Poisson/Bivariate-Poisson goal layer later for realistic GD tie-breaks!).
#     3. Goals Scored (descending)
#     4. Head-to-Head points & away goals (if still tied for title/Europe/relegation)
# - Explicitly document in your log/report how ties were handled!
#
# ==============================================================================
# STEP 3 — AGGREGATE SEASON PROBABILITIES PER CLUB
# ==============================================================================
# - Across all N_SIMS runs, compute for each of the 20 clubs:
#     * `exp_points`      : mean simulated points (plus 5th & 95th percentile CI!)
#     * `exp_position`    : mean final league rank (1..20)
#     * `p_title`         : % of simulations finishing 1st
#     * `p_top4`          : % of simulations finishing 1st–4th (Champions League)
#     * `p_relegation`    : % of simulations finishing 18th–20th
# - Sort table by `exp_points` descending and compare directly against the ACTUAL
#   2025-26 Premier League final table (compute Spearman rank correlation & MAE
#   of predicted vs. actual points!).
#
# ==============================================================================
# STEP 4 — OPTIONAL VISUALIZATION IDEAS
# ==============================================================================
# - Horizontal point-range chart (mean expected points + 5th–95th percentile
#   error bars) overlaid with actual final points as a distinct diamond marker!
# - Position probability heatmap (20 clubs x 20 positions, colored by finish %).

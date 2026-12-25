# ==============================================================================
# FILE: scripts/feature_engineering/03_team_strength.py
# PURPOSE: Advanced pre-match team-strength signals (Attack/Defense, xG Luck, H2H)
# ==============================================================================
#
# GOAL:
#   Go beyond raw rolling averages by modeling *relative* team strength,
#   finishing/goalkeeping regression-to-the-mean, head-to-head matchups, and
#   newly promoted club cold-start indicators.
#
# ==============================================================================
# LOGGING CHECKLIST
# ==============================================================================
# - Initialize logger -> logs/03_team_strength.log
# - Log how many newly promoted team-seasons were matched to Championship priors.
# - Log summary statistics (mean, std, min, max, nulls) of every newly created
#   strength feature.
#
# ==============================================================================
# STEP 1 — SEASON-TO-DATE RELATIVE ATTACK & DEFENSE STRENGTH (EXPANDING SHIFTED)
# ==============================================================================
# - Compute league-average goals scored and xG per match STRICTLY UP TO the
#   previous matchday (expanding mean shifted by 1 — NEVER full-season average!).
# - For each team (using season-to-date expanding mean shifted by 1):
#     * `attack_strength_xg  = team_std_xg_for / league_std_xg_avg`
#     * `defense_strength_xg = team_std_xg_against / league_std_xg_avg`
#       (Note: > 1.0 attack is stronger than average; < 1.0 defense is stronger!)
# - Matchup interaction features (classic Dixon-Coles / Poisson intuition):
#     * `expected_home_threat = home_attack_strength_xg * away_defense_strength_xg`
#     * `expected_away_threat = away_attack_strength_xg * home_defense_strength_xg`
#     * `expected_threat_diff = expected_home_threat - expected_away_threat`
#
# ==============================================================================
# STEP 2 — xG OVER/UNDER-PERFORMANCE ("LUCK / REGRESSION TO THE MEAN")
# ==============================================================================
# - Teams scoring way more goals than their xG often regress back down; teams
#   creating high xG with unlucky finishing often bounce back!
# - Compute strictly pre-match (over last 10 matches, shifted by 1):
#     * `home_finishing_delta_10 = home_roll10_gf - home_roll10_xg_for`
#     * `home_keeper_delta_10    = home_roll10_xg_against - home_roll10_ga`
#     * Same for away team.
#
# ==============================================================================
# STEP 3 — SHOT QUALITY & CONVERSION EFFICIENCY
# ==============================================================================
# - Pre-match shifted rolling (last 5 or 10 matches):
#     * `xg_per_shot = roll10_xg_for / (roll10_shots_for + epsilon)`
#       (Distinguishes teams creating high-value box chances vs. low-value long shots!)
#     * `sot_accuracy = roll10_sot_for / (roll10_shots_for + epsilon)`
#
# ==============================================================================
# STEP 4 — HEAD-TO-HEAD (H2H) PRIOR HISTORY
# ==============================================================================
# - For each match (Home vs Away), look ONLY at prior completed meetings between
#   these two clubs in earlier dates:
#     * `h2h_home_ppg_last4` (points per game by current home team in last <=4 H2H matches)
#     * `h2h_matches_count`  (0 if newly promoted / first meeting in window)
# - Remember: if `h2h_matches_count == 0`, keep `h2h_home_ppg_last4` as NaN (or
#   league neutral prior 1.35) and include a `has_h2h_history` indicator!
#
# ==============================================================================
# STEP 5 — NEWLY PROMOTED CLUBS & COLD-START FLAGS
# ==============================================================================
# - Merge `data/processed/championship_priors.parquet` for newly promoted teams.
# - Create explicit indicator columns:
#     * `home_is_promoted` (1 if team was in Championship previous season, else 0)
#     * `away_is_promoted` (1 if team was in Championship previous season, else 0)
#     * `home_games_played_season` / `away_games_played_season` (0 on Matchday 1)
# - Mark unavailable early-season features explicitly (e.g., `has_full_roll5_history`)
#   rather than silently inventing fake zeros!

# ==============================================================================
# FILE: scripts/feature_engineering/02_rolling_form.py
# PURPOSE: Leakage-free pre-match rolling form, shot/xG quality, and rest days
# ==============================================================================
#
# CRITICAL ANTI-LEAKAGE PRINCIPLE:
#   Every single rolling calculation MUST use `.shift(1)` AFTER sorting by date
#   for each team! That guarantees Match #N only sees Matches #1 .. #(N-1).
#   Double-check this by inspecting a single team's first 5 rows manually!
#
# ==============================================================================
# LOGGING CHECKLIST
# ==============================================================================
# - Initialize logger -> logs/02_rolling_form.log
# - Log rolling windows computed (e.g., WINDOWS = [3, 5, 10]).
# - Log null counts created by early-season cold-start rows (Matchday 1–3 of
#   2021-22) and verify they match expected counts.
# - Log a leakage spot-check: print/log 1 team's first 4 matches showing raw
#   goals vs. shifted rolling goals so you can visually verify zero leakage.
#
# ==============================================================================
# STEP 1 — RESHAPE TO TEAM-MATCH LONG FORMAT (2 ROWS PER MATCH)
# ==============================================================================
# - Why? A team plays BOTH home and away matches! Computing rolling form across
#   all matches requires stacking each match into two team-centric rows:
#     Row A (Home perspective): team=home_team, opponent=away_team, is_home=1,
#       gf=home_goals, ga=away_goals, shots_for=home_shots, shots_against=away_shots,
#       sot_for=home_sot, sot_against=away_sot, xg_for=home_xg, xg_against=away_xg,
#       ppda=home_ppda, corners_for=home_corners, cards=home_yellow + 2*home_red,
#       points=(3 if H, 1 if D, 0 if A)
#     Row B (Away perspective): mirrored for away_team (is_home=0).
# - Sort strictly by (team ASC, date ASC).
#
# ==============================================================================
# STEP 2 — OVERALL ROLLING FORM (WINDOWS: 3, 5, 10 MATCHES + EWMA)
# ==============================================================================
# - Group by `team` (decide explicitly whether to roll across season boundaries
#   with a slight decay OR reset per season — test both on Validation 2024-25!).
# - For each window W in [3, 5, 10], apply `.shift(1).rolling(W, min_periods=1).mean()`:
#     * roll_{W}_ppg            (points per game)
#     * roll_{W}_gf, roll_{W}_ga, roll_{W}_gd
#     * roll_{W}_xg_for, roll_{W}_xg_against, roll_{W}_xg_diff
#     * roll_{W}_sot_for, roll_{W}_sot_against, roll_{W}_sot_ratio
#     * roll_{W}_shots_for, roll_{W}_shots_against
#     * roll_{W}_corners_for, roll_{W}_ppda
# - Optional upgrade: Exponentially Weighted Moving Average (`.shift(1).ewm(span=6).mean()`)
#   so the most recent match weighs more than a match 10 weeks ago!
#
# ==============================================================================
# STEP 3 — VENUE-SPECIFIC ROLLING FORM (HOME-ONLY & AWAY-ONLY)
# ==============================================================================
# - Some teams are fortresses at home and weak away!
# - Group by `(team, is_home)` and compute `.shift(1).rolling(5, min_periods=1).mean()`
#   for:
#     * venue_roll5_ppg
#     * venue_roll5_gd
#     * venue_roll5_xg_diff
# - When pivoting back to match level:
#     * Home team gets its HOME-only rolling form.
#     * Away team gets its AWAY-only rolling form.
#
# ==============================================================================
# STEP 4 — REST DAYS, FIXTURE CONGESTION & SEASON PROGRESS
# ==============================================================================
# - For each team (sorted by date):
#     * `rest_days = (date - date.shift(1)).dt.days`
#     * Cap extreme off-season gaps (e.g., clip at 14 or 21 days so summer break
#       doesn't distort linear models!).
#     * `matches_last_14d` = count of league matches played by that team in the
#       prior 14 days (captures fatigue / fixture congestion).
#     * `rest_days_diff = home_rest_days - away_rest_days`
# - Match context:
#     * `matchday` (1..38) and `season_progress = matchday / 38.0`
#
# ==============================================================================
# STEP 5 — PIVOT BACK TO MATCH LEVEL & CREATE DIFFERENCE FEATURES
# ==============================================================================
# - Join Home team's pre-match features (`home_*`) and Away team's pre-match
#   features (`away_*`) back onto `match_id` (validate 1-to-1, 1,900 rows).
# - Create high-signal difference features (especially helpful for Logistic
#   Regression, SVM, and KNN):
#     * `diff_roll5_ppg     = home_roll5_ppg - away_roll5_ppg`
#     * `diff_roll5_xg_diff = home_roll5_xg_diff - away_roll5_xg_diff`
#     * `diff_roll10_gd     = home_roll10_gd - away_roll10_gd`
#     * `diff_roll5_sot     = home_roll5_sot_for - away_roll5_sot_for`

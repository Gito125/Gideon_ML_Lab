# ==============================================================================
# FILE: scripts/feature_engineering/01_elo.py
# PURPOSE: Pre-match ClubElo features + custom transparent EPL Elo ratings
# ==============================================================================
#
# WHY BUILD BOTH CLUBELO AND CUSTOM EPL ELO?
#   - ClubElo (from api.clubelo.com) already incorporates European competitions
#     and Championship history — giving newly promoted teams real pre-season ratings!
#   - Building your OWN custom Elo lets you understand the math deeply, tune
#     K-factor / home-advantage / season-reversion on Validation (2024-25), and
#     compare custom Elo vs. ClubElo in visualizations!
#
# ==============================================================================
# LOGGING CHECKLIST
# ==============================================================================
# - Initialize logger -> logs/01_elo.log
# - Log Elo hyperparameters used: BASE_ELO, K_FACTOR, HOME_ADV, REVERSION_ALPHA,
#   PROMOTED_PRIOR_ELO.
# - At the end of each season, log the Top 5 and Bottom 5 clubs by Elo so you
#   can sanity-check that ratings match football reality (e.g., Man City/Arsenal/Liverpool top).
#
# ==============================================================================
# STEP 1 — CUSTOM ELO MATHEMATICAL SPECIFICATION
# ==============================================================================
# - Initialize every club at the start of 2021-22:
#     * Option A (pure): Everyone starts at 1500.0 (takes ~15 games to calibrate).
#     * Option B (better): Seed Matchday 1 of 2021-22 with pre-season ClubElo or
#       prior-season table rank / Championship prior.
# - For each match in STRICT chronological order:
#     1. RECORD PRE-MATCH RATINGS FIRST (before updating!):
#          home_elo_pre = current_elo[home_team]
#          away_elo_pre = current_elo[away_team]
#          elo_diff     = (home_elo_pre + HOME_ADV) - away_elo_pre
#     2. COMPUTE EXPECTED SCORE (standard logistic formula):
#          E_home = 1.0 / (1.0 + 10.0 ** (-elo_diff / 400.0))
#          E_away = 1.0 - E_home
#          (Typical EPL HOME_ADV is around +55 to +65 Elo points — tune on Val!)
#     3. ACTUAL SCORE:
#          S_home = 1.0 (Home Win), 0.5 (Draw), 0.0 (Away Win)
#     4. OPTIONAL GOAL-DIFFERENCE MULTIPLIER (FiveThirtyEight / World Football Elo):
#          gd = abs(home_goals - away_goals)
#          If gd <= 1: mult = 1.0
#          If gd == 2: mult = 1.5
#          If gd >= 3: mult = (11.0 + gd) / 8.0   (or log(gd + 1))
#     5. UPDATE POST-MATCH RATINGS:
#          delta = K_FACTOR * mult * (S_home - E_home)
#          current_elo[home_team] += delta
#          current_elo[away_team] -= delta
#          (Typical K_FACTOR is 20–32 — tune on Validation 2024-25!)
#
# ==============================================================================
# STEP 2 — BETWEEN-SEASON MEAN REVERSION & NEWLY PROMOTED CLUBS
# ==============================================================================
# - At the start of each new season (e.g., 2022-23, 2023-24, 2024-25, 2025-26):
#     * Regress returning clubs partially toward the league mean (1500):
#         new_elo = (1 - alpha) * old_elo + alpha * 1500.0   (e.g., alpha = 0.25)
#       Why? Squads, managers, and transfers change over the summer!
#     * For newly promoted clubs (not in previous EPL season):
#         - Assign a documented prior: e.g., mean Elo of the 3 relegated clubs
#           OR a function of `championship_ppg` from championship_priors.parquet
#           (typically around 1350–1420, NOT 1500!).
#         - Also create a binary feature `home_is_promoted` / `away_is_promoted`
#           for that season.
#
# ==============================================================================
# STEP 3 — DERIVED PRE-MATCH ELO FEATURES TO OUTPUT
# ==============================================================================
# - Custom Elo features:
#     * home_elo_pre, away_elo_pre, elo_diff_pre, elo_expected_home_win
#     * home_elo_change_last5, away_elo_change_last5 (momentum!)
# - ClubElo features (from matches_clean.parquet):
#     * home_clubelo_pre, away_clubelo_pre, clubelo_diff_pre
#     * clubelo_expected_home = 1 / (1 + 10 ** (-(clubelo_diff_pre + HOME_ADV) / 400))
# - Sanity check: verify correlation between your custom Elo and ClubElo is high
#   (typically r > 0.85 after the first season) and log the exact correlation!

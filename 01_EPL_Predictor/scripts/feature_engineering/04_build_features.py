# ==============================================================================
# FILE: scripts/feature_engineering/04_build_features.py
# PURPOSE: Assemble final matches_features.parquet and run automated leakage audit
# ==============================================================================
#
# INPUT:
#   - data/processed/matches_clean.parquet
#   - Functions from 01_elo.py, 02_rolling_form.py, 03_team_strength.py
# OUTPUT:
#   - data/processed/matches_features.parquet
#   - reports/generated/feature_schema_summary.json (feature list, dtypes, null %)
#
# ==============================================================================
# LOGGING CHECKLIST
# ==============================================================================
# - Initialize logger -> logs/04_build_features.log
# - Log exact number of rows (1,900) and total number of engineered features.
# - Log target class distribution across Train (2021-22..2023-24), Val (2024-25),
#   and Test (2025-26) so you see if home-win / draw / away-win rates shift!
# - Log [PASS] / [FAIL] for every automated leakage check below.
#
# ==============================================================================
# STEP 1 — RUN FEATURE MODULES IN ORDER & JOIN ON `match_id`
# ==============================================================================
# - Load matches_clean.parquet (verify sorted chronologically by date).
# - Run 01_elo -> 02_rolling_form -> 03_team_strength.
# - Merge all feature blocks onto the match backbone using `validate="one_to_one"`.
# - Verify row count remains strictly 1,900.
#
# ==============================================================================
# STEP 2 — DROP ALL POST-MATCH COLUMNS FROM MODELING FEATURES
# ==============================================================================
# - Explicitly define a FORBIDDEN_POST_MATCH_COLS list:
#     ["home_goals", "away_goals", "ht_home_goals", "ht_away_goals",
#      "home_shots", "away_shots", "home_sot", "away_sot",
#      "home_corners", "away_corners", "home_fouls", "away_fouls",
#      "home_yellow", "away_yellow", "home_red", "away_red",
#      "home_xg", "away_xg", "home_npxg", "away_npxg",
#      "home_ppda", "away_ppda", "home_deep", "away_deep"]
# - Keep ONLY:
#     * Metadata cols: match_id, season, matchday, date, home_team, away_team
#     * Target cols:   result ("H", "D", "A"), target (int), home_goals, away_goals
#       (Note: keep home_goals/away_goals ONLY as metadata for league-table verification,
#        and ensure your feature selector `FEATURE_COLS` NEVER includes them!)
#     * Pre-match feature cols (all explicitly named in FEATURE_COLS)
#     * Optional benchmark cols (`odds_avg_h`, `odds_avg_d`, `odds_avg_a`) kept
#       separate from `FEATURE_COLS` so you can compare pure team-strength models
#       against bookmaker implied probabilities honestly!
#
# ==============================================================================
# STEP 3 — AUTOMATED DATA LEAKAGE AUDIT (MUST PASS 100%)
# ==============================================================================
# - CHECK A (Column name guard): Assert zero overlap between FEATURE_COLS and
#   FORBIDDEN_POST_MATCH_COLS.
# - CHECK B (Correlation red-flag guard): Compute correlation of every numeric
#   feature with `(home_goals - away_goals)` on Train. If ANY feature has
#   |r| > 0.65, log [FAIL] WARNING — real pre-match football features almost
#   never correlate > 0.50 with single-match goal difference! A 0.80 correlation
#   means you accidentally forgot `.shift(1)`!
# - CHECK C (Matchday 1 sanity): On the very first match of 2021-22, verify that
#   rolling stats for that season are NaN (not populated by Matchday 1's own score!).
# - CHECK D (Infinite / extreme values): Assert zero `inf` or `-inf` values across
#   all numeric features (common when dividing by 0 shots!).
#
# ==============================================================================
# STEP 4 — EXPORT FEATURE TABLE & METADATA
# ==============================================================================
# - Save to data/processed/matches_features.parquet.
# - Save a clean JSON manifest listing:
#     * exact FEATURE_COLS list
#     * null percentage per feature in Train, Val, Test
#     * timestamp and row count

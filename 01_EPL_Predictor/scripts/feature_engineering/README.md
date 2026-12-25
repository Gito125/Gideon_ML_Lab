# Feature Engineering Pipeline (Phase 1)

Every feature generated here must be **strictly pre-match** (available before kick-off).

Run in order:
1. `01_elo.py` — Validate pre-match ClubElo ratings and build your own transparent custom EPL Elo rating system (with home advantage, goal-difference scaling, season regression, and promoted-club priors).
2. `02_rolling_form.py` — Compute strictly shifted (`.shift(1)`) rolling averages for goals, points, shots on target, xG/xGA, PPDA, overall vs. home/away form, and rest days.
3. `03_team_strength.py` — Build relative attack/defense strength indices, xG over/under-performance, head-to-head history, promoted-club indicators, and missingness flags.
4. `04_build_features.py` — Assemble `data/processed/matches_features.parquet`, drop all raw post-match columns, and run an automated leakage audit.

# Level B — Realistic Season & Fixture Simulation (`scripts/simulation/`)

1. **`monte_carlo.py` — Overdispersed Gamma-Poisson + Dixon-Coles Season Simulator:**
   - Consumes the crowned Test Champion's calibrated `2025-26` probabilities (`models/test_preds_champion_2025_26.csv` via `reports/generated/test_finalists_summary.json`).
   - Builds an exact `8×8` (`0..7` goals) joint scoreline matrix per fixture combining **Negative Binomial overdispersion** ($r = 5.5$, capturing real EPL `5-1`, `4-2`, `3-3` heavy tails), **Dixon-Coles (1997) low-score correlation** ($\rho = -0.11$), and **exact outcome-region calibration** so $\sum_{i>j} P = P(H)$, $\sum_{i=j} P = P(D)$, $\sum_{i<j} P = P(A)$ to machine precision.
   - **`reports/generated/predicted_fixtures_2025_26.csv`:** Full 380-match ledger with `prob_H/D/A`, `upset_risk_pct`, `exp_home_goals`, `exp_away_goals`, `prob_over_2_5`, `prob_btts`, rational modal `pred_scoreline`, realistic `sampled_sim_scoreline` & `sampled_sim_result` (Universe #1), and actual `2025-26` scorelines.
   - **`reports/generated/simulated_league_table_2025_26.csv` + Charts `24` & `25`:** 10,000 simulated seasons with official `Points → Goal Difference → Goals For` tie-breakers, 90% confidence intervals, Title / Top-4 / Relegation odds, Points MAE, and Spearman rank $\rho$.

2. **`predict_fixtures.py` — Standalone Pre-Match Fixture & Matchday Predictor CLI:**
   - Custom head-to-head preview (`--home "Liverpool" --away "Arsenal"`), full matchday slate (`--matchday 38`), or batch CSV (`--fixtures-csv path.csv --output-csv out.csv`).
   - Outputs pre-match Elo, `P(H / D / A)`, Upset Risk %, `Over 2.5 %`, `BTTS %`, Top-5 exact scorelines with probabilities, and 5 sampled parallel-universe scorelines.

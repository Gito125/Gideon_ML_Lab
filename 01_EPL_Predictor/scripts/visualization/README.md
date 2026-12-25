# Visualization Suite (`Charts 01–26`, 300 DPI)

All charts share the colorblind-safe Okabe-Ito publication theme in `viz_style.py`, scale adaptively across **5 seasons (Phase 1)**, **10 seasons (Phase 2)**, and **20 seasons (Phase 3)**, and export at **300 DPI** into `visualizations/`:

1. **`01_plot_eda.py` (`Charts 01–04`):** Adaptive multi-season outcome mix, Home vs. Away goals & SOT distributions, Home-advantage dumbbell breakdown, data completeness audit.
2. **`02_plot_team_strength.py` (`Charts 05–08`):** Multi-season custom Elo spotlight trajectories, Elo spread by season, Attack vs. Defense quadrant map, newly promoted clubs cold-start curve.
3. **`03_plot_features.py` (`Charts 09–12`):** Lower-triangle Spearman correlation heatmap (Train), outcome class separation across top 6 features, empirical Elo-diff win probability curves, Train/Val/Test temporal drift audit.
4. **`04_plot_model_comparison.py` (`Charts 13–16` — Validation `2024-25`):** Phase-filtered model leaderboard vs. Train-Prior floor & Bookmaker ceiling, top-3 normalized confusion matrices, calibration reliability diagrams, Validation log-loss permutation feature importance.
5. **`05_plot_test_and_champion.py` (`Charts 17–23` — Test `2025-26` Showdown & Champion Spotlight):**
   - *Finalist Showdown (`17–20`):* Multi-metric Test scorecard, Matchday `1→38` cumulative Log-Loss race, side-by-side Test confusion matrices & probability KDEs, finalist disagreement scatter.
   - *Solo Champion Spotlight (`21–23`):* Champion calibration vs. Bookmaker Odds, club-by-club Expected vs. Actual `2025-26` points dumbbell, Top 8 High-Confidence Hits vs. Top 8 Shock Upsets.
6. **`../simulation/monte_carlo.py` (`Charts 24–25` — Level B Season Simulation):** 10,000-run Gamma-Poisson + Dixon-Coles simulated `2025-26` Premier League table with 90% point intervals & UCL/Relegation zones (`24`), and `20×20` finish-position probability matrix (`25`).
7. **`06_plot_phase_comparison.py` (`Charts 26–28` + Markdown Report & CSV):**
   - `26_cross_phase_benchmark.png`: Side-by-side comparison of Phase 1 (`5s`), Phase 2 (`10s`), and Phase 3 (`20s`) on locked `2024-25` Validation and `2025-26` Test.
   - `27_cross_phase_models_and_simulation.png`: All 10 model/ensemble families Validation Log-Loss heatmap across Phases 1–3 + Level B Monte Carlo `2025-26` table Points MAE & Spearman $\rho$.
   - `28_cross_phase_test_scaling.png`: Single, clean **Hybrid (Bars + Connected Trend Line)** chart comparing `2025-26` Test Log Loss (`Best Single Model` vs. `Best Ensemble` vs. `Bookmaker Odds`) across Phases 1, 2, and 3.
   - Also writes `reports/generated/cross_phase_comparison_report.md` and `reports/generated/cross_phase_comparison.csv`.
8. **`07_plot_prem_table_graphics.py` (`Chart 29` + Live/Pre-Season `2026-27` Broadcast Visuals):**
   - `29_prem_table_broadcast_2025_26.png`: TV/broadcast-style Premier League table graphic rendered straight from `simulated_league_table_2025_26.csv` (zero retraining).
   - `preseason_2026_27_prem_table.png`, `live_2026_27_prem_table.png`, and `live_2026_27_title_and_relegation.png`: Broadcast standings & Title/Top-4/Relegation odds charts powered by `live_season_updater.py`.

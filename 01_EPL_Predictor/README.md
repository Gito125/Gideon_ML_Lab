# 01 — EPL Predictor

## 1. Project Overview

EPL Predictor is an educational football-analytics project built around two connected tasks:

**Level A — Pre-Match Outcome Prediction**

Using only information available **before kick-off**, predict calibrated probabilities for:
- **Home Win (`H`)**
- **Draw (`D`)**
- **Away Win (`A`)**

Predicting well-calibrated probabilities (not just class labels) is essential because the season simulator consumes those probabilities directly.

**Level B — League-Season & Fixture Simulation**

Use the Test Champion's calibrated match probabilities to:
- Generate an **exact 380-match fixture & scoreline ledger** (`predicted_fixtures_2025_26.csv`) powered by an **Overdispersed Gamma-Poisson (Negative Binomial) + Dixon-Coles** joint scoreline grid — pairing rational modal picks (`pred_scoreline`) with realistic sampled chaos scorelines (`sampled_sim_scoreline`: natural `5-1` blowouts, `3-3` draws, and `1-2` upsets), plus `Over 2.5 %`, `BTTS %`, and `Upset Risk %`.
- Run **10,000 vectorized Monte Carlo simulations** of the 380-match Premier League season (with official `Points → Goal Difference → Goals For` tie-breakers) to estimate Title %, Top-4 %, Relegation %, Expected Points (with 90% confidence intervals), and finish-position matrices (`simulated_league_table_2025_26.csv`).
- Predict custom head-to-head matchups, full matchdays, or upcoming CSV slates anytime via `scripts/simulation/predict_fixtures.py`.

---

## 2. Project Phases & Season Windows (`EPL_PHASE=1 | 2 | 3`)

All three historical windows are built into `scripts/config.py` (with all 44 historical EPL clubs mapped back to `2005-06` and automatic recency sample-weight tuning in Phases 2–3) while locking **`2024-25` (Validation)** and **`2025-26` (Test)** for strict apples-to-apples cross-phase benchmarking:

| Phase | Env Switch | Historical Window | Seasons Covered | Matches | Purpose |
|---|---|---|---|---:|---|
| **Phase 1** | `EPL_PHASE=1` *(default)* | **5 completed seasons** | **`2021-22` through `2025-26`** | **1,900** | Full end-to-end pipeline, pre-match Elo & form features, baselines, 7 tuned ML models + 3 OOF ensembles, principled Test Finalist Showdown, 26 publication-grade charts, fixture predictor CLI, and 10,000-run Gamma-Poisson + Dixon-Coles season simulation |
| **Phase 2** | `EPL_PHASE=2` | 10 completed seasons | `2016-17` through `2025-26` | 3,800 | Test whether broader 10-year history + recency decay improves calibration and generalization |
| **Phase 3** | `EPL_PHASE=3` | 20 completed seasons | `2006-07` through `2025-26` | 7,600 | Test 20-year long-horizon history vs. tactical/era drift with exponential recency weighting |

### Phase 1 Chronological Split & Principled Test Showdown (`2021-22` through `2025-26`)

Football is strictly time-ordered—**never randomly shuffle matches across time**.

| Split | Seasons | Matches | Role |
|---|---|---:|---|
| **Train** | `2021-22`, `2022-23`, `2023-24` | 1,140 | Fit scalers, imputers, encoders, base models, and chronological Train-OOF ensemble weights |
| **Validation** | `2024-25` | 380 | Tune hyperparameters, compare feature sets, and select two principled finalists: **Best Single Model** and **Best Ensemble** |
| **Test** | `2025-26` | 380 | **Finalist Showdown** — refit the two finalists on `2021-22`–`2024-25`, compare both side-by-side against Bookmaker Odds on `2025-26`, crown the Test Champion, and simulate the `2025-26` league table |

---

## 3. Data Sources & Provenance (Phase 1)

1. **OpenFootball JSON (Fixtures & Scoreline Backbone)** — `https://raw.githubusercontent.com/openfootball/football.json/master/{season}/en.1.json` (`2021-22` … `2025-26`)
2. **Football-Data.co.uk CSVs (Match Statistics & Championship Priors)** — `https://www.football-data.co.uk/mmz4281/{code}/{division}.csv` (`E0` Premier League + `E1` Championship priors for newly promoted clubs: shots, shots on target, corners, fouls, yellow/red cards, referee, and external benchmark odds)
3. **ClubElo API (Optional External Rating)** — `http://api.clubelo.com/{TeamName}` (gracefully optional; `feature_engineering/01_elo.py` computes our own transparent Championship-seeded EPL Elo)
4. **Understat via `soccerdata` (Optional xG)** — gracefully optional when blocked; shot & shot-on-target dominance features cover chance creation cleanly.

---

## 4. Environment Setup & End-to-End Execution Order

```bash
cd 01_EPL_Predictor
uv venv
uv pip install -r requirements.txt
```

### Step 1 — Data Processing (`data/raw/` → `data/processed/matches_clean.parquet`)
```bash
uv run python scripts/data_processing/01_download_data.py \
  && uv run python scripts/data_processing/02_load_data.py \
  && uv run python scripts/data_processing/03_validate_data.py \
  && uv run python scripts/data_processing/04_clean_matches.py \
  && uv run python scripts/data_processing/05_build_match_table.py
```

### Step 2 — Feature Engineering & EDA/Feature Visuals (`Charts 01–12`)
```bash
uv run python scripts/feature_engineering/04_build_features.py \
  && uv run python scripts/visualization/01_plot_eda.py \
  && uv run python scripts/visualization/02_plot_team_strength.py \
  && uv run python scripts/visualization/03_plot_features.py
```

### Step 3 — Baselines, Fine-Tuned Models & Validation Visuals (`Charts 13–16`)
```bash
uv run python scripts/models/baselines/train.py --reset-leaderboard \
  && uv run python scripts/models/logistic_regression/train.py \
  && uv run python scripts/models/knn/train.py \
  && uv run python scripts/models/svm/train.py \
  && uv run python scripts/models/decision_tree/train.py \
  && uv run python scripts/models/random_forest/train.py \
  && uv run python scripts/models/gradient_boosting/train.py \
  && uv run python scripts/models/xgboost/train.py \
  && uv run python scripts/models/ensemble/train.py \
  && uv run python scripts/visualization/04_plot_model_comparison.py
```

### Step 4 — Test Finalist Showdown, Champion Spotlight, Season Simulation & Cross-Phase Benchmark (`Charts 17–26` + CSVs)
```bash
uv run python scripts/models/ensemble/train.py --evaluate-test \
  && uv run python scripts/visualization/05_plot_test_and_champion.py \
  && uv run python scripts/simulation/monte_carlo.py \
  && uv run python scripts/visualization/06_plot_phase_comparison.py
```

### Step 5 — Live `2026-27` Season Predictor, Broadcast Prem Table Graphics & Fixture CLI (Zero Retraining!)
```bash
# 1. Broadcast-style Prem table graphic for your completed 2025-26 simulation (no retraining)
uv run python scripts/visualization/07_plot_prem_table_graphics.py --only-2025-26

# 2. Live 2026-27 Auto-Updater (auto-picks best saved Phase Champion, zero retraining!):
#    - Creates frozen Day-0 Pre-Season predictions for ALL 380 matches on first run
#    - Downloads latest 2026-27 scores/stats, locks in played points, simulates remaining fixtures 10,000x
#    - Exports broadcast Prem tables (preseason + live), Title/Relegation odds chart & week-by-week history CSV
uv run python scripts/simulation/live_season_updater.py --phase auto

# Optional flags:
#   --phase auto|1|2|3     (override which saved phase's Champion powers predictions)
#   --no-download          (run offline using cached 2026-27 raw files)
#   --rebuild-preseason    (regenerate the frozen Day-0 380-match Pre-Season baseline)

# 3. Standalone Head-to-Head & Matchday Predictor CLI
uv run python scripts/simulation/predict_fixtures.py --home "Liverpool" --away "Arsenal"
uv run python scripts/simulation/predict_fixtures.py --matchday 38
```

> **Moving to Phase 2 (10 seasons) or Phase 3 (20 seasons) later:** prefix Steps 1–4 with `EPL_PHASE=2` (or `EPL_PHASE=3`). `--reset-leaderboard` resets only the active phase's rows in `experiment_leaderboard.csv`, so `06_plot_phase_comparison.py` automatically benchmarks Phase 1 vs. Phase 2 vs. Phase 3 side-by-side!

---

## 5. Directory Structure

```text
01_EPL_Predictor/
├── README.md
├── requirements.txt
├── logs/                           # Git-ignored structured log files
├── data/
│   ├── raw/                        # Untouched downloads + provenance_manifest.json
│   └── processed/                  # matches_clean.parquet, championship_priors.parquet, matches_features.parquet
├── scripts/
│   ├── config.py                   # Phase 1 seasons, source URLs, paths, canonical team names
│   ├── utils/
│   │   ├── logging_setup.py        # Structured file & console logging helpers
│   │   └── terminal_ui.py          # Shared Rich colored banners, progress bars & tables
│   ├── data_processing/            # 01_download_data.py .. 05_build_match_table.py
│   ├── feature_engineering/        # 01_elo.py .. 04_build_features.py (147 leakage-audited features)
│   ├── evaluation/                 # splits.py, metrics.py, calibration.py
│   ├── models/
│   │   ├── common.py               # Top-15 & Compact-22 feature sets, artifact I/O, report tables
│   │   ├── baselines/train.py      # Most-Frequent, Train-Prior, Elo-Only, Bookmaker Odds
│   │   ├── logistic_regression/train.py
│   │   ├── knn/train.py
│   │   ├── svm/train.py
│   │   ├── decision_tree/train.py
│   │   ├── random_forest/train.py
│   │   ├── gradient_boosting/train.py
│   │   ├── xgboost/train.py
│   │   └── ensemble/train.py       # OOF Soft-Vote, Stacking & Single-vs-Ensemble Test Showdown
│   ├── visualization/
│   │   ├── viz_style.py            # Shared 300-DPI Okabe-Ito publication theme
│   │   ├── 01_plot_eda.py          # Charts 01–04
│   │   ├── 02_plot_team_strength.py# Charts 05–08
│   │   ├── 03_plot_features.py     # Charts 09–12
│   │   ├── 04_plot_model_comparison.py # Charts 13–16 (Validation 2024-25)
│   │   ├── 05_plot_test_and_champion.py # Charts 17–23 (Test 2025-26 Showdown & Champion Spotlight)
│   │   ├── 06_plot_phase_comparison.py  # Charts 26–28 (Cross-Phase Benchmark, Model Matrix & Hybrid Test Scaling)
│   │   └── 07_plot_prem_table_graphics.py # Broadcast Prem Table Graphics (2025-26, Pre-Season & Live 2026-27)
│   └── simulation/
│       ├── monte_carlo.py          # Level B: Gamma-Poisson + Dixon-Coles 10,000-run table, ledger + Charts 24–25
│       ├── predict_fixtures.py     # Standalone head-to-head, matchday & CSV fixture predictor CLI
│       └── live_season_updater.py  # Two-layer 2026-27 Pre-Season (380-match) + Live Updating Season Forecaster
├── notebooks/                      # Optional interactive scratchpad notebooks
├── models/                         # Git-ignored fitted .joblib models & prediction CSVs
├── visualizations/                 # Git-ignored exported 300-DPI PNG charts (01..28)
└── reports/generated/              # Validation report, leaderboard, fixture ledger & simulated table CSVs
```

## 6. Entire Pipeline in One Go

Run the complete pipeline from data download through cross-phase comparison:

```bash
cd 01_EPL_Predictor

uv run python scripts/data_processing/01_download_data.py --skip-clubelo --skip-understat \
    && uv run python scripts/data_processing/02_load_data.py \
    && uv run python scripts/data_processing/03_validate_data.py \
    && uv run python scripts/data_processing/04_clean_matches.py \
    && uv run python scripts/data_processing/05_build_match_table.py \
    && uv run python scripts/feature_engineering/04_build_features.py \
    && uv run python scripts/visualization/01_plot_eda.py \
    && uv run python scripts/visualization/02_plot_team_strength.py \
    && uv run python scripts/visualization/03_plot_features.py \
    && uv run python scripts/models/baselines/train.py --reset-leaderboard \
    && uv run python scripts/models/logistic_regression/train.py \
    && uv run python scripts/models/knn/train.py \
    && uv run python scripts/models/svm/train.py \
    && uv run python scripts/models/decision_tree/train.py \
    && uv run python scripts/models/random_forest/train.py \
    && uv run python scripts/models/gradient_boosting/train.py \
    && uv run python scripts/models/xgboost/train.py \
    && uv run python scripts/models/ensemble/train.py \
    && uv run python scripts/visualization/04_plot_model_comparison.py \
    && uv run python scripts/models/ensemble/train.py --evaluate-test \
    && uv run python scripts/visualization/05_plot_test_and_champion.py \
    && uv run python scripts/simulation/monte_carlo.py \
    && uv run python scripts/visualization/06_plot_phase_comparison.py

```

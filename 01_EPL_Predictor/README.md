# 01: EPL Predictor

## Problem, Research Question & Test Finding

- **Problem:** Predicting Premier League match outcomes and full-season league standings before kick-off is difficult because football is low-scoring, noisy, and non-stationary, while raw accuracy rewards ignoring draws.
- **Research Question:** *Can a strictly pre-match calibrated ensemble trained on 20 seasons of match history (`7,600` matches, `147` leakage-checked features, excluding bookmaker odds as inputs) approach bookmaker market calibration and accurately simulate the full 380-match league table?*
- **Test Finding (Locked `2025-26` Test, `380` matches):** **Partially confirmed.** `Ensemble: Stacking (Time-OOF)` achieves `Log Loss = 1.0256`, `3-class Brier = 0.6171`, `Macro ECE = 0.0394`, and `10,000`-run Monte Carlo league-table `MAE = 6.33 pts` (Spearman `0.803`) vs. Development-Prior floor (`Log Loss = 1.0820`, `Brier = 0.6551`), coming close to Bookmaker Odds (`Log Loss = 1.0153`, `Brier = 0.6100`) without using odds as features.

## 1. Project Overview

EPL Predictor is an educational football-analytics project built around two connected tasks:

**Level A: Pre-Match Outcome Prediction**

Using only information available **before kick-off**, predict calibrated probabilities for:
- **Home Win (`H`)**
- **Draw (`D`)**
- **Away Win (`A`)**

Predicting well-calibrated probabilities (not just class labels) is essential because the season simulator consumes those probabilities directly.

**Level B: League-Season & Fixture Simulation**

Use the Test Champion's calibrated match probabilities to:
- Generate an **exact 380-match fixture & scoreline ledger** (`predicted_fixtures_2025_26.csv`) powered by an **Overdispersed Gamma-Poisson (Negative Binomial) + Dixon-Coles** joint scoreline grid: pairing rational modal picks (`pred_scoreline`) with realistic sampled chaos scorelines (`sampled_sim_scoreline`: natural `5-1` blowouts, `3-3` draws, and `1-2` upsets), plus `Over 2.5 %`, `BTTS %`, and `Upset Risk %`.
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

> **Locked 2025-26 Test Headline (Phase 3, 20 seasons):** `Ensemble: Stacking (Time-OOF)` achieves `Log Loss = 1.0256`, `3-class Brier = 0.6171`, `Macro ECE = 0.0394`, and `10,000`-run Monte Carlo league-table `MAE = 6.33 pts` (Spearman `0.803`), vs. Bookmaker Odds (`Log Loss = 1.0153`, `Brier = 0.6100`, `ECE = 0.0400`) and Development-Prior floor (`Log Loss = 1.0820`, `Brier = 0.6551`).

### Phase 1 Chronological Split & Principled Test Showdown (`2021-22` through `2025-26`)

Football is strictly time-ordered-**never randomly shuffle matches across time**.

| Split | Seasons | Matches | Role |
|---|---|---:|---|
| **Train** | `2021-22`, `2022-23`, `2023-24` | 1,140 | Fit scalers, imputers, encoders, base models, and chronological Train-OOF ensemble weights |
| **Validation** | `2024-25` | 380 | Tune hyperparameters, compare feature sets, and select two principled finalists: **Best Single Model** and **Best Ensemble** |
| **Test** | `2025-26` | 380 | **Finalist Showdown**: refit the two finalists on `2021-22`–`2024-25`, compare both side-by-side against Bookmaker Odds on `2025-26`, crown the Test Champion, and simulate the `2025-26` league table |

---

## 3. Data Sources & Provenance (Phase 1)

1. **OpenFootball JSON (Fixtures & Scoreline Backbone)**: `https://raw.githubusercontent.com/openfootball/football.json/master/{season}/en.1.json` (`2021-22` … `2025-26`)
2. **Football-Data.co.uk CSVs (Match Statistics & Championship Priors)**: `https://www.football-data.co.uk/mmz4281/{code}/{division}.csv` (`E0` Premier League + `E1` Championship priors for newly promoted clubs: shots, shots on target, corners, fouls, yellow/red cards, referee, and external benchmark odds)
3. **ClubElo API (Optional External Rating)**: `http://api.clubelo.com/{TeamName}` (gracefully optional; `feature_engineering/01_elo.py` computes our own transparent Championship-seeded EPL Elo)
4. **Understat via `soccerdata` (Optional xG)**: gracefully optional when blocked; shot & shot-on-target dominance features cover chance creation cleanly.

---

## 4. Environment Setup & End-to-End Execution Order

Requires `uv` and **Python `3.15`** (matching the pinned `.venv` used to train the models):

```bash
cd 01_EPL_Predictor

# 1. Create Python 3.15 virtual environment and install dependencies
uv venv --python 3.15 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# 2. Verify pipeline execution plan (--dry-run modifies zero files)
EPL_PHASE=1 .venv/bin/python scripts/run_pipeline.py --dry-run
EPL_PHASE=2 .venv/bin/python scripts/run_pipeline.py --dry-run
EPL_PHASE=3 .venv/bin/python scripts/run_pipeline.py --dry-run

# 3. Run any phase end-to-end in one command (5, 10, or 20 seasons)
EPL_PHASE=1 .venv/bin/python scripts/run_pipeline.py
EPL_PHASE=2 .venv/bin/python scripts/run_pipeline.py
EPL_PHASE=3 .venv/bin/python scripts/run_pipeline.py
```

### Step 1: Data Processing (`data/raw/` → `data/processed/matches_clean.parquet`)
```bash
uv run python scripts/data_processing/01_download_data.py \
  && uv run python scripts/data_processing/02_load_data.py \
  && uv run python scripts/data_processing/03_validate_data.py \
  && uv run python scripts/data_processing/04_clean_matches.py \
  && uv run python scripts/data_processing/05_build_match_table.py
```

### Step 2: Feature Engineering & EDA/Feature Visuals (`Charts 01–12`)
```bash
uv run python scripts/feature_engineering/04_build_features.py \
  && uv run python scripts/visualization/01_plot_eda.py \
  && uv run python scripts/visualization/02_plot_team_strength.py \
  && uv run python scripts/visualization/03_plot_features.py
```

### Step 3: Baselines, Fine-Tuned Models & Validation Visuals (`Charts 13–16`)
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

### Step 4: Test Finalist Showdown, Champion Spotlight, Season Simulation & Cross-Phase Benchmark (`Charts 17–29` + CSVs)
```bash
uv run python scripts/models/ensemble/train.py --evaluate-test \
  && uv run python scripts/visualization/05_plot_test_and_champion.py \
  && uv run python scripts/simulation/monte_carlo.py \
  && uv run python scripts/visualization/06_plot_phase_comparison.py \
  && uv run python scripts/visualization/07_plot_prem_table_graphics.py --only-2025-26
```

### Step 5: Live `2026-27` Season Predictor & Broadcast Graphics (Zero Retraining!)
```bash
# Run once to lock Day-0 Pre-Season 380-match predictions + live mid-season forecast,
# then re-run every matchweek to refresh scores, projected table & all correlating PNGs:
uv run python scripts/simulation/live_season_updater.py --phase auto \
  && uv run python scripts/visualization/07_plot_prem_table_graphics.py
```

> **Switching between Phases (`1` = 5s, `2` = 10s, `3` = 20s):** either edit `ACTIVE_PHASE` in `scripts/config.py` (line 60) or prefix commands with `EPL_PHASE=2` / `EPL_PHASE=3`. `--reset-leaderboard` resets only the active phase's rows and `*_phase{N}.joblib` models, keeping earlier phases intact so `06_plot_phase_comparison.py` compares all three phases automatically!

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

## 6. Entire Historical Pipeline in One Go (With All 29 Correlating Charts)

Run the complete training, evaluation, simulation, cross-phase comparison, and broadcast table graphic pipeline for the active `ACTIVE_PHASE` in `scripts/config.py`:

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
  && uv run python scripts/visualization/06_plot_phase_comparison.py \
  && uv run python scripts/visualization/07_plot_prem_table_graphics.py --only-2025-26
```

---

## 7. Everyday Live Season & Fixture Use Cases (Zero Retraining)

Once your models are saved in `models/`, you never need to retrain to forecast live seasons or individual fixtures:

### Use Case A: Weekly `2026-27` Auto-Update + Correlating Prem Table & Odds Graphics
Run after any Premier League matchweek to pull new scores/stats, lock in actual points, re-simulate the remaining fixtures 10,000 times, append a snapshot to `live_2026_27_history.csv`, and regenerate all broadcast visuals:
```bash
cd 01_EPL_Predictor

uv run python scripts/simulation/live_season_updater.py \
  && uv run python scripts/visualization/07_plot_prem_table_graphics.py
```
**Outputs generated:**
- `reports/generated/live_2026_27_projected_table.csv` & `live_2026_27_remaining_fixtures.csv` & `live_2026_27_history.csv`
- `visualizations/live_2026_27_prem_table.png` (TV-style standings with `Now Pts`, `Proj Final Pts`, `Δ Pre-Szn`, `Title %`, `Top-4 %`, `Releg %`)
- `visualizations/live_2026_27_title_and_relegation.png` (Title/UCL contenders & Relegation battle bar chart)

### Use Case B: Fresh Predetermined Full-Season Prediction (All 380 Matches From Day 0) + Graphics
Use `--rebuild-preseason` when starting a new season (after updating `LIVE_SEASON` in `scripts/config.py`) or if you want to overwrite the frozen Day-0 baseline with a specific phase (`--phase 1`, `2`, `3`, or `auto`):
```bash
cd 01_EPL_Predictor

uv run python scripts/simulation/live_season_updater.py --phase auto --rebuild-preseason \
  && uv run python scripts/visualization/07_plot_prem_table_graphics.py
```
**Outputs generated:**
- `reports/generated/preseason_2026_27_all_380_fixtures.csv` (predetermined predictions for all 380 matches before Matchday 1)
- `reports/generated/preseason_2026_27_table.csv`
- `visualizations/preseason_2026_27_prem_table.png`

### Use Case C: Offline Re-Run or Compare Different Saved Phase Champions (`1` vs `2` vs `3`)
```bash
cd 01_EPL_Predictor

# Run offline from cached 2026-27 raw files using Phase 1, Phase 2, or Phase 3 models:
uv run python scripts/simulation/live_season_updater.py --phase 3 --no-download \
  && uv run python scripts/visualization/07_plot_prem_table_graphics.py
```

### Use Case D: Broadcast Table Graphic Only (No Simulation Re-Run)
```bash
cd 01_EPL_Predictor

# Refresh only the completed 2025-26 Broadcast Prem Table (29_prem_table_broadcast_2025_26.png):
uv run python scripts/visualization/07_plot_prem_table_graphics.py --only-2025-26

# Refresh ALL available Broadcast Prem Table & Odds graphics (2025-26 + Pre-Season + Live 2026-27):
uv run python scripts/visualization/07_plot_prem_table_graphics.py
```

### Use Case E: On-Demand Head-to-Head, Matchday, or Custom CSV Fixture Predictions
```bash
cd 01_EPL_Predictor

# Single head-to-head matchup (Top-5 exact scorelines, Over 2.5 %, BTTS %, Upset Risk %, 5 parallel samples):
uv run python scripts/simulation/predict_fixtures.py --home "Liverpool" --away "Arsenal"

# Full matchday slate (1..38):
uv run python scripts/simulation/predict_fixtures.py --matchday 38 --season 2025-26

# Batch upcoming CSV (columns: home_team,away_team):
uv run python scripts/simulation/predict_fixtures.py --fixtures-csv upcoming.csv --output-csv reports/generated/custom_preds.csv
```

### Use Case F: Rolling Forward to a Future Season (e.g., `2027-28`)
1. Open `scripts/config.py` and update `LIVE_SEASON = "2027-28"` (and add any brand-new promoted club to `TEAM_NAME_MAP` if not already among the 51 mapped clubs).
2. Run **Use Case B** (`live_season_updater.py --rebuild-preseason && 07_plot_prem_table_graphics.py`) before Matchday 1 to freeze your Day-0 380-match prediction, then run **Use Case A** after every matchweek!

---

## 8. How it works in simple terms

- **Goal (3-class classification + simulation):** To predict the probability of a Home win (`H`), Draw (`D`) or Away win (`A`) for each match based on what is known pre-kick off. This is then used to simulate the 380 matches 10k times to give Title, Top-4 and Relegation probabilities.
- The 3 phases (`EPL_PHASE=1|2|3`) test progressively more football history (5, 10 and 20 seasons) but keep the same Validation (`2024-25`) and Locked Test (`2025-26`) seasons allowing like for like comparison.
- Key features include turning past match stats into pre-match Elo-strengths (seeded from Championship tables for new teams), rolling form (goals, shots, shots on target), attack/defence and home/away. No data from the actual game is allowed (data-leakage).
- Models & hyper-parameters: Simple baselines (always choose H, historical priors, Elo’s only, bookies odds). Then 7 classifiers (Logistic regression, KNN, SVM, DT, RF, GBM, XGBoost) and 3 ensembles. Hyper-parameters (tree depth, regularisation, num neighbours) are set via the validation to avoid over-fitting.
- **How we grade models:** We focus on **probability quality** (`Log Loss` and `Brier Score`), not just raw accuracy, because a confident wrong prediction should be penalized more than a cautious one, and the season simulator relies on honest probabilities.

---

## 9. Honest Limitations & Weak Spots

1. **Close to the bookmaker market, does not beat it:** Closing bookmaker odds achieve `Log Loss = 1.0153` and `Brier = 0.6100` on `2025-26` vs. `1.0256` / `0.6171` for the champion ensemble, because bookmakers price live team news that historical match stats do not see.
2. **Trivial prior calibration floor:** The constant development-prior baseline achieves a lower `Macro ECE` (`0.0199`) than the champion (`0.0394`) despite poor discrimination (`Log Loss = 1.0820`), so calibration must always be read alongside proper scoring rules.
3. **Missing live pre-match context:** The feature pipeline has no injury lists, starting XI lineups, transfer-window signings, managerial changes, or weather feeds; newly promoted clubs rely on Championship priors until early Premier League matches accumulate.
4. **Live simulator vs. locked test refit:** Locked test metrics refit finalists on train + validation (`2006-07` to `2024-25`), while the live local simulator loads saved train-only base artifacts (max probability difference `0.0543` on `2025-26`). Not intended for real-money wagering.

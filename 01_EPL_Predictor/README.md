# 01 — EPL Predictor

## 1. Project Overview

EPL Predictor is an educational football-analytics project built around two connected tasks:

**Level A — Pre-Match Outcome Prediction**

Using only information available **before kick-off**, predict calibrated probabilities for:
- **Home Win (`H`)**
- **Draw (`D`)**
- **Away Win (`A`)**

Predicting well-calibrated probabilities (not just class labels) is essential because the season simulator consumes those probabilities directly.

**Level B — League-Season Simulation**

Use predicted match probabilities to run Monte Carlo simulations (e.g., 10,000 runs) of a 380-match Premier League season to estimate:
- Title probability
- Top-4 / European qualification probability
- Expected points and final league position
- Relegation probability

---

## 2. Project Phases & Season Windows

This project progresses through three structured phases so we can test whether recent football patterns generalize better than older eras.

| Phase | Status | Historical Window | Seasons Covered | Matches | Purpose |
|---|---|---|---|---:|---|
| **Phase 1** | **Active (Current)** | **5 completed seasons** | **`2021-22` through `2025-26`** | **1,900** | Build end-to-end pipeline, rich team-strength features, baselines, models, visualizations, and honest evaluation on recent football |
| **Phase 2** | Planned | 8–10 completed seasons | `2016-17` through `2025-26` | 3,800 | Test whether broader recent history improves calibration and generalization |
| **Phase 3** | Planned | 15–20 completed seasons | `2006-07` through `2025-26` | 5,700–7,600 | Test long-horizon history vs. tactical/era drift (and experiment with recency weighting) |

### Phase 1 Chronological Split (`2021-22` through `2025-26`)

Football is strictly time-ordered—**never randomly shuffle matches across time**.

| Split | Seasons | Matches | Role |
|---|---|---:|---|
| **Train** | `2021-22`, `2022-23`, `2023-24` | 1,140 | Fit scalers, imputers, encoders, and model parameters |
| **Validation** | `2024-25` | 380 | Tune hyperparameters, compare feature sets, calibrate probabilities, and select winning models |
| **Test** | `2025-26` | 380 | **Locked until the end** — final unbiased evaluation on the newest completed season |

---

## 3. Data Sources & Provenance (Phase 1)

OpenFootball JSON alone only provides dates, teams, and scorelines. To capture real team strength and match performance, Phase 1 combines four complementary sources:

1. **OpenFootball JSON (Fixtures & Scoreline Backbone)**
   - Repo: `https://github.com/openfootball/football.json`
   - Raw per-season URL pattern:
     `https://raw.githubusercontent.com/openfootball/football.json/master/{season}/en.1.json`
     (e.g., `2021-22/en.1.json` … `2025-26/en.1.json`)
   - Provides: Matchday round, date, home/away club names, half-time and full-time scores.
2. **Football-Data.co.uk CSVs (Match Statistics & Championship Priors)**
   - Premier League (`E0.csv`):
     `https://www.football-data.co.uk/mmz4281/{YYMM}/E0.csv`
     (`2122`, `2223`, `2324`, `2425`, `2526`)
   - Championship (`E1.csv` — for newly promoted clubs' prior-season form):
     `https://www.football-data.co.uk/mmz4281/{YYMM}/E1.csv`
   - Provides: Shots (`HS`/`AS`), shots on target (`HST`/`AST`), corners (`HC`/`AC`), fouls (`HF`/`AF`), yellow/red cards (`HY`/`AY`/`HR`/`AR`), referee, and optional market odds for an external benchmark.
3. **ClubElo API (Historical Pre-Match Team Strength)**
   - Team history endpoint: `http://api.clubelo.com/{TeamName}`
   - Date snapshot endpoint: `http://api.clubelo.com/{YYYY-MM-DD}`
   - Provides: Continuous European + domestic Elo strength ratings for every English club, including newly promoted Championship sides.
4. **Understat via `soccerdata` (Expected Goals & Pressing Quality)**
   - Library: `soccerdata` (`sd.Understat(leagues="ENG-Premier League", seasons=...)`)
   - Provides: Match-level Expected Goals (`xG`, `xGA`), non-penalty xG (`npxG`), pressing intensity (`PPDA`), and `deep` completions.

### Provenance & Ethics Checklist
Before using any downloaded file:
1. Check each source's licence and terms of use for educational/ML research.
2. Save raw downloads untouched inside `data/raw/<source>/`.
3. Record exact URL, retrieval timestamp, season coverage, and schema notes in `data/raw/provenance_manifest.json`.
4. Harmonize club names explicitly (e.g., `Man United` vs. `Manchester United FC` vs. `Man Utd`) and log every mapping.

---

## 4. Environment Setup

This project uses [uv](https://docs.astral.sh/uv/) for Python environment management:

```bash
cd 01_EPL_Predictor
uv venv
uv pip install -r requirements.txt
```

Run Python scripts through `uv run`:

```bash
uv run python scripts/data_processing/01_download_data.py
```

---

## 5. Directory Structure & Workflow Order

Every Python script below is a **comment-only blueprint** containing step-by-step ML engineering guidelines, logging checklists, formulas, and pitfalls for you to implement.

```text
01_EPL_Predictor/
├── README.md
├── requirements.txt
├── logs/                           # Pipeline & experiment log files
├── data/
│   ├── raw/                        # Untouched downloads (openfootball/, football_data/, clubelo/, understat/)
│   └── processed/                  # Cleaned match table & pre-match feature table
├── scripts/
│   ├── config.py                   # Phase 1 seasons, source URLs, paths, canonical team names
│   ├── utils/
│   │   └── logging_setup.py        # Structured console + file logging guidelines
│   ├── data_processing/
│   │   ├── 01_download_data.py     # Fetch all 4 sources + write provenance_manifest.json
│   │   ├── 02_load_data.py         # Read raw files and audit schemas/shapes
│   │   ├── 03_validate_data.py     # Check 380 matches/season, duplicates, missing values
│   │   ├── 04_clean_matches.py     # Harmonize club names, dates, postponed fixtures
│   │   └── 05_build_match_table.py # Join all 4 sources into data/processed/matches_clean.parquet
│   ├── feature_engineering/
│   │   ├── 01_elo.py               # ClubElo alignment + custom EPL Elo & promoted-club priors
│   │   ├── 02_rolling_form.py      # Strictly pre-match shifted rolling form & rest days
│   │   ├── 03_team_strength.py     # Relative attack/defense, xG delta, H2H, promoted flags
│   │   └── 04_build_features.py    # Assemble matches_features.parquet + automated leakage audit
│   ├── visualization/              # Primary Python visualization scripts -> visualizations/
│   │   ├── 01_plot_eda.py          # Outcomes by season, home advantage, goals/xG, missingness
│   │   ├── 02_plot_team_strength.py# Elo trajectories, xG vs goals quadrants, promoted recovery
│   │   ├── 03_plot_features.py     # Correlations, class separation, Train/Val/Test drift check
│   │   └── 04_plot_model_comparison.py # Model leaderboard, confusion matrices, calibration curves
│   ├── evaluation/
│   │   ├── splits.py               # Chronological Train / Val / Test split & date assertions
│   │   ├── metrics.py              # Log loss, Brier score, F1, ROC-AUC, baseline comparisons
│   │   └── calibration.py          # Reliability curves, ECE, validation-only calibration
│   ├── models/
│   │   ├── baselines/train.py      # Majority class, home-advantage, Elo-only, odds benchmark
│   │   ├── logistic_regression/train.py
│   │   ├── knn/train.py
│   │   ├── svm/train.py
│   │   ├── decision_tree/train.py
│   │   ├── random_forest/train.py
│   │   ├── gradient_boosting/train.py
│   │   ├── xgboost/train.py
│   │   └── ensemble/train.py       # Voting & time-respecting stacking
│   └── simulation/
│       └── monte_carlo.py          # Level B: 10,000-run Premier League season simulator
├── notebooks/                      # Light starter notebooks (secondary to scripts)
├── models/                         # Saved fitted model artifacts & experiment metadata
├── visualizations/                 # Exported 300-DPI publication-quality charts
└── reports/                        # Experiment summaries and modeling decisions
```

---

## 6. Strict Data Leakage Rules

1. **Pre-match only:** Shots, corners, cards, xG, and goals from the match being predicted must **never** be used as input features for that match.
2. **Shift every rolling stat:** Compute rolling means/sums with `.shift(1)` (ordered chronologically per team) so the current match is always excluded.
3. **Pre-match Elo only:** Record each team's Elo *before* kick-off; update Elo only *after* the match finishes.
4. **Fit transformers on Train only:** Fit scalers, imputers, and encoders on `2021-22`–`2023-24`, then `.transform()` Validation and Test.
5. **Lock the Test set (`2025-26`):** Do not tune hyperparameters or select features on `2025-26`.

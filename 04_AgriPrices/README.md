# 04_AgriPrices - East African Agricultural Commodity Price Forecasting

## Problem, Research Question & Test Finding

- **Problem:** Staple food prices across Ugandan and East African markets swing sharply with harvest cycles, transport bottlenecks, and regional supply/FX shocks, leaving farmers, traders, and food-security planners without calibrated multi-month forecasts.
- **Research Question:** *Does a global multi-series regression ensemble trained across East African markets outperform per-market statistical and linear forecasters at 1- and 3-month horizons, and does pooling cross-border markets (Phase 2) improve accuracy during price shocks over single-country modeling (Phase 1)?*
- **Test Finding (Locked `2025-2026` Test Window):** **Confirmed at `h=1m` and `h=3m`, with an important `h=6m` cross-border bonus.** Global ensembles beat Seasonal Naive by `+47.2%` in Phase 1 Uganda (`0.6145` MASE, `12.21%` sMAPE) and `+52.1%` in Phase 2 East Africa (`1.6537` MASE, `7.99%` sMAPE), and beat per-series statistical and linear forecasters in both phases. On the exact `5,106`-row Uganda overlap at `h=1m`, Phase 2 pooled ties Phase 1 solo (`0.6178` vs. `0.6145` MASE) while serving all 5 countries and unlocking `+30.8%` gains at `h=6m` where Uganda-only data plateaued (`-2.6%`).

## Two-Phase Data Progression

| Phase | Env Var | Scope | Data Source & Licence |
|---|---|---|---|
| **Phase 1** | `AGRI_PHASE=1` | **Uganda Multi-Market Core** (43 markets, 2006–2026, 100% direct `actual` observations) | WFP Food Prices via HDX (`CC BY-IGO`) |
| **Phase 2** | `AGRI_PHASE=2` | **East Africa Cross-Border Expansion** (Uganda, Kenya, Tanzania, Rwanda, Ethiopia - 574 markets, 2000–2026) | WFP Food Prices via HDX (`CC BY-IGO`) |

## Model Zoo (11 Families, 20+ Candidates)

1. **Baselines (`baselines/`):** Last-Value Naive, Seasonal Naive (`t-12`), Damped Drift (12m), 3M Mean-Reversion.
2. **Classical Statistical Time-Series (`statistical_ts/`):** Per-Series Damped ETS (Holt-Winters), Per-Series Theta Forecaster, Per-Series AR(3)-Diff (ARIMA family).
3. **Linear & Robust Regression (`linear_models/`):** Global Ridge, ElasticNet, HuberRegressor, SGD Huber-L2.
4. **Kernel & Distance (`kernel_and_knn/`):** Temporal KNN (`k=25`, distance-weighted), LinearSVR.
5. **Decision Tree & Bagging (`bagging_trees/`):** Pruned DecisionTree, RandomForest (250 trees), ExtraTrees (300 trees).
6. **HistGradientBoosting (`hist_gbdt/`):** L2 Squared & MAE/L1 loss.
7. **XGBoost (`xgboost/`):** L2 Squared & Pseudo-Huber robust loss.
8. **LightGBM (`lightgbm/`):** L2, Huber, and L1/MAE loss.
9. **CatBoost / Huber GB (`catboost/`):** CatBoostRegressor (if installed on Python <=3.14) or Huber GradientBoostingRegressor (Python 3.15).
10. **Neural Forecasters (`neural_forecasters/`):** Compact MLP (64-32, ReLU) & Deep MLP (128-64-32, Tanh).
11. **Multi-Family Ensembles (`ensemble/`):** Equal-Weight Blend, Optimal Non-Negative Weighted Blend, Ridge Meta-Stacker, Huber Meta-Stacker + Split-Conformal 80% / 90% Price Intervals.

## Setup & Execution (Step-by-Step or Full Pipeline)

Requires `uv` and **Python `3.15`**:

```bash
cd 04_AgriPrices

# 1. Create Python 3.15 virtual environment and install pinned dependencies
uv venv --python 3.15 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# 2. Verify pipeline execution plan (--dry-run modifies zero files)
AGRI_PHASE=1 AGRI_HORIZON=1 .venv/bin/python scripts/run_pipeline.py --dry-run
AGRI_PHASE=2 AGRI_HORIZON=1 .venv/bin/python scripts/run_pipeline.py --dry-run

# 3. Run Phase 1 (Uganda Multi-Market Core: h=6, h=3, h=1 + horizon decay report)
AGRI_PHASE=1 AGRI_HORIZON=6 .venv/bin/python scripts/run_pipeline.py
AGRI_PHASE=1 AGRI_HORIZON=3 .venv/bin/python scripts/run_pipeline.py --skip-download
AGRI_PHASE=1 AGRI_HORIZON=1 .venv/bin/python scripts/run_pipeline.py --skip-download
AGRI_PHASE=1 .venv/bin/python scripts/forecasting/horizon_comparison.py

# 4. Run Phase 2 (East Africa Cross-Border Expansion + Cross-Phase Uganda Overlap)
AGRI_PHASE=2 AGRI_HORIZON=6 .venv/bin/python scripts/run_pipeline.py
AGRI_PHASE=2 AGRI_HORIZON=3 .venv/bin/python scripts/run_pipeline.py --skip-download
AGRI_PHASE=2 AGRI_HORIZON=1 .venv/bin/python scripts/run_pipeline.py --skip-download
AGRI_PHASE=2 .venv/bin/python scripts/forecasting/horizon_comparison.py
```

Or run each script individually to inspect every Rich CLI table step-by-step:

```bash
AGRI_PHASE=1 .venv/bin/python scripts/data_processing/01_download_data.py
AGRI_PHASE=1 .venv/bin/python scripts/data_processing/05_build_panel_table.py
AGRI_PHASE=1 .venv/bin/python scripts/feature_engineering/03_build_features.py
AGRI_PHASE=1 .venv/bin/python scripts/models/baselines/train.py --horizon 1
AGRI_PHASE=1 .venv/bin/python scripts/models/statistical_ts/train.py --horizon 1
AGRI_PHASE=1 .venv/bin/python scripts/models/linear_models/train.py --horizon 1
AGRI_PHASE=1 .venv/bin/python scripts/models/kernel_and_knn/train.py --horizon 1
AGRI_PHASE=1 .venv/bin/python scripts/models/bagging_trees/train.py --horizon 1
AGRI_PHASE=1 .venv/bin/python scripts/models/hist_gbdt/train.py --horizon 1
AGRI_PHASE=1 .venv/bin/python scripts/models/xgboost/train.py --horizon 1
AGRI_PHASE=1 .venv/bin/python scripts/models/lightgbm/train.py --horizon 1
AGRI_PHASE=1 .venv/bin/python scripts/models/catboost/train.py --horizon 1
AGRI_PHASE=1 .venv/bin/python scripts/models/neural_forecasters/train.py --horizon 1
AGRI_PHASE=1 .venv/bin/python scripts/models/ensemble/train.py --horizon 1
AGRI_PHASE=1 .venv/bin/python scripts/evaluation/regime_and_shock_audit.py
AGRI_PHASE=1 .venv/bin/python scripts/forecasting/shock_what_if_simulator.py
AGRI_PHASE=1 .venv/bin/python scripts/forecasting/predict_market_prices.py --market Kampala --commodity Maize
```

## Verified Test Results (2025-2026 Untouched Test Window)

All metrics below are copied directly from `reports/generated/test_finalists_summary_phase{1,2}.json`, `horizon_comparison_phase{1,2}.md`, and `cross_phase_comparison_report.md`.

### Headline Finalists (`h=1m`)

| Phase | Split (Train / Val / Test) | Baseline: Seasonal Naive MASE | Best Statistical TS MASE | Best Linear MASE | Best Single ML MASE | Champion (Selected by Val) | Champion Test MASE | Champion sMAPE | Conformal 80% / 90% Cov |
|---|---|---:|---:|---:|---:|---|---:|---:|---|
| **Phase 1 (Uganda)** | `13,051 / 5,596 / 5,106` | `1.1635` (`23.09%`) | `0.6480` (Theta) | `0.6339` (Huber) | `0.6134` (LightGBM L1) | Optimal Non-Negative Weighted Ensemble | **`0.6145`** (`+47.2%` vs SNaive) | `12.21%` | `72.9% / 84.5%` |
| **Phase 2 (East Africa)** | `201,900 / 18,526 / 23,509` | `3.4535` (`19.86%`) | `2.1591` (AR3-Diff) | `1.8371` (Huber) | `1.6418` (Quantile HistGBDT) | Optimal Non-Negative Weighted Ensemble | **`1.6537`** (`+52.1%` vs SNaive) | **`7.99%`** | **`82.3% / 90.5%`** |

### Multi-Horizon Decay (`h=1m` vs `h=3m` vs `h=6m`)

| Phase | `h=1m` Test MASE (Gain vs SNaive) | `h=3m` Test MASE (Gain vs SNaive) | `h=6m` Test MASE (Gain vs SNaive) |
|---|---|---|---|
| **Phase 1 (Uganda)** | `0.6145` (`+47.2%`, sMAPE `12.21%`) | `0.9090` (`+21.7%`, sMAPE `17.89%`) | `1.1922` (`-2.6%`, sMAPE `23.52%`) |
| **Phase 2 (East Africa)** | `1.6537` (`+52.1%`, sMAPE `7.99%`) | `2.2636` (`+42.0%`, sMAPE `12.16%`) | `2.0106` (`+30.8%`, sMAPE `15.42%`) |

### Research Question Verdict (5,106 Exact Overlapping Uganda Test Rows, `h=1m`)

1. **Global multi-series ML vs per-market statistical & linear models:** Confirmed. Across both phases, global multi-series ensembles beat Seasonal Naive by `+47.2%` (Phase 1) and `+52.1%` (Phase 2), and outperform both per-series statistical models (Theta/AR3-Diff) and global linear models (Huber) on Test MASE and sMAPE.
2. **East Africa pooled (Phase 2) vs Uganda solo (Phase 1) on Uganda test rows:** Effectively a tie at `h=1m` (`0.6178` vs `0.6145` MASE; `12.33%` vs `12.21%` sMAPE), meaning one regional model serves all 5 countries (`4,336` series) without losing local Ugandan accuracy, while unlocking strong `+30.8%` gains over Seasonal Naive at `h=6m` where Uganda-only data plateaued (`-2.6%`).

## Honest Limitations & Weak Spots

1. **Pure price-history & spatial features only:** The pipeline uses WFP monthly market prices and cross-market spreads without exogenous rainfall, NDVI satellite vegetation, fuel-price, or exchange-rate feeds, so it cannot foresee unannounced droughts or sudden border closures before they appear in market quotes.
2. **Best single GBDT ties the ensemble on Test MASE:** `LightGBM L1` (`0.6134`) ties the Phase 1 ensemble (`0.6145`), and `Median Quantile HistGBDT` (`1.6418`) ties the Phase 2 ensemble (`1.6537`), showing that ensembling primarily stabilizes variance across horizons rather than adding large point-accuracy jumps.
3. **Phase 1 conformal under-coverage under `2025-2026` volatility:** Phase 1 Uganda Split-Conformal intervals cover `72.9%` (vs. `80%` target) and `84.5%` (vs. `90%` target) during higher `2025-2026` volatility, whereas Phase 2 East Africa hits `82.3% / 90.5%`.
4. **Long-horizon decay on single-country data:** In Phase 1 Uganda alone, `h=6m` forecasts plateau against Seasonal Naive (`1.1922` vs. `1.1619`, `-2.6%`), highlighting the practical limit of 6-month forecasting without exogenous climate/macro signals or cross-border pooling.

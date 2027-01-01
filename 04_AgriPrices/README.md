# 04_AgriPrices — East African Agricultural Commodity Price Forecasting

## Problem & Research Question

- **Problem:** Staple food prices across Ugandan and East African markets swing sharply with harvest cycles, transport bottlenecks, and regional supply/FX shocks — leaving farmers, traders, and food-security planners without calibrated multi-month forecasts.
- **Research Question:** *Does a global multi-series regression ensemble trained across East African markets outperform per-market statistical and linear forecasters at 1- and 3-month horizons, and does pooling cross-border markets (Phase 2) improve accuracy during price shocks over single-country modeling (Phase 1)?*

## Two-Phase Data Progression

| Phase | Env Var | Scope | Data Source & Licence |
|---|---|---|---|
| **Phase 1** | `AGRI_PHASE=1` | **Uganda Multi-Market Core** (43 markets, 2006–2026, 100% direct `actual` observations) | WFP Food Prices via HDX (`CC BY-IGO`) |
| **Phase 2** | `AGRI_PHASE=2` | **East Africa Cross-Border Expansion** (Uganda, Kenya, Tanzania, Rwanda, Ethiopia — 574 markets, 2000–2026) | WFP Food Prices via HDX (`CC BY-IGO`) |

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

## How to Run (Step-by-Step or Full Pipeline)

All commands run from `04_AgriPrices/` using the pinned Python `3.15.3` `.venv`:

```bash
cd 04_AgriPrices

# Option A: Run the complete Phase 1 (Uganda) pipeline in one command
AGRI_PHASE=1 AGRI_HORIZON=1 .venv/bin/python scripts/run_pipeline.py

# Option B: Run Phase 2 (East Africa) + automatic Cross-Phase Comparison
AGRI_PHASE=2 AGRI_HORIZON=1 .venv/bin/python scripts/run_pipeline.py

# Also test 3-month planning horizon
AGRI_PHASE=1 AGRI_HORIZON=3 .venv/bin/python scripts/run_pipeline.py --skip-download
AGRI_PHASE=2 AGRI_HORIZON=3 .venv/bin/python scripts/run_pipeline.py --skip-download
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

*(Headline results will be populated from `reports/generated/test_finalists_summary_phase{1,2}.json` after you run both phases!)*

# `scripts/visualization/`: Publication-Grade 300-DPI Clinical Charts

All per-phase charts are automatically routed to `visualizations/phase{1|2}/` via `scripts/config.py`, while cross-phase comparisons go to `visualizations/cross_phase/`.

## Available Scripts (Step 2: EDA & Risk Signal)

1. `01_plot_eda.py` -> `01_target_and_demographics.png`, `02_key_biomarker_distributions.png`, `03_clinical_risk_gradients.png`
2. `02_plot_risk_factors.py` -> `04_top_risk_factor_correlations.png`, `05_feature_correlation_heatmap.png`

*(Model comparison, Champion ROC/PR/Calibration, 20% to 100% Learning Curve, Subgroup Fairness, and Clinical Risk Report Card charts will be added in Steps 4–6.)*

## Run Command

```bash
cd 02_HealthML
uv run python scripts/visualization/01_plot_eda.py \
  && uv run python scripts/visualization/02_plot_risk_factors.py
```

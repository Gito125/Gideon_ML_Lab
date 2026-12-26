# `scripts/visualization/`: Editorial 300-DPI Clinical Figures

Per-phase charts are routed automatically to `visualizations/phase{1|2}/` via `scripts/config.py`, while cross-phase comparisons go to `visualizations/cross_phase/`. All figures use the shared Lancet / NEJM editorial palette (`#1E3A5F` deep navy, `#B83A2D` muted crimson, `#2A6F68` slate teal, `#B7791F` warm ochre, `#64748B` stone gray) and human-readable clinical variable names.

## Visualization Suite (`01` through `07`)

1. `01_plot_eda.py` -> `01_target_and_demographics.png`, `02_key_biomarker_distributions.png`, `03_clinical_risk_gradients.png`
2. `02_plot_risk_factors.py` -> `04_top_risk_factor_correlations.png`, `05_feature_correlation_heatmap.png`
3. `03_plot_model_comparison.py` -> `06_val_model_leaderboard.png`, `07_val_screening_operating_points.png`
4. `04_plot_test_and_learning_curve.py` -> `08_test_finalists_roc_and_pr.png`, `09_champion_calibration_and_confusion.png`, `10_data_efficiency_learning_curve.png`
5. `05_plot_fairness_and_thresholds.py` -> `11_decision_threshold_tradeoff.png`, `12_subgroup_fairness_audit.png`
6. `06_plot_clinical_report_card.py` -> `13_clinical_risk_report_card.png`
7. `07_plot_phase_comparison.py` -> `visualizations/cross_phase/14_cross_phase_model_scaling.png`, `15_cross_phase_test_finalists.png` + `reports/generated/cross_phase_comparison_report.md`

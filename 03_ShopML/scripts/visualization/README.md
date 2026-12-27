# Editorial Visualization Suite (`scripts/visualization/`)

All figures render at 300 DPI using the shared Gideon ML Lab editorial palette in `viz_style.py` (`#1E3A5F` deep navy, `#B83A2D` muted crimson, `#2A6F68` slate teal, `#B7791F` warm ochre, `#64748B` stone gray):

- `01_plot_eda.py`: Charts `01` through `04` (temporal volume & cutoffs, Lorenz concentration, shopper cohorts, pricing & domain signals).
- `02_plot_catalog_and_features.py`: Charts `05` through `07` (category price tiers, 2D SVD semantic catalog map, shopper RFM segments).
- `03_plot_model_comparison.py`: Charts `08` through `10` (13-model validation leaderboard, accuracy-coverage Pareto frontier, Top-K sensitivity).
- `04_plot_test_and_learning_curve.py`: Charts `11` and `12` (locked Test finalist showdown + XGBoost LTR drivers, 20%-100% learning curve).
- `05_plot_cold_start_and_bias.py`: Charts `13` through `15` (cold-start user slices, long-tail item recall, popularity exposure Gini vs. novelty).
- `06_plot_shopper_report_card.py`: Chart `16` (Shopper Personalization & Counterfactual Live-Cart Report Card).
- `07_plot_phase_comparison.py`: Charts `17` and `18` in `visualizations/cross_phase/` comparing Phase 1 (Dense Basket Retail) vs. Phase 2 (Sparse Marketplace Discovery).

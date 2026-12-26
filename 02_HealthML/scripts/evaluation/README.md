# `scripts/evaluation/` — Clinical Splits, Metrics, Calibration & Fairness

Reusable evaluation primitives imported by all model training, learning-curve, and screening scripts:

1. `splits.py` — Deterministic `60% Train / 20% Val / 20% Locked Test` splitting jointly stratified by `(heart_disease × sex × age_group)` with disjoint `patient_id` assertions, `StratifiedKFold` CV splitter, and `20% → 100%` Learning Curve index generator.
2. `metrics.py` — Clinical metrics (`PR-AUC`, `ROC-AUC`, `Brier Score`, `Log Loss`, `ECE`, `Sensitivity/Recall`, `Specificity`, `False-Negative Rate`, `PPV`, `NPV`, `F1`, `F2`) + Validation-only High-Sensitivity threshold optimizer (`TARGET_SCREENING_SENSITIVITY = 0.90`).
3. `calibration.py` — Post-hoc probability calibration comparing `Raw` vs. `Platt Sigmoid` vs. `Isotonic Regression` (fit on OOF only, selected on Validation Brier/Log-Loss) + reliability curve binning.
4. `fairness.py` — Subgroup Fairness & False-Negative Disparity Auditor across `sex` and `age_group`, flagging Sensitivity gaps `>= 5%` (`WARN`) and `>= 10%` (`HIGH DISPARITY`).

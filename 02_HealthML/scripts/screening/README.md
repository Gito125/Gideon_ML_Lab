# `scripts/screening/`: Practical Risk Screener, What-If Simulator & Fairness Audit

Zero-retraining applied clinical research tools powered by the active phase's crowned Champion (`models/champion_phase{1|2}.joblib`).

> **Scope notice:** Educational research only. Not a medical device, diagnostic system, or treatment recommender. Counterfactual outputs reflect observational model responses rather than causal clinical-trial treatment effects.

## 1. `predict_patient_risk.py`: CLI Patient Screener & Batch CSV Predictor

- **Built-in 3-Archetype Demo Showcase (Low, Moderate, High Risk + Top-5 patient drivers):**
  ```bash
  uv run python scripts/screening/predict_patient_risk.py
  ```
- **Custom Single Patient (Phase 1 example):**
  ```bash
  uv run python scripts/screening/predict_patient_risk.py \
    --age 57 --sex 1 --height 175 --weight 92 --ap-hi 152 --ap-lo 94 \
    --cholesterol 2 --gluc 1 --smoke 1 --alco 0 --active 0
  ```
- **Batch CSV Scoring:**
  ```bash
  uv run python scripts/screening/predict_patient_risk.py \
    --input-csv path/to/patients.csv \
    --output-csv reports/generated/scored_patients.csv
  ```

## 2. `what_if_simulator.py`: Modifiable Risk-Factor Counterfactual Simulator

Simulates step-by-step modifiable clinical and lifestyle changes while holding immutable factors (`age`, `sex`, `height`) fixed, exporting `reports/generated/what_if_simulation_phase{1|2}.csv` and `.json`:

```bash
# Default high-risk clinical case study:
uv run python scripts/screening/what_if_simulator.py

# Or pick any real patient_id from the clean cohort:
uv run python scripts/screening/what_if_simulator.py --patient-id P1-000012
```

## 3. `subgroup_fairness_audit.py`: Subgroup & Intersectional Fairness Auditor

Audits Locked Test `Sensitivity`, `False-Negative Rate`, `Specificity`, `PR-AUC`, `Brier`, and `ECE` across `sex`, `age_group`, and intersectional `Sex x Age Bracket` subgroups:

```bash
uv run python scripts/screening/subgroup_fairness_audit.py
```

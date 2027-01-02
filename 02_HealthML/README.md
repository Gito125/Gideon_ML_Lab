# 02: HealthML (Cardiovascular Risk Screening & Calibration Benchmark)

## Problem, Research Question & Test Finding

- **Problem:** Public cardiovascular risk cohorts differ sharply in measurement quality and disease prevalence (`~49.5%` clinical exams vs. `~10.3%` population surveys), causing standard accuracy metrics and single global cutoffs to fail silently across demographic groups.
- **Research Question:** *Can calibrated tabular ensembles maintain strong discrimination (`ROC-AUC`, `Brier`, `ECE`) and `~90%` screening sensitivity across both a balanced clinical cohort (`70k`) and an imbalanced population survey (`253k`), and how do error rates shift across sex and age subgroups?*
- **Test Finding (Locked Test Splits):** **Confirmed with clear caveats.** Clinic exam `Stacking (Logit-OOF)` achieves `ROC-AUC = 0.8001`, `Brier = 0.1808`, `ECE = 0.0108` (`90.5%` sensitivity at `26.5%` cutoff vs. `0.2500` prior Brier). Health survey `Optimal Weighted (OOF)` achieves `ROC-AUC = 0.8383`, `Brier = 0.0764`, `ECE = 0.0008` (`89.9%` sensitivity at `6.0%` cutoff vs. `0.0927` prior Brier).

## 1. Project overview

`02_HealthML` is an educational machine-learning benchmark studying calibrated cardiovascular risk screening, high-sensitivity decision thresholds, sample-size scaling, counterfactual risk analysis, and demographic fairness across two distinct public cohorts:

| Phase | Cohort & Source | Raw Scale | Target (`heart_disease`) | Positive Prevalence | Primary ML Question |
|---|---|---:|---|---:|---|
| **Phase 1** *(default)* | Cardiovascular Clinical Exam Cohort (`OpenML ID 45547`) | `70,000` patients | Presence of cardiovascular disease (`cardio`) | `~49.5%` (balanced) | How well do calibrated ML & tree ensembles separate measured blood pressure, BMI, cholesterol, glucose, and lifestyle risk? |
| **Phase 2** | CDC BRFSS Health Indicators (`UCI ID 891`, `CC BY 4.0`) | `253,680` records | Coronary heart disease or myocardial infarction (`HeartDiseaseorAttack`) | `~9.4%` (imbalanced) | How do `PR-AUC`, probability calibration, and `>=90%`-sensitivity thresholds behave under population-scale class imbalance? |

> **Important scope notice:** This repository is for educational research only. It is **not** a medical device, clinical diagnostic tool, treatment recommender, or substitute for a qualified healthcare professional. Observational counterfactuals show how a fitted model responds to altered inputs and do not prove causal treatment effects.

---

## 2. Environment setup & quickstart

Requires `uv` and **Python `3.15`**:

```bash
cd 02_HealthML

# 1. Create Python 3.15 virtual environment and install dependencies
uv venv --python 3.15 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# 2. Verify pipeline execution plan (--dry-run modifies zero files)
HEALTH_PHASE=1 .venv/bin/python scripts/run_pipeline.py --dry-run
HEALTH_PHASE=2 .venv/bin/python scripts/run_pipeline.py --dry-run

# 3. Run Phase 1 (70k clinical exam) and Phase 2 (253k CDC survey) in one command
HEALTH_PHASE=1 .venv/bin/python scripts/run_pipeline.py
HEALTH_PHASE=2 .venv/bin/python scripts/run_pipeline.py
```

Switching between **Phase 1** (`70k` clinical exam) and **Phase 2** (`253k` CDC indicators) is controlled in one place at line 28 of `scripts/config.py` (`ACTIVE_PHASE = os.getenv("HEALTH_PHASE", "1")`), or by prefixing any command with `HEALTH_PHASE=2`. Every output dataset, `.joblib` model, report, log, and visualization folder (`visualizations/phase1/`, `visualizations/phase2/`, `visualizations/cross_phase/`) is phase-scoped so phases never overwrite one another.

---

## 3. End-to-end pipeline commands

### A. Data download, clinical validation & cleaning (`scripts/data_processing/`)

```bash
uv run python scripts/data_processing/01_download_data.py \
  && uv run python scripts/data_processing/02_load_data.py \
  && uv run python scripts/data_processing/03_validate_data.py \
  && uv run python scripts/data_processing/04_clean_patients.py \
  && uv run python scripts/data_processing/05_build_patient_table.py
```

### B. Feature engineering, automated leakage audit & EDA figures

```bash
uv run python scripts/feature_engineering/03_build_features.py \
  && uv run python scripts/visualization/01_plot_eda.py \
  && uv run python scripts/visualization/02_plot_risk_factors.py
```

### C. Model training (3 baselines, 7 ML families, 3 OOF ensembles) & Validation leaderboard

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
  && uv run python scripts/visualization/03_plot_model_comparison.py
```

### D. Locked Test finalist showdown (`Best Single` vs. `Best Ensemble`) & `20% to 100%` Learning Curve

```bash
uv run python scripts/models/ensemble/train.py --evaluate-test \
  && uv run python scripts/visualization/04_plot_test_and_learning_curve.py
```

### E. Practical screening, "What-If" counterfactuals, fairness audit & clinical report card graphics

```bash
uv run python scripts/screening/predict_patient_risk.py \
  && uv run python scripts/screening/what_if_simulator.py \
  && uv run python scripts/screening/subgroup_fairness_audit.py \
  && uv run python scripts/visualization/05_plot_fairness_and_thresholds.py \
  && uv run python scripts/visualization/06_plot_clinical_report_card.py
```

### F. Cross-phase benchmark (`Phase 1` vs. `Phase 2`)

Run anytime (especially after completing both Phase 1 and Phase 2) to generate `visualizations/cross_phase/14..15_*.png` and `reports/generated/cross_phase_comparison_report.md`:

```bash
uv run python scripts/visualization/07_plot_phase_comparison.py
```

### G. Entire pipeline in one go

From inside `02_HealthML/`, run the complete active phase from raw download through training, locked Test evaluation, screening simulations, fairness audits, and cross-phase comparison in one continuous chain:

```bash
uv run python scripts/data_processing/01_download_data.py \
  && uv run python scripts/data_processing/02_load_data.py \
  && uv run python scripts/data_processing/03_validate_data.py \
  && uv run python scripts/data_processing/04_clean_patients.py \
  && uv run python scripts/data_processing/05_build_patient_table.py \
  && uv run python scripts/feature_engineering/03_build_features.py \
  && uv run python scripts/visualization/01_plot_eda.py \
  && uv run python scripts/visualization/02_plot_risk_factors.py \
  && uv run python scripts/models/baselines/train.py --reset-leaderboard \
  && uv run python scripts/models/logistic_regression/train.py \
  && uv run python scripts/models/knn/train.py \
  && uv run python scripts/models/svm/train.py \
  && uv run python scripts/models/decision_tree/train.py \
  && uv run python scripts/models/random_forest/train.py \
  && uv run python scripts/models/gradient_boosting/train.py \
  && uv run python scripts/models/xgboost/train.py \
  && uv run python scripts/models/ensemble/train.py \
  && uv run python scripts/visualization/03_plot_model_comparison.py \
  && uv run python scripts/models/ensemble/train.py --evaluate-test \
  && uv run python scripts/visualization/04_plot_test_and_learning_curve.py \
  && uv run python scripts/screening/predict_patient_risk.py \
  && uv run python scripts/screening/what_if_simulator.py \
  && uv run python scripts/screening/subgroup_fairness_audit.py \
  && uv run python scripts/visualization/05_plot_fairness_and_thresholds.py \
  && uv run python scripts/visualization/06_plot_clinical_report_card.py \
  && uv run python scripts/visualization/07_plot_phase_comparison.py
```

---

## 4. Practical CLI screening & counterfactual use cases (zero retraining)

Once `champion_phase{1|2}.joblib` is saved, you can query individual profiles, batch CSVs, or counterfactual "What-If" trajectories directly:

```bash
# 1. Score a custom Phase 1 patient profile with Top-5 marginal risk drivers:
uv run python scripts/screening/predict_patient_risk.py \
  --age 57 --sex 1 --height 175 --weight 92 --ap-hi 152 --ap-lo 94 \
  --cholesterol 2 --gluc 1 --smoke 1 --alco 0 --active 0

# 2. Score an external batch CSV of patient records:
uv run python scripts/screening/predict_patient_risk.py \
  --input-csv path/to/new_patients.csv \
  --output-csv reports/generated/scored_new_patients.csv

# 3. Run a counterfactual What-If trajectory on any cohort patient_id and render its visual report card:
uv run python scripts/screening/what_if_simulator.py --patient-id P1-000012 \
  && uv run python scripts/visualization/06_plot_clinical_report_card.py
```

---

## 5. Responsible-use & methodological principles

- **No diagnostic or treatment claims:** Outputs are statistical risk estimates on public research cohorts, not clinical diagnoses or prescriptions.
- **Correlation vs. causation:** Counterfactual simulations measure how the classifier's surface changes across modified feature vectors; they do not substitute for randomized clinical trials.
- **Leakage prevention:** Exact duplicate profiles are removed prior to splitting; splits are stratified jointly by `heart_disease x sex x age_group`; imputation, scaling, OOF probability calibration, and `>=90%`-sensitivity threshold selection are fit strictly on training/validation folds before touching the locked 20% Test set.
- **Subgroup fairness:** `subgroup_fairness_audit.py` inspects both calibration (`ECE`, `Brier`) and operating-point error rates (`Sensitivity`, `False-Negative Rate`, `Specificity`) across sex, age brackets, and intersectional `Sex x Age` cells.

---

## 6. Directory guide

- `data/raw/`: cached OpenML / UCI raw CSVs and `provenance_manifest_phase{1|2}.json` (SHA-256 verified).
- `data/processed/`: `patients_clean_phase{1|2}.parquet` and `patients_features_phase{1|2}.parquet`.
- `scripts/config.py`: single source of truth for phases, paths, clinical bounds, and thresholds.
- `scripts/data_processing/`: `01_download_data.py` through `05_build_patient_table.py`.
- `scripts/feature_engineering/`: `01_clinical_indices.py`, `02_interactions.py`, `03_build_features.py`.
- `scripts/evaluation/`: `splits.py`, `metrics.py`, `calibration.py`, `fairness.py`.
- `scripts/models/`: `baselines`, `logistic_regression`, `knn`, `svm`, `decision_tree`, `random_forest`, `gradient_boosting`, `xgboost`, `ensemble`.
- `scripts/screening/`: `predict_patient_risk.py`, `what_if_simulator.py`, `subgroup_fairness_audit.py`.
- `scripts/visualization/`: `viz_style.py` and `01_plot_eda.py` through `07_plot_phase_comparison.py`.
- `models/`: phase-scoped `*_phase{1|2}.joblib` bundles.
- `visualizations/`: 300-DPI editorial PNGs under `phase1/`, `phase2/`, and `cross_phase/`.
- `reports/generated/`: validation audits, leaderboards, finalist JSON summaries, fairness reports, and What-If CSVs.

---

## 7. How it works in simple terms

- **The goal (binary risk classification):** Estimate the probability of cardiovascular disease (`0` or `1`) on public research cohorts, then study how calibration, screening thresholds, and subgroup fairness behave at different dataset scales.
- **The 2 phases (`HEALTH_PHASE=1|2`):** Phase 1 uses a 70,000-patient clinical exam dataset (~49.5% positive, roughly balanced). Phase 2 uses a 253,680-record CDC health survey (~9.4% positive, strongly imbalanced), showing how rare outcomes change evaluation and thresholding.
- **Key features:** Raw measurements (height, weight, blood pressure, cholesterol, glucose, age, lifestyle habits) are transformed into clean domain features such as BMI, pulse pressure, mean arterial pressure, and combined cardiometabolic risk counts. Duplicates are removed before splitting so identical profiles cannot leak between Train and Test.
- **Models & hyperparameters:** We benchmark 3 simple baselines against 7 classifiers (Logistic Regression, KNN, SVM, Decision Tree, Random Forest, Gradient Boosting, XGBoost) and 3 out-of-fold ensembles. Hyperparameters (tree depth, learning rate, `C`, neighbor count `k`) are tuned on Training/Validation folds before touching the locked 20% Test set.
- **Calibration, thresholds & fairness:** Raw model scores are calibrated so a predicted "30% risk" actually matches ~30% historical frequency. Because missing a high-risk case is costly in screening, we tune the decision cutoff to reach `>=90%` sensitivity, then audit error rates across sex and age groups and run "What-If" feature simulations to see how predicted risk shifts when modifiable inputs change.

---

## 8. Honest Limitations & Weak Spots

1. **Ensembles tie single `XGBoost` on held-out test:** Clinic exam Stacking (`0.8001` ROC-AUC) ties single `XGBoost` (`0.8003`), and Health survey Optimal Weighted (`0.8383`) ties single `XGBoost` (`0.8388`), meaning ensembling adds stability rather than a large test-AUC jump.
2. **Cohorts are not directly comparable:** Clinic exam (`49.5%` prevalence, measured vitals) and CDC survey (`10.3%` prevalence, self-reported indicators) have different base rates and feature schemas; higher survey `ROC-AUC` or lower `Brier` does not imply a superior clinical model.
3. **Age-group sensitivity disparity under a global cutoff:** Under a single `~90%` overall sensitivity threshold, patients under `45` experience much lower sensitivity (`66.2%` clinic, `41.1%` survey) due to lower baseline disease prevalence.
4. **Non-additive observational counterfactuals (not medical advice):** Because the model uses interaction terms (`BMI x systolic BP`, `age x systolic BP`, metabolic risk count), single-factor what-if changes do not add linearly and reflect observational correlations only, never causal clinical advice.

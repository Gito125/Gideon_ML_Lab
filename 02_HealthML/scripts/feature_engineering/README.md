# `scripts/feature_engineering/` — Clinical Feature Engineering & Leakage Audit

Builds leak-free, row-level physiological and cardiometabolic features for the active phase (`Phase 1` 70k Clinical Exam or `Phase 2` 253k CDC Health Indicators):

1. `01_clinical_indices.py` — Domain clinical indices:
   - **Phase 1:** `bmi`, WHO `bmi_category`, `obese_flag`, `pulse_pressure`, Mean Arterial Pressure (`map_bp`), AHA/ACC `bp_stage`, `hypertension_flag`, cholesterol/glucose risk flags.
   - **Phase 2:** WHO `bmi_category`, `obese_flag`, `total_unhealthy_days`, `poor_health_flag`, `cardiometabolic_count` (`0–5`), `healthy_diet_score`, `access_barrier_flag`.
2. `02_interactions.py` — Composite lifestyle/metabolic risk counts and vascular-aging interactions (`age_x_ap_hi`, `age_x_pulse_pressure`, `bmi_x_ap_hi`, `bp_ratio`, `chol_x_gluc` in Phase 1; `lifestyle_risk_score`, `age_x_high_bp`, `age_x_gen_hlth`, `age_x_cardiometabolic`, `socioeconomic_index` in Phase 2).
3. `03_build_features.py` — Runs a 5-check Automated Leakage & Integrity Audit and exports `data/processed/patients_features_phase{1|2}.parquet`, `.csv`, and `reports/generated/feature_schema_phase{1|2}.json`.

## Run Command

```bash
cd 02_HealthML
uv run python scripts/feature_engineering/03_build_features.py
```

# `scripts/data_processing/` — Two-Phase Clinical Data Pipeline

Sequential, leak-free ingestion, clinical validation, and cleaning pipeline supporting **two distinct data-scale phases** (switchable via `ACTIVE_PHASE` in `scripts/config.py` or `HEALTH_PHASE=1|2` in your shell):

- **Phase 1 (`HEALTH_PHASE=1`, default):** **70,000-patient Cardiovascular Clinical Exam Cohort** (`OpenML ID 45547`, ~3 MB) — measured systolic/diastolic BP, height/weight, cholesterol & glucose tiers, smoking, alcohol, physical activity → `heart_disease` (~50% balanced).
- **Phase 2 (`HEALTH_PHASE=2`):** **253,680-record CDC BRFSS Health Indicators** (`UCI ID 891`, ~22 MB, `CC BY 4.0`) — 21 population-health, metabolic, and socioeconomic indicators → `heart_disease` (`HeartDiseaseorAttack`, ~9.4% imbalanced cardiovascular screening).

All outputs (`patients_clean_phase{1|2}.parquet`, validation reports, provenance manifests, and logs) are **phase-scoped** so Phase 1 and Phase 2 never overwrite each other.

## Scripts (Run in Order)

1. `01_download_data.py` — Downloads the active phase's raw dataset (OpenML API for Phase 1; streaming UCI CSV with ZIP fallback for Phase 2) and writes `data/raw/provenance_manifest_phase{1|2}.json` with SHA-256 checksum. Use `--force` to re-download.
2. `02_load_data.py` — Read-only raw schema audit reporting row counts, nulls, exact duplicates, and positive prevalence.
3. `03_validate_data.py` — Clinical quality gatekeeper checking completeness, category domains, physiological vital bounds (catching inverted BP `ap_hi <= ap_lo` and extreme outliers in Phase 1), class balance, and duplicates. Writes `reports/generated/data_validation_report_phase{1|2}.md`.
4. `04_clean_patients.py` — Deterministic row-level cleaning (Phase 1: converts `age` days → years, normalizes `sex` `0/1`, filters impossible/inverted BP and height/weight, deduplicates; Phase 2: standardizes snake_case columns, enforces bounds, deduplicates identical survey profiles).
5. `05_build_patient_table.py` — Runs strict export assertions and writes `data/processed/patients_clean_phase{1|2}.parquet` and `.csv`.

## Run Commands

**Phase 1 (70,000 Clinical Exam Cohort — default):**
```bash
cd 02_HealthML
uv run python scripts/data_processing/01_download_data.py \
  && uv run python scripts/data_processing/02_load_data.py \
  && uv run python scripts/data_processing/03_validate_data.py \
  && uv run python scripts/data_processing/04_clean_patients.py \
  && uv run python scripts/data_processing/05_build_patient_table.py
```

**Phase 2 (253,680 CDC Health Indicators):**
```bash
HEALTH_PHASE=2 uv run python scripts/data_processing/01_download_data.py \
  && HEALTH_PHASE=2 uv run python scripts/data_processing/02_load_data.py \
  && HEALTH_PHASE=2 uv run python scripts/data_processing/03_validate_data.py \
  && HEALTH_PHASE=2 uv run python scripts/data_processing/04_clean_patients.py \
  && HEALTH_PHASE=2 uv run python scripts/data_processing/05_build_patient_table.py
```

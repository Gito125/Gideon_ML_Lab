# ==============================================================================
# FILE: scripts/config.py
# PURPOSE: Single source of truth for 02_HealthML across two data-scale phases:
#          - Phase 1: 70,000-patient Cardiovascular Clinical Exam (OpenML 45547)
#          - Phase 2: 253,680-record CDC BRFSS Health Indicators (UCI ID 891)
# ==============================================================================

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Final

# ------------------------------------------------------------------------------
# 1. PROJECT METADATA & RESPONSIBLE-USE DISCLAIMER
# ------------------------------------------------------------------------------
PROJECT_NAME: Final[str] = "02_HealthML"
RANDOM_SEED: Final[int] = 42

CLINICAL_DISCLAIMER: Final[str] = (
    "EDUCATIONAL RESEARCH ONLY — NOT a medical device, clinical diagnostic tool, "
    "or substitute for a qualified healthcare professional."
)

# ------------------------------------------------------------------------------
# 2. ACTIVE PHASE SWITCH (Edit default below OR pass HEALTH_PHASE=1|2 in shell)
# ------------------------------------------------------------------------------
ACTIVE_PHASE: Final[str] = os.getenv("HEALTH_PHASE", "1").strip() # Set the active phase
if ACTIVE_PHASE not in {"1", "2"}:
    raise ValueError(f"Unsupported HEALTH_PHASE='{ACTIVE_PHASE}'. Must be '1' or '2'.")

PHASE_SPECS: Final[dict[str, dict[str, Any]]] = {
    "1": {
        "phase": "1",
        "name": "Phase 1 — Cardiovascular Clinical Exam (70k)",
        "short_label": "Phase 1 (70k Exam)",
        "dataset_name": "Cardiovascular Disease Clinical Exam Cohort (OpenML ID 45547)",
        "source_type": "openml",
        "openml_data_id": 45547,
        "source_url": "https://www.openml.org/d/45547",
        "license": "Public Research / OpenML Dataset 45547",
        "raw_subdir": "phase1_cardio_70k",
        "raw_filename": "cardio_exam_raw.csv",
        "expected_rows": 70_000,
        "raw_target_col": "cardio",
        "target_description": "Presence of Cardiovascular Disease (clinical exam)",
    },
    "2": {
        "phase": "2",
        "name": "Phase 2 — CDC BRFSS Health Indicators (253k)",
        "short_label": "Phase 2 (253k CDC)",
        "dataset_name": "CDC BRFSS Health Indicators (UCI Machine Learning Repository ID 891)",
        "source_type": "http_csv",
        "source_url": "https://archive.ics.uci.edu/static/public/891/data.csv",
        "fallback_zip_url": "https://archive.ics.uci.edu/static/public/891/cdc+diabetes+health+indicators.zip",
        "license": "CC BY 4.0 (UCI ML Repository / CDC BRFSS)",
        "raw_subdir": "phase2_cdc_253k",
        "raw_filename": "cdc_health_indicators_raw.csv",
        "expected_rows": 253_680,
        "raw_target_col": "HeartDiseaseorAttack",
        "target_description": "Coronary Heart Disease (CHD) or Myocardial Infarction (MI)",
    },
}

PHASE_CONFIG: Final[dict[str, Any]] = PHASE_SPECS[ACTIVE_PHASE]
PROJECT_SUBTITLE: Final[str] = str(PHASE_CONFIG["name"])

# ------------------------------------------------------------------------------
# 3. DIRECTORY PATHS (Phase-scoped processed/report outputs prevent overwrites)
# ------------------------------------------------------------------------------
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
DATA_DIR: Final[Path] = PROJECT_ROOT / "data"
RAW_DATA_DIR: Final[Path] = DATA_DIR / "raw"
RAW_PHASE_DIR: Final[Path] = RAW_DATA_DIR / str(PHASE_CONFIG["raw_subdir"])
RAW_FILE_PATH: Final[Path] = RAW_PHASE_DIR / str(PHASE_CONFIG["raw_filename"])
PROCESSED_DATA_DIR: Final[Path] = DATA_DIR / "processed"

MODELS_DIR: Final[Path] = PROJECT_ROOT / "models"
VISUALIZATIONS_DIR: Final[Path] = PROJECT_ROOT / "visualizations"
PHASE_VISUALIZATIONS_DIR: Final[Path] = VISUALIZATIONS_DIR / f"phase{ACTIVE_PHASE}"
CROSS_PHASE_VISUALIZATIONS_DIR: Final[Path] = VISUALIZATIONS_DIR / "cross_phase"
REPORTS_DIR: Final[Path] = PROJECT_ROOT / "reports"
GENERATED_REPORTS_DIR: Final[Path] = REPORTS_DIR / "generated"
LOGS_DIR: Final[Path] = PROJECT_ROOT / "logs"

# Phase-scoped processed datasets & audit files (never overwrite another phase)
CLEAN_PATIENTS_PARQUET: Final[Path] = PROCESSED_DATA_DIR / f"patients_clean_phase{ACTIVE_PHASE}.parquet"
CLEAN_PATIENTS_CSV: Final[Path] = PROCESSED_DATA_DIR / f"patients_clean_phase{ACTIVE_PHASE}.csv"
FEATURES_PARQUET: Final[Path] = PROCESSED_DATA_DIR / f"patients_features_phase{ACTIVE_PHASE}.parquet"
FEATURES_CSV: Final[Path] = PROCESSED_DATA_DIR / f"patients_features_phase{ACTIVE_PHASE}.csv"
PROVENANCE_MANIFEST_PATH: Final[Path] = RAW_DATA_DIR / f"provenance_manifest_phase{ACTIVE_PHASE}.json"
VALIDATION_REPORT_MD: Final[Path] = GENERATED_REPORTS_DIR / f"data_validation_report_phase{ACTIVE_PHASE}.md"

# Cross-phase master leaderboard (stores a `phase` column; resetting one phase preserves the other)
LEADERBOARD_CSV: Final[Path] = GENERATED_REPORTS_DIR / "model_leaderboard_all_phases.csv"
TEST_FINALISTS_SUMMARY_JSON: Final[Path] = GENERATED_REPORTS_DIR / f"test_finalists_summary_phase{ACTIVE_PHASE}.json"
LEARNING_CURVE_CSV: Final[Path] = GENERATED_REPORTS_DIR / f"learning_curve_phase{ACTIVE_PHASE}.csv"
SUBGROUP_FAIRNESS_CSV: Final[Path] = GENERATED_REPORTS_DIR / f"subgroup_fairness_phase{ACTIVE_PHASE}.csv"


def model_artifact_path(slug: str, phase: str | None = None) -> Path:
    """Return the canonical phase-scoped .joblib path for any model slug."""
    p = ACTIVE_PHASE if phase is None else str(phase).strip()
    return MODELS_DIR / f"{slug}_phase{p}.joblib"


def phase_report_path(stem: str, ext: str = "csv", phase: str | None = None) -> Path:
    """Return a canonical phase-scoped path inside reports/generated/."""
    p = ACTIVE_PHASE if phase is None else str(phase).strip()
    return GENERATED_REPORTS_DIR / f"{stem}_phase{p}.{ext.lstrip('.')}"


def phase_log_stem(script_name: str, phase: str | None = None) -> str:
    """Return a canonical phase-scoped log filename stem."""
    p = ACTIVE_PHASE if phase is None else str(phase).strip()
    return f"{script_name}_phase{p}"

# ------------------------------------------------------------------------------
# 4. CANONICAL COLUMNS & CLINICAL VALIDATION RULES PER PHASE
# ------------------------------------------------------------------------------
PATIENT_ID_COL: Final[str] = "patient_id"
TARGET_COL: Final[str] = "heart_disease"
SEX_COL: Final[str] = "sex"
AGE_GROUP_COL: Final[str] = "age_group"

SEX_LABELS: Final[dict[int, str]] = {0: "Female", 1: "Male"}

# Phase 1 (70k Cardiovascular Exam) schema & physiological bounds
PHASE1_REQUIRED_COLS: Final[list[str]] = [
    "age",
    "gender",
    "height",
    "weight",
    "ap_hi",
    "ap_lo",
    "cholesterol",
    "gluc",
    "smoke",
    "alco",
    "active",
    "cardio",
]

PHASE1_VALID_CATEGORIES: Final[dict[str, set[int]]] = {
    "gender": {1, 2},        # 1 = Female, 2 = Male in OpenML 45547
    "cholesterol": {1, 2, 3},
    "gluc": {1, 2, 3},
    "smoke": {0, 1},
    "alco": {0, 1},
    "active": {0, 1},
    "cardio": {0, 1},
}

PHASE1_PHYSIOLOGICAL_BOUNDS: Final[dict[str, tuple[float, float]]] = {
    "age_years": (18.0, 100.0),
    "height": (120.0, 220.0),    # cm
    "weight": (35.0, 220.0),     # kg
    "ap_hi": (70.0, 250.0),      # Systolic BP (mm Hg)
    "ap_lo": (40.0, 180.0),      # Diastolic BP (mm Hg)
}

# Phase 2 (253k CDC BRFSS Health Indicators) schema & valid bounds
PHASE2_BINARY_COLS: Final[list[str]] = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "DiffWalk",
    "Sex",
]

PHASE2_ORDINAL_BOUNDS: Final[dict[str, tuple[float, float]]] = {
    "BMI": (12.0, 98.0),
    "GenHlth": (1.0, 5.0),
    "MentHlth": (0.0, 30.0),
    "PhysHlth": (0.0, 30.0),
    "Age": (1.0, 13.0),          # CDC 13-level age bracket (1=18-24 ... 13=80+)
    "Education": (1.0, 6.0),
    "Income": (1.0, 8.0),
}

# ------------------------------------------------------------------------------
# 5. SPLITTING, CALIBRATION & CLINICAL SCREENING THRESHOLD DEFAULTS
# ------------------------------------------------------------------------------
TRAIN_RATIO: Final[float] = 0.60
VAL_RATIO: Final[float] = 0.20
TEST_RATIO: Final[float] = 0.20

# High-sensitivity clinical screening target on Validation (minimizing False Negatives)
TARGET_SCREENING_SENSITIVITY: Final[float] = 0.90
LEARNING_CURVE_FRACTIONS: Final[tuple[float, ...]] = (0.20, 0.40, 0.60, 0.80, 1.00)

# HTTP download defaults
HTTP_TIMEOUT_SECONDS: Final[int] = 45
HTTP_MAX_RETRIES: Final[int] = 3
HTTP_RETRY_BACKOFF_SECONDS: Final[float] = 1.5
HTTP_USER_AGENT: Final[str] = "Gideon-ML-Lab-02-HealthML/1.0 (Educational Research)"


def ensure_project_dirs() -> None:
    """Create all standard project directories if they do not exist."""
    for directory in (
        RAW_DATA_DIR,
        RAW_PHASE_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        VISUALIZATIONS_DIR,
        PHASE_VISUALIZATIONS_DIR,
        CROSS_PHASE_VISUALIZATIONS_DIR,
        REPORTS_DIR,
        GENERATED_REPORTS_DIR,
        LOGS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)

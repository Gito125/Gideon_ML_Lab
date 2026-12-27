# ==============================================================================
# FILE: scripts/config.py
# PURPOSE: Single source of truth for 03_ShopML across three e-commerce regimes:
#          - Phase 1: UCI Online Retail II (~1.07M basket & repeat transactions)
#          - Phase 2: UCSD Amazon Reviews 2023 All_Beauty (~701k reviews + ~112k catalog)
#          - Phase 3: UCSD Amazon Reviews 2023 Appliances (~2.13M reviews, 2019-2023 5y scale)
# ==============================================================================

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Final

# ------------------------------------------------------------------------------
# 1. PROJECT METADATA & EDITORIAL SCOPE NOTICE
# ------------------------------------------------------------------------------
PROJECT_NAME: Final[str] = "03_ShopML"
RANDOM_SEED: Final[int] = 42

RECOMMENDER_DISCLAIMER: Final[str] = (
    "EDUCATIONAL RESEARCH ONLY: Offline ranking metrics measure historical "
    "relevance and do not guarantee live online conversion lift."
)

# ------------------------------------------------------------------------------
# 2. ACTIVE PHASE SWITCH (Edit default below OR pass SHOP_PHASE=1|2|3 in shell)
# ------------------------------------------------------------------------------
ACTIVE_PHASE: Final[str] = os.getenv("SHOP_PHASE", "3").strip()
if ACTIVE_PHASE not in {"1", "2", "3"}:
    raise ValueError(f"Unsupported SHOP_PHASE='{ACTIVE_PHASE}'. Must be '1', '2', or '3'.")

PHASE_SPECS: Final[dict[str, dict[str, Any]]] = {
    "1": {
        "phase": "1",
        "name": "Phase 1: Online Retail II Basket & Repeat Transactions (1.07M)",
        "short_label": "Phase 1 (Retail II Baskets)",
        "dataset_name": "UCI Online Retail II Transactions (UCI ID 502)",
        "source_type": "uci_retail_zip",
        "source_urls": {
            "online_retail_ii.zip": "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip",
        },
        "license": "CC BY 4.0 (UCI Machine Learning Repository ID 502)",
        "raw_subdir": "phase1_uci_retail_ii",
        "interaction_kind": "implicit_purchase",
        "currency_label": "GBP",
        "min_user_interactions": 3,
        "min_item_interactions": 5,
        "cold_catalog_sample_cap": 1_500,
        "train_frac": 0.70,
        "val_frac": 0.15,
        "test_frac": 0.15,
    },
    "2": {
        "phase": "2",
        "name": "Phase 2: Amazon 2023 Beauty Marketplace & Catalog Metadata (701k)",
        "short_label": "Phase 2 (Amazon Beauty)",
        "dataset_name": "UCSD Amazon Reviews 2023 All_Beauty + Catalog Metadata",
        "source_type": "ucsd_amazon_jsonl_gz",
        "reviews_filename": "All_Beauty.jsonl.gz",
        "meta_filename": "meta_All_Beauty.jsonl.gz",
        "default_category": "All Beauty",
        "min_year": None,
        "max_year": None,
        "source_urls": {
            "All_Beauty.jsonl.gz": (
                "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/"
                "review_categories/All_Beauty.jsonl.gz"
            ),
            "meta_All_Beauty.jsonl.gz": (
                "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/"
                "meta_categories/meta_All_Beauty.jsonl.gz"
            ),
        },
        "license": "Public Academic Research Dataset (UCSD McAuley Lab Amazon Reviews 2023)",
        "raw_subdir": "phase2_amazon_beauty_2023",
        "interaction_kind": "explicit_and_implicit_review",
        "currency_label": "USD",
        "min_user_interactions": 3,
        "min_item_interactions": 3,
        "cold_catalog_sample_cap": 3_000,
        "train_frac": 0.70,
        "val_frac": 0.15,
        "test_frac": 0.15,
    },
    "3": {
        "phase": "3",
        "name": "Phase 3: Amazon 2023 Appliances 5-Year Modern Scale (2.13M, 2019-2023)",
        "short_label": "Phase 3 (Appliances 5y)",
        "dataset_name": "UCSD Amazon Reviews 2023 Appliances + Catalog Metadata (2019-2023)",
        "source_type": "ucsd_amazon_jsonl_gz",
        "reviews_filename": "Appliances.jsonl.gz",
        "meta_filename": "meta_Appliances.jsonl.gz",
        "default_category": "Appliances",
        "min_year": 2019,
        "max_year": 2023,
        "source_urls": {
            "Appliances.jsonl.gz": (
                "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/"
                "review_categories/Appliances.jsonl.gz"
            ),
            "meta_Appliances.jsonl.gz": (
                "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/"
                "meta_categories/meta_Appliances.jsonl.gz"
            ),
        },
        "license": "Public Academic Research Dataset (UCSD McAuley Lab Amazon Reviews 2023)",
        "raw_subdir": "phase3_amazon_appliances_2023",
        "interaction_kind": "explicit_and_implicit_review",
        "currency_label": "USD",
        "min_user_interactions": 3,
        "min_item_interactions": 3,
        "cold_catalog_sample_cap": 3_000,
        "train_frac": 0.70,
        "val_frac": 0.15,
        "test_frac": 0.15,
    },
}

PHASE_CONFIG: Final[dict[str, Any]] = PHASE_SPECS[ACTIVE_PHASE]
PROJECT_SUBTITLE: Final[str] = str(PHASE_CONFIG["name"])

# ------------------------------------------------------------------------------
# 3. RANKING & CANDIDATE EVALUATION PARAMETERS
# ------------------------------------------------------------------------------
K_VALUES: Final[tuple[int, ...]] = (5, 10, 20)
PRIMARY_K: Final[int] = 10
CANDIDATE_POOL_SIZE: Final[int] = 100
MAX_EVAL_USERS: Final[int] = 2_500
SVD_TEXT_COMPONENTS: Final[int] = 48

# ------------------------------------------------------------------------------
# 4. DIRECTORY PATHS (Phase-scoped outputs never overwrite another phase)
# ------------------------------------------------------------------------------
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
DATA_DIR: Final[Path] = PROJECT_ROOT / "data"
RAW_DATA_DIR: Final[Path] = DATA_DIR / "raw"
RAW_PHASE_DIR: Final[Path] = RAW_DATA_DIR / str(PHASE_CONFIG["raw_subdir"])
PROCESSED_DATA_DIR: Final[Path] = DATA_DIR / "processed"

MODELS_DIR: Final[Path] = PROJECT_ROOT / "models"
VISUALIZATIONS_DIR: Final[Path] = PROJECT_ROOT / "visualizations"
PHASE_VISUALIZATIONS_DIR: Final[Path] = VISUALIZATIONS_DIR / f"phase{ACTIVE_PHASE}"
CROSS_PHASE_VISUALIZATIONS_DIR: Final[Path] = VISUALIZATIONS_DIR / "cross_phase"
REPORTS_DIR: Final[Path] = PROJECT_ROOT / "reports"
GENERATED_REPORTS_DIR: Final[Path] = REPORTS_DIR / "generated"
LOGS_DIR: Final[Path] = PROJECT_ROOT / "logs"

# Staging & canonical processed tables (phase-scoped)
STAGING_INTERACTIONS_PARQUET: Final[Path] = (
    PROCESSED_DATA_DIR / f"staging_interactions_phase{ACTIVE_PHASE}.parquet"
)
STAGING_ITEMS_PARQUET: Final[Path] = (
    PROCESSED_DATA_DIR / f"staging_items_phase{ACTIVE_PHASE}.parquet"
)
CLEANED_EVENTS_PARQUET: Final[Path] = (
    PROCESSED_DATA_DIR / f"cleaned_events_phase{ACTIVE_PHASE}.parquet"
)

USERS_CLEAN_PARQUET: Final[Path] = (
    PROCESSED_DATA_DIR / f"users_clean_phase{ACTIVE_PHASE}.parquet"
)
ITEMS_CLEAN_PARQUET: Final[Path] = (
    PROCESSED_DATA_DIR / f"items_clean_phase{ACTIVE_PHASE}.parquet"
)
INTERACTIONS_CLEAN_PARQUET: Final[Path] = (
    PROCESSED_DATA_DIR / f"interactions_clean_phase{ACTIVE_PHASE}.parquet"
)
COLD_START_INTERACTIONS_PARQUET: Final[Path] = (
    PROCESSED_DATA_DIR / f"cold_start_interactions_phase{ACTIVE_PHASE}.parquet"
)

# Feature engineering outputs
ITEM_FEATURES_PARQUET: Final[Path] = (
    PROCESSED_DATA_DIR / f"item_features_phase{ACTIVE_PHASE}.parquet"
)
USER_FEATURES_PARQUET: Final[Path] = (
    PROCESSED_DATA_DIR / f"user_features_phase{ACTIVE_PHASE}.parquet"
)
FEATURE_BUNDLE_JOBLIB: Final[Path] = (
    PROCESSED_DATA_DIR / f"feature_bundle_phase{ACTIVE_PHASE}.joblib"
)

# Provenance & generated reports
PROVENANCE_MANIFEST_PATH: Final[Path] = (
    RAW_DATA_DIR / f"provenance_manifest_phase{ACTIVE_PHASE}.json"
)
VALIDATION_REPORT_MD: Final[Path] = (
    GENERATED_REPORTS_DIR / f"data_validation_report_phase{ACTIVE_PHASE}.md"
)
VALIDATION_AUDIT_JSON: Final[Path] = (
    GENERATED_REPORTS_DIR / f"data_validation_audit_phase{ACTIVE_PHASE}.json"
)

# Cross-phase master leaderboard (stores a `phase` column; resetting one phase preserves the other)
LEADERBOARD_CSV: Final[Path] = GENERATED_REPORTS_DIR / "model_leaderboard_all_phases.csv"
TEST_FINALISTS_SUMMARY_JSON: Final[Path] = (
    GENERATED_REPORTS_DIR / f"test_finalists_summary_phase{ACTIVE_PHASE}.json"
)
LEARNING_CURVE_CSV: Final[Path] = (
    GENERATED_REPORTS_DIR / f"learning_curve_phase{ACTIVE_PHASE}.csv"
)
COLD_START_AUDIT_CSV: Final[Path] = (
    GENERATED_REPORTS_DIR / f"cold_start_and_bias_audit_phase{ACTIVE_PHASE}.csv"
)
COLD_START_AUDIT_JSON: Final[Path] = (
    GENERATED_REPORTS_DIR / f"cold_start_and_bias_audit_phase{ACTIVE_PHASE}.json"
)

# Canonical column names
USER_ID_COL: Final[str] = "user_id"
ITEM_ID_COL: Final[str] = "item_id"
USER_IDX_COL: Final[str] = "user_idx"
ITEM_IDX_COL: Final[str] = "item_idx"
TIMESTAMP_COL: Final[str] = "timestamp"
EVENT_VALUE_COL: Final[str] = "event_value"

# Non-merchandise / administrative SKU codes in UCI Online Retail II
RETAIL_NON_PRODUCT_CODES: Final[set[str]] = {
    "POST",
    "DOT",
    "M",
    "BANK CHARGES",
    "PADS",
    "AMAZONFEE",
    "CRUK",
    "D",
    "S",
    "B",
    "ADJUST",
    "ADJUST2",
    "C2",
    "TEST001",
    "TEST002",
}


def ensure_project_dirs() -> None:
    """Ensure all phase-scoped and shared output directories exist."""
    for d in (
        RAW_DATA_DIR,
        RAW_PHASE_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        VISUALIZATIONS_DIR,
        PHASE_VISUALIZATIONS_DIR,
        CROSS_PHASE_VISUALIZATIONS_DIR,
        GENERATED_REPORTS_DIR,
        LOGS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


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

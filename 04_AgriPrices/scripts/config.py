# ==============================================================================
# FILE: scripts/config.py
# PURPOSE: Single source of truth for 04_AgriPrices across two data-scale phases:
#          - Phase 1: Uganda Multi-Market Core (WFP HDX - 43 markets, 2006–2026)
#          - Phase 2: East Africa Cross-Border Expansion (UGA, KEN, TZA, RWA, ETH)
# ==============================================================================

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Final

# ------------------------------------------------------------------------------
# 1. PROJECT METADATA & RESEARCH FRAMING
# ------------------------------------------------------------------------------
PROJECT_NAME: Final[str] = "04_AgriPrices"
PROJECT_SLUG: Final[str] = "04_agri_prices"
RANDOM_SEED: Final[int] = 42

PROBLEM_STATEMENT: Final[str] = (
    "Staple food prices across Ugandan and East African markets experience sharp "
    "seasonal swings, transport bottlenecks, and macroeconomic or weather shocks, "
    "leaving farmers, traders, and planners without calibrated multi-month forecasts."
)
RESEARCH_QUESTION: Final[str] = (
    "Does a global multi-series regression ensemble trained across East African "
    "markets outperform per-market statistical and linear forecasters at 1- and "
    "3-month horizons, and does pooling cross-border markets improve accuracy "
    "during price shocks over single-country modeling?"
)

# ------------------------------------------------------------------------------
# 2. ACTIVE PHASE SWITCH (Edit default below OR pass AGRI_PHASE=1|2 in shell)
# ------------------------------------------------------------------------------
ACTIVE_PHASE: Final[str] = os.getenv("AGRI_PHASE", "1").strip()
if ACTIVE_PHASE not in {"1", "2"}:
    raise ValueError(f"Unsupported AGRI_PHASE='{ACTIVE_PHASE}'. Must be '1' or '2'.")

# Active forecast horizon in months (1 = primary headline, 3 = planning, 6 = decay)
ACTIVE_HORIZON: Final[int] = int(os.getenv("AGRI_HORIZON", "1").strip())
if ACTIVE_HORIZON not in {1, 3, 6}:
    raise ValueError(f"Unsupported AGRI_HORIZON='{ACTIVE_HORIZON}'. Must be 1, 3, or 6.")

ALL_HORIZONS: Final[tuple[int, ...]] = (1, 3, 6)

# Verified WFP HDX CKAN dataset slugs & direct CSV fallback URLs (Gate 0 verified)
WFP_COUNTRY_SPECS: Final[dict[str, dict[str, str]]] = {
    "UGA": {
        "name": "Uganda",
        "currency": "UGX",
        "capital_hint": "Kampala",
        "hdx_package_id": "wfp-food-prices-for-uganda",
        "fallback_url": (
            "https://data.humdata.org/dataset/883929b1-521e-4834-97f5-0ccc2df75b89/"
            "resource/e082d683-cad5-4dcd-bf54-db76ae254d33/download/wfp_food_prices_uga.csv"
        ),
        "license": "CC BY-IGO (World Food Programme / HDX)",
    },
    "KEN": {
        "name": "Kenya",
        "currency": "KES",
        "capital_hint": "Nairobi",
        "hdx_package_id": "wfp-food-prices-for-kenya",
        "fallback_url": (
            "https://data.humdata.org/dataset/e0d3fba6-f9a2-45d7-b949-140c455197ff/"
            "resource/517ee1bf-2437-4f8c-aa1b-cb9925b9d437/download/wfp_food_prices_ken.csv"
        ),
        "license": "CC BY-IGO (World Food Programme / HDX)",
    },
    "TZA": {
        "name": "Tanzania",
        "currency": "TZS",
        "capital_hint": "Dar es Salaam",
        "hdx_package_id": "wfp-food-prices-for-united-republic-of-tanzania",
        "fallback_url": (
            "https://data.humdata.org/dataset/5090d858-a300-49fe-a953-4ec4e3526fc2/"
            "resource/2ff38c1a-a8f7-45b2-9209-090200c859da/download/wfp_food_prices_tza.csv"
        ),
        "license": "CC BY-IGO (World Food Programme / HDX)",
    },
    "RWA": {
        "name": "Rwanda",
        "currency": "RWF",
        "capital_hint": "Kigali",
        "hdx_package_id": "wfp-food-prices-for-rwanda",
        "fallback_url": (
            "https://data.humdata.org/dataset/a4a84c1c-81d1-491b-9fbe-1955ae736508/"
            "resource/8c22eeb5-cc2e-46bc-8a0d-08b7486b2486/download/wfp_food_prices_rwa.csv"
        ),
        "license": "CC BY-IGO (World Food Programme / HDX)",
    },
    "ETH": {
        "name": "Ethiopia",
        "currency": "ETB",
        "capital_hint": "Addis Ababa",
        "hdx_package_id": "wfp-food-prices-for-ethiopia",
        "fallback_url": (
            "https://data.humdata.org/dataset/2e4f1922-e446-4b57-a98a-d0e2d5e34afa/"
            "resource/87bac18e-f3aa-4b29-8cf8-76763e823dc5/download/wfp_food_prices_eth.csv"
        ),
        "license": "CC BY-IGO (World Food Programme / HDX)",
    },
}

PHASE_SPECS: Final[dict[str, dict[str, Any]]] = {
    "1": {
        "phase": "1",
        "name": "Phase 1: Uganda Multi-Market Core (WFP HDX)",
        "short_label": "Phase 1 (Uganda)",
        "countries": ["UGA"],
        "raw_subdir": "wfp_east_africa",
        "license": "CC BY-IGO (WFP / Humanitarian Data Exchange)",
        "min_series_months": 24,
    },
    "2": {
        "phase": "2",
        "name": "Phase 2: East Africa Cross-Border Expansion (UGA/KEN/TZA/RWA/ETH)",
        "short_label": "Phase 2 (East Africa)",
        "countries": ["UGA", "KEN", "TZA", "RWA", "ETH"],
        "raw_subdir": "wfp_east_africa",
        "license": "CC BY-IGO (WFP / Humanitarian Data Exchange)",
        "min_series_months": 24,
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
PROCESSED_DATA_DIR: Final[Path] = DATA_DIR / "processed"

MODELS_DIR: Final[Path] = PROJECT_ROOT / "models"
VISUALIZATIONS_DIR: Final[Path] = PROJECT_ROOT / "visualizations"
PHASE_VISUALIZATIONS_DIR: Final[Path] = VISUALIZATIONS_DIR / f"phase{ACTIVE_PHASE}"
CROSS_PHASE_VISUALIZATIONS_DIR: Final[Path] = VISUALIZATIONS_DIR / "cross_phase"
REPORTS_DIR: Final[Path] = PROJECT_ROOT / "reports"
GENERATED_REPORTS_DIR: Final[Path] = REPORTS_DIR / "generated"
LOGS_DIR: Final[Path] = PROJECT_ROOT / "logs"

PROVENANCE_MANIFEST_PATH: Final[Path] = RAW_DATA_DIR / f"provenance_manifest_phase{ACTIVE_PHASE}.json"
CLEAN_PANEL_PARQUET: Final[Path] = PROCESSED_DATA_DIR / f"prices_panel_phase{ACTIVE_PHASE}.parquet"
CLEAN_PANEL_CSV: Final[Path] = PROCESSED_DATA_DIR / f"prices_panel_phase{ACTIVE_PHASE}.csv"
VALIDATION_REPORT_MD: Final[Path] = GENERATED_REPORTS_DIR / f"data_validation_report_phase{ACTIVE_PHASE}.md"

LEADERBOARD_CSV: Final[Path] = GENERATED_REPORTS_DIR / "model_leaderboard_all_phases.csv"
TEST_FINALISTS_SUMMARY_JSON: Final[Path] = GENERATED_REPORTS_DIR / f"test_finalists_summary_phase{ACTIVE_PHASE}.json"
LEARNING_CURVE_CSV: Final[Path] = GENERATED_REPORTS_DIR / f"learning_curve_phase{ACTIVE_PHASE}.csv"
REGIME_AUDIT_CSV: Final[Path] = GENERATED_REPORTS_DIR / f"regime_and_shock_audit_phase{ACTIVE_PHASE}.csv"
REGIME_AUDIT_MD: Final[Path] = GENERATED_REPORTS_DIR / f"regime_and_shock_audit_phase{ACTIVE_PHASE}.md"
WHAT_IF_CSV: Final[Path] = GENERATED_REPORTS_DIR / f"what_if_simulation_phase{ACTIVE_PHASE}.csv"
WHAT_IF_JSON: Final[Path] = GENERATED_REPORTS_DIR / f"what_if_simulation_phase{ACTIVE_PHASE}.json"


def features_path(horizon: int | None = None, phase: str | None = None, ext: str = "parquet") -> Path:
    """Return horizon- and phase-scoped engineered feature table path."""
    p = ACTIVE_PHASE if phase is None else str(phase).strip()
    h = ACTIVE_HORIZON if horizon is None else int(horizon)
    return PROCESSED_DATA_DIR / f"prices_features_phase{p}_h{h}.{ext.lstrip('.')}"


def model_artifact_path(slug: str, horizon: int | None = None, phase: str | None = None) -> Path:
    """Return the canonical phase- and horizon-scoped .joblib path for any model slug."""
    p = ACTIVE_PHASE if phase is None else str(phase).strip()
    h = ACTIVE_HORIZON if horizon is None else int(horizon)
    return MODELS_DIR / f"{slug}_phase{p}_h{h}.joblib"


def oof_predictions_path(slug: str, horizon: int | None = None, phase: str | None = None) -> Path:
    """Return path for saved validation/test prediction table per model."""
    p = ACTIVE_PHASE if phase is None else str(phase).strip()
    h = ACTIVE_HORIZON if horizon is None else int(horizon)
    return PROCESSED_DATA_DIR / f"preds_{slug}_phase{p}_h{h}.parquet"


def phase_report_path(stem: str, ext: str = "csv", phase: str | None = None) -> Path:
    """Return a canonical phase-scoped path inside reports/generated/."""
    p = ACTIVE_PHASE if phase is None else str(phase).strip()
    return GENERATED_REPORTS_DIR / f"{stem}_phase{p}.{ext.lstrip('.')}"


def phase_log_stem(script_name: str, phase: str | None = None) -> str:
    """Return a canonical phase-scoped log filename stem."""
    p = ACTIVE_PHASE if phase is None else str(phase).strip()
    return f"{script_name}_phase{p}"


# ------------------------------------------------------------------------------
# 4. CANONICAL COLUMNS, CLEANING RULES & CHRONOLOGICAL SPLIT DATES
# ------------------------------------------------------------------------------
REQUIRED_RAW_COLS: Final[list[str]] = [
    "date",
    "admin1",
    "market",
    "latitude",
    "longitude",
    "category",
    "commodity",
    "unit",
    "priceflag",
    "pricetype",
    "currency",
    "price",
    "usdprice",
]

# Non-agricultural categories excluded so we strictly forecast food commodities
EXCLUDED_CATEGORIES: Final[set[str]] = {
    "non-food",
    "miscellaneous food",
}
EXCLUDED_COMMODITY_KEYWORDS: Final[tuple[str, ...]] = (
    "wage",
    "labour",
    "labor",
    "fuel",
    "diesel",
    "petrol",
    "exchange",
    "usd/lcu",
    "charcoal",
    "firewood",
    "livestock",
    "goat",
    "sheep",
    "cattle",
    "oxen",
    "camel",
)

# Exact mass/volume unit standardization factors -> canonical per-1-KG or per-1-L
UNIT_CONVERSION_MAP: Final[dict[str, tuple[str, float]]] = {
    "KG": ("KG", 1.0),
    "1 KG": ("KG", 1.0),
    "2 KG": ("KG", 2.0),
    "5 KG": ("KG", 5.0),
    "10 KG": ("KG", 10.0),
    "25 KG": ("KG", 25.0),
    "50 KG": ("KG", 50.0),
    "64 KG": ("KG", 64.0),
    "90 KG": ("KG", 90.0),
    "100 KG": ("KG", 100.0),
    "MT": ("KG", 1000.0),
    "100 G": ("KG", 0.1),
    "200 G": ("KG", 0.2),
    "250 G": ("KG", 0.25),
    "400 G": ("KG", 0.4),
    "500 G": ("KG", 0.5),
    "750 G": ("KG", 0.75),
    "L": ("L", 1.0),
    "1 L": ("L", 1.0),
    "500 ML": ("L", 0.5),
    "250 ML": ("L", 0.25),
}

# Chronological split cutoffs (verified against 2000–2026 WFP Gate 0 coverage)
# Target date = origin_date + h months.
# Train target dates <= 2023-06 | Val target dates 2023-07..2024-12 | Test >= 2025-01
TRAIN_END_DATE: Final[str] = "2023-06-30"
VAL_START_DATE: Final[str] = "2023-07-01"
VAL_END_DATE: Final[str] = "2024-12-31"
TEST_START_DATE: Final[str] = "2025-01-01"

# Expanding-window walk-forward CV folds strictly inside Train (target dates)
WALK_FORWARD_FOLDS: Final[list[tuple[str, str, str]]] = [
    ("fold1", "2020-07-01", "2021-06-30"),
    ("fold2", "2021-07-01", "2022-06-30"),
    ("fold3", "2022-07-01", "2023-06-30"),
]

# Monthly shock threshold: absolute 1-month log-return >= 10% (or YoY >= 25%)
SHOCK_MOM_THRESHOLD: Final[float] = 0.10
SHOCK_YOY_THRESHOLD: Final[float] = 0.25

# Key identifier & target columns
SERIES_ID_COL: Final[str] = "series_id"
DATE_COL: Final[str] = "date"
TARGET_DATE_COL: Final[str] = "target_date"
PRICE_COL: Final[str] = "price_std"
USD_PRICE_COL: Final[str] = "usd_price_std"
TARGET_LOG_RETURN_COL: Final[str] = "target_log_return"
TARGET_PRICE_COL: Final[str] = "target_price"
SEASONAL_SCALE_COL: Final[str] = "series_seasonal_scale"

# Canonical causal feature columns (50 features, all strictly <= origin date t)
FEATURE_COLUMNS: Final[list[str]] = [
    "log_price",
    "log_usd_price",
    "months_since_prev_obs",
    "series_obs_index",
    "log_price_lag_1",
    "log_price_lag_2",
    "log_price_lag_3",
    "log_price_lag_6",
    "log_price_lag_12",
    "log_ret_1m",
    "log_ret_2m",
    "log_ret_3m",
    "log_ret_6m",
    "log_ret_12m",
    "ret_accel_1m",
    "log_price_vs_ma_3m",
    "log_price_vs_ma_6m",
    "log_price_vs_ma_12m",
    "log_price_std_3m",
    "log_price_std_6m",
    "log_price_std_12m",
    "log_price_range_3m",
    "log_price_range_6m",
    "log_price_range_12m",
    "ret_vol_3m",
    "ret_vol_6m",
    "ret_vol_12m",
    "ema_spread_3_12",
    "expanding_zscore",
    "month_num",
    "month_sin_1",
    "month_cos_1",
    "month_sin_2",
    "month_cos_2",
    "year_num",
    "latitude",
    "longitude",
    "spread_vs_national_med",
    "national_price_dispersion",
    "national_med_ret_1m",
    "usd_ret_1m",
    "regional_med_usd_ret_1m",
    "spread_vs_regional_usd",
    "implied_fx_ret_1m",
    "is_wholesale",
    "is_unit_litre",
    "country_iso_code",
    "commodity_code",
    "category_code",
    "market_code",
]

# ==============================================================================
# FILE: scripts/data_processing/04_clean_and_normalize.py
# PURPOSE: Clean raw WFP food prices: filter non-food items, standardize all
#          mass/volume units to per-1-KG or per-1-L, keep Retail and Wholesale
#          strictly isolated, deduplicate to monthly series, and flag actual vs
#          aggregate observations.
# ==============================================================================

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    DATE_COL,
    EXCLUDED_CATEGORIES,
    EXCLUDED_COMMODITY_KEYWORDS,
    PHASE_CONFIG,
    PRICE_COL,
    SERIES_ID_COL,
    UNIT_CONVERSION_MAP,
    USD_PRICE_COL,
)
from scripts.utils.logging_setup import log_row_count_diff


def _slug(text: str) -> str:
    return (
        str(text)
        .strip()
        .lower()
        .replace("/", "_")
        .replace("(", "")
        .replace(")", "")
        .replace(",", "")
        .replace(" ", "_")
    )


def clean_and_normalize_prices(
    raw_df: pd.DataFrame,
    logger: logging.Logger | None = None,
    min_series_months: int | None = None,
) -> pd.DataFrame:
    """Return a clean, unit-standardized monthly food price panel."""
    min_months = int(PHASE_CONFIG["min_series_months"]) if min_series_months is None else int(min_series_months)
    df = raw_df.copy()

    # 1. Valid dates & positive prices
    before = len(df)
    df = df.dropna(subset=[DATE_COL, "price", "market", "commodity", "pricetype", "unit"])
    df = df[df["price"] > 0].copy()
    if logger:
        log_row_count_diff(logger, before, len(df), "drop_missing_dates_and_nonpositive_prices")

    # 2. Exclude non-food categories & keywords (wages, fuel, livestock, FX)
    before = len(df)
    cat_lower = df["category"].fillna("").str.lower()
    comm_lower = df["commodity"].fillna("").str.lower()
    kw_mask = pd.Series(False, index=df.index)
    for kw in EXCLUDED_COMMODITY_KEYWORDS:
        kw_mask = kw_mask | comm_lower.str.contains(kw, regex=False)
    df = df[~(cat_lower.isin(EXCLUDED_CATEGORIES) | kw_mask)].copy()
    if logger:
        log_row_count_diff(logger, before, len(df), "filter_agricultural_food_commodities")

    # 3. Standardize mass/volume units to per-1-KG or per-1-L
    before = len(df)
    unit_key = df["unit"].fillna("").str.upper().str.strip()
    mapped = unit_key.map(UNIT_CONVERSION_MAP)
    df = df[mapped.notna()].copy()
    mapped = mapped[mapped.notna()]
    df["std_unit"] = [m[0] for m in mapped]
    df["unit_factor"] = [float(m[1]) for m in mapped]
    df[PRICE_COL] = df["price"].astype(float) / df["unit_factor"]
    df[USD_PRICE_COL] = df["usdprice"].astype(float) / df["unit_factor"]
    if logger:
        log_row_count_diff(logger, before, len(df), "standardize_units_to_per_kg_or_l")

    # 4. Canonical monthly timestamp (1st of month) & strict series_id (Retail != Wholesale)
    df[DATE_COL] = df[DATE_COL].dt.to_period("M").dt.to_timestamp()
    df["is_actual"] = (df["priceflag"].fillna("").str.lower() == "actual").astype(int)
    df[SERIES_ID_COL] = (
        df["country_iso"].str.upper()
        + "__"
        + df["market"].map(_slug)
        + "__"
        + df["commodity"].map(_slug)
        + "__"
        + df["pricetype"].map(_slug)
        + "__"
        + df["std_unit"].str.lower()
    )

    # 5. Deduplicate multiple observations in the same (series_id, month)
    before = len(df)
    df = (
        df.sort_values([SERIES_ID_COL, DATE_COL, "is_actual"], ascending=[True, True, False])
        .groupby([SERIES_ID_COL, DATE_COL], as_index=False)
        .agg(
            country_iso=("country_iso", "first"),
            country_name=("country_name", "first"),
            admin1=("admin1", "first"),
            market=("market", "first"),
            latitude=("latitude", "median"),
            longitude=("longitude", "median"),
            category=("category", "first"),
            commodity=("commodity", "first"),
            pricetype=("pricetype", "first"),
            std_unit=("std_unit", "first"),
            currency=("currency", "first"),
            price_std=(PRICE_COL, "median"),
            usd_price_std=(USD_PRICE_COL, "median"),
            is_actual=("is_actual", "max"),
        )
    )
    if logger:
        log_row_count_diff(logger, before, len(df), "deduplicate_monthly_series")

    # 6. Remove extreme corrupted price typos (>10x single-month jump followed by immediate reversal)
    df = df.sort_values([SERIES_ID_COL, DATE_COL]).reset_index(drop=True)
    log_p = np.log(df[PRICE_COL].clip(lower=1e-6))
    prev_diff = log_p - df.groupby(SERIES_ID_COL)[PRICE_COL].transform(lambda s: np.log(s.shift(1).clip(lower=1e-6)))
    next_diff = df.groupby(SERIES_ID_COL)[PRICE_COL].transform(lambda s: np.log(s.shift(-1).clip(lower=1e-6))) - log_p
    spike_typo = (prev_diff.abs() > 2.3) & (next_diff.abs() > 2.3) & ((prev_diff * next_diff) < 0)
    before = len(df)
    df = df[~spike_typo].copy()
    if logger:
        log_row_count_diff(logger, before, len(df), "remove_single_month_10x_reversal_typos")

    # 7. Enforce minimum monthly series length so seasonal lags (t-12) & walk-forward CV are meaningful
    before = len(df)
    counts = df.groupby(SERIES_ID_COL)[DATE_COL].transform("nunique")
    df = df[counts >= min_months].sort_values([SERIES_ID_COL, DATE_COL]).reset_index(drop=True)
    if logger:
        log_row_count_diff(logger, before, len(df), f"filter_min_{min_months}_months_per_series")

    return df

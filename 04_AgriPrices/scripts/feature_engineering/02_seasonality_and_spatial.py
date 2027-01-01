# ==============================================================================
# FILE: scripts/feature_engineering/02_seasonality_and_spatial.py
# PURPOSE: Calendar seasonality (Fourier harmonics), national/market spatial
#          spreads at time t, and cross-border East African spillover signals
#          (strictly causal at time t, zero future information).
# ==============================================================================

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.config import DATE_COL, SERIES_ID_COL, USD_PRICE_COL


def add_seasonality_and_spatial_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add cyclical calendar encodings and causal cross-market / cross-border features."""
    out = df.copy()
    month = out[DATE_COL].dt.month.astype(float)
    out["month_num"] = month
    out["month_sin_1"] = np.sin(2.0 * np.pi * month / 12.0)
    out["month_cos_1"] = np.cos(2.0 * np.pi * month / 12.0)
    out["month_sin_2"] = np.sin(4.0 * np.pi * month / 12.0)
    out["month_cos_2"] = np.cos(4.0 * np.pi * month / 12.0)
    out["year_num"] = out[DATE_COL].dt.year.astype(float)

    # Geographic coordinates (fill rare missing coords with country median)
    for col in ("latitude", "longitude"):
        out[col] = out.groupby("country_iso")[col].transform(lambda s: s.fillna(s.median())).fillna(0.0)

    # National same-month commodity median & dispersion at time t (strictly <= t)
    nat_keys = ["country_iso", "commodity", "pricetype", "std_unit", DATE_COL]
    nat_med_log = out.groupby(nat_keys)["log_price"].transform("median")
    nat_std_log = out.groupby(nat_keys)["log_price"].transform("std").fillna(0.0)
    nat_ret_1m = out.groupby(nat_keys)["log_ret_1m"].transform("median").fillna(0.0)

    out["spread_vs_national_med"] = out["log_price"] - nat_med_log
    out["national_price_dispersion"] = nat_std_log
    out["national_med_ret_1m"] = nat_ret_1m

    # Cross-border East African USD-price benchmark at time t (leave-one-country-out median)
    # In Phase 1 (single country), regional benchmark falls back cleanly to national USD median.
    reg_keys = ["commodity", "std_unit", DATE_COL]
    reg_med_usd = out.groupby(reg_keys)["log_usd_price"].transform("median")
    reg_ret_usd = (
        out.sort_values([SERIES_ID_COL, DATE_COL])
        .groupby(SERIES_ID_COL)["log_usd_price"]
        .diff(1)
        .fillna(0.0)
    )
    out["usd_ret_1m"] = reg_ret_usd
    out["regional_med_usd_ret_1m"] = out.groupby(reg_keys)["usd_ret_1m"].transform("median").fillna(0.0)
    out["spread_vs_regional_usd"] = (out["log_usd_price"] - reg_med_usd).fillna(0.0)

    # Implied local FX pressure: local log-return minus USD log-return over 1m & 3m
    out["implied_fx_ret_1m"] = (out["log_ret_1m"] - out["usd_ret_1m"]).fillna(0.0)

    # Binary indicators for price type & observation provenance
    out["is_wholesale"] = (out["pricetype"].str.lower() == "wholesale").astype(float)
    out["is_unit_litre"] = (out["std_unit"].str.upper() == "L").astype(float)

    # Compact integer category codes (stable alphabetical ordering)
    for cat_col in ("country_iso", "commodity", "category", "market"):
        codes = pd.Categorical(out[cat_col].fillna("UNKNOWN"), categories=sorted(out[cat_col].dropna().unique())).codes
        out[f"{cat_col}_code"] = codes.astype(float)

    return out

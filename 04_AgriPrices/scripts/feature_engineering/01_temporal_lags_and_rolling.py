# ==============================================================================
# FILE: scripts/feature_engineering/01_temporal_lags_and_rolling.py
# PURPOSE: Strictly causal (<= t) per-series temporal lag, log-return, rolling
#          volatility, momentum, and recency features. Zero future leakage.
# ==============================================================================

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.config import DATE_COL, PRICE_COL, SERIES_ID_COL, USD_PRICE_COL


def add_temporal_lag_features(panel_df: pd.DataFrame) -> pd.DataFrame:
    """Add strictly causal temporal features computed using observations <= t."""
    df = panel_df.sort_values([SERIES_ID_COL, DATE_COL]).reset_index(drop=True).copy()
    df["log_price"] = np.log(df[PRICE_COL].clip(lower=1e-6))
    df["log_usd_price"] = np.log(df[USD_PRICE_COL].clip(lower=1e-6))

    grp = df.groupby(SERIES_ID_COL, sort=False)

    # Months elapsed since previous observation (captures reporting gaps)
    prev_date = grp[DATE_COL].shift(1)
    df["months_since_prev_obs"] = (
        ((df[DATE_COL] - prev_date).dt.days / 30.4375).fillna(1.0).clip(lower=0.0, upper=36.0)
    )
    df["series_obs_index"] = grp.cumcount().astype(float)

    # Lagged log-prices & causal log-returns (all <= t)
    for lag in (1, 2, 3, 6, 12):
        lag_lp = grp["log_price"].shift(lag)
        df[f"log_price_lag_{lag}"] = lag_lp
        df[f"log_ret_{lag}m"] = df["log_price"] - lag_lp

    # Acceleration (change in 1-month momentum)
    df["ret_accel_1m"] = df["log_ret_1m"] - grp["log_ret_1m"].shift(1)

    # Rolling statistics over past prices & returns (strictly <= t, current inclusive)
    for win in (3, 6, 12):
        roll_mean = grp["log_price"].transform(lambda s: s.rolling(win, min_periods=1).mean())
        roll_std = grp["log_price"].transform(lambda s: s.rolling(win, min_periods=2).std())
        roll_min = grp["log_price"].transform(lambda s: s.rolling(win, min_periods=1).min())
        roll_max = grp["log_price"].transform(lambda s: s.rolling(win, min_periods=1).max())
        ret_vol = grp["log_ret_1m"].transform(lambda s: s.rolling(win, min_periods=2).std())

        df[f"log_price_vs_ma_{win}m"] = df["log_price"] - roll_mean
        df[f"log_price_std_{win}m"] = roll_std.fillna(0.0)
        df[f"log_price_range_{win}m"] = (roll_max - roll_min).fillna(0.0)
        df[f"ret_vol_{win}m"] = ret_vol.fillna(0.0)

    # Exponential moving average spread (momentum signal)
    ema3 = grp["log_price"].transform(lambda s: s.ewm(span=3, adjust=False).mean())
    ema12 = grp["log_price"].transform(lambda s: s.ewm(span=12, adjust=False).mean())
    df["ema_spread_3_12"] = ema3 - ema12

    # Same-month seasonal z-score using ONLY expanding past observations of this series
    exp_mean = grp["log_price"].transform(lambda s: s.expanding(min_periods=2).mean())
    exp_std = grp["log_price"].transform(lambda s: s.expanding(min_periods=3).std()).replace(0.0, np.nan)
    df["expanding_zscore"] = ((df["log_price"] - exp_mean) / exp_std).fillna(0.0).clip(-5.0, 5.0)

    return df

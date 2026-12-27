# ==============================================================================
# FILE: scripts/feature_engineering/02_user_behavioral_features.py
# PURPOSE: Strictly cutoff-bounded Shopper RFM (Recency, Frequency, Monetary),
#          price affinity, category diversity entropy, repeat propensity, and
#          dense SVD user content profiles
# ==============================================================================

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

from scripts.config import EVENT_VALUE_COL, ITEM_IDX_COL, TIMESTAMP_COL, USER_IDX_COL
from scripts.evaluation.splits import classify_user_activity_tier


def compute_user_historical_features(
    users_df: pd.DataFrame,
    items_df: pd.DataFrame,
    history_df: pd.DataFrame,
    item_hist_df: pd.DataFrame,
    item_svd_embeddings: np.ndarray,
    cutoff_utc: pd.Timestamp,
) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Build leak-free user behavioral RFM statistics and L2-normalized SVD user
    preference vectors strictly from history_df (timestamp <= cutoff_utc).
    """
    if len(history_df) > 0:
        max_ts = cast(pd.Timestamp, pd.Timestamp(cast(Any, history_df[TIMESTAMP_COL].max())))
        if max_ts > cutoff_utc:
            raise ValueError(
                f"Temporal leakage detected in user features: max_ts={max_ts} > cutoff={cutoff_utc}"
            )

    ordered_users = users_df.sort_values(USER_IDX_COL).reset_index(drop=True)
    n_users = len(ordered_users)
    n_svd = item_svd_embeddings.shape[1]

    user_hist_events = np.zeros(n_users, dtype=np.int32)
    user_unique_items = np.zeros(n_users, dtype=np.int32)
    user_recency_days = np.full(n_users, 365.0, dtype=np.float32)
    user_tenure_days = np.zeros(n_users, dtype=np.float32)
    user_mean_val = np.zeros(n_users, dtype=np.float32)
    user_sum_val = np.zeros(n_users, dtype=np.float32)
    user_mean_log_price = np.zeros(n_users, dtype=np.float32)
    user_std_log_price = np.full(n_users, 0.5, dtype=np.float32)
    user_cat_entropy = np.zeros(n_users, dtype=np.float32)
    user_svd_profiles = np.zeros((n_users, n_svd), dtype=np.float32)

    item_log_prices = item_hist_df.sort_values(ITEM_IDX_COL)["item_log_price"].to_numpy(
        dtype=np.float32
    )
    global_mean_lp = float(np.mean(item_log_prices)) if len(item_log_prices) > 0 else 2.5
    user_mean_log_price[:] = global_mean_lp

    item_categories = items_df.sort_values(ITEM_IDX_COL)["category"].astype(str).to_numpy()

    if len(history_df) > 0:
        work = cast(
            pd.DataFrame,
            history_df[[USER_IDX_COL, ITEM_IDX_COL, TIMESTAMP_COL, EVENT_VALUE_COL]].copy(),
        )
        days_ago = (
            (cutoff_utc - pd.Series(work[TIMESTAMP_COL])).dt.total_seconds().to_numpy(dtype=np.float64)
            / 86400.0
        )
        days_ago = np.clip(days_ago, 0.0, 3650.0)
        work["days_ago"] = days_ago.astype(np.float32)
        work["item_lp"] = item_log_prices[pd.Series(work[ITEM_IDX_COL]).to_numpy(dtype=np.int32)]
        work["item_cat"] = item_categories[pd.Series(work[ITEM_IDX_COL]).to_numpy(dtype=np.int32)]

        # Recency-decayed affinity weights for SVD user profile centroid (half-life = 120 days)
        rec_decay = np.exp(-np.log(2.0) * (days_ago / 120.0))
        ev_weights = np.clip(pd.Series(work[EVENT_VALUE_COL]).to_numpy(dtype=np.float64), 0.25, 10.0)
        profile_w = (rec_decay * ev_weights).astype(np.float32)

        u_arr = pd.Series(work[USER_IDX_COL]).to_numpy(dtype=np.int32)
        i_arr = pd.Series(work[ITEM_IDX_COL]).to_numpy(dtype=np.int32)
        weighted_vecs = item_svd_embeddings[i_arr] * profile_w[:, None]
        np.add.at(user_svd_profiles, u_arr, weighted_vecs)

        norms = np.linalg.norm(user_svd_profiles, axis=1)
        nz = norms > 1e-8
        if np.any(nz):
            user_svd_profiles[nz] = np.asarray(
                normalize(user_svd_profiles[nz], norm="l2", axis=1), dtype=np.float32
            )

        grp = work.groupby(USER_IDX_COL, sort=False)
        agg = grp.agg(
            ev_cnt=(ITEM_IDX_COL, "count"),
            ui_cnt=(ITEM_IDX_COL, "nunique"),
            min_days=("days_ago", "min"),
            max_days=("days_ago", "max"),
            mean_v=(EVENT_VALUE_COL, "mean"),
            sum_v=(EVENT_VALUE_COL, "sum"),
            mean_lp=("item_lp", "mean"),
            std_lp=("item_lp", "std"),
        )
        u_idx = agg.index.to_numpy(dtype=np.int32)
        user_hist_events[u_idx] = pd.Series(agg["ev_cnt"]).to_numpy(dtype=np.int32)
        user_unique_items[u_idx] = pd.Series(agg["ui_cnt"]).to_numpy(dtype=np.int32)
        user_recency_days[u_idx] = pd.Series(agg["min_days"]).to_numpy(dtype=np.float32)
        user_tenure_days[u_idx] = pd.Series(agg["max_days"]).to_numpy(dtype=np.float32)
        user_mean_val[u_idx] = pd.Series(agg["mean_v"]).to_numpy(dtype=np.float32)
        user_sum_val[u_idx] = pd.Series(agg["sum_v"]).to_numpy(dtype=np.float32)
        user_mean_log_price[u_idx] = pd.Series(agg["mean_lp"]).to_numpy(dtype=np.float32)
        user_std_log_price[u_idx] = (
            pd.Series(agg["std_lp"]).fillna(0.35).clip(lower=0.10).to_numpy(dtype=np.float32)
        )

        # Default cold-user recency to max observed recency + 30 days
        max_obs_rec = float(np.max(user_recency_days[u_idx])) if u_idx.size > 0 else 365.0
        cold_u_mask = user_hist_events == 0
        user_recency_days[cold_u_mask] = max_obs_rec + 30.0

        # Vectorized Shannon category entropy per user
        cat_counts = (
            work.groupby([USER_IDX_COL, "item_cat"], sort=False)
            .size()
            .to_frame("cnt")
            .reset_index()
        )
        cat_totals = cat_counts.groupby(USER_IDX_COL)["cnt"].transform("sum").to_numpy(dtype=np.float64)
        p_cat = cat_counts["cnt"].to_numpy(dtype=np.float64) / np.maximum(1.0, cat_totals)
        cat_counts["ent_term"] = (-p_cat * np.log2(np.clip(p_cat, 1e-12, 1.0))).astype(np.float32)
        ent_series = pd.Series(cat_counts.groupby(USER_IDX_COL, sort=False)["ent_term"].sum())
        user_cat_entropy[ent_series.index.to_numpy(dtype=np.int32)] = ent_series.to_numpy(
            dtype=np.float32
        )

    repeat_ev = np.maximum(0, user_hist_events - user_unique_items)
    user_repeat_ratio = (
        repeat_ev.astype(np.float32) / np.maximum(1.0, user_hist_events.astype(np.float32))
    ).astype(np.float32)
    user_log_events = np.log1p(user_hist_events.astype(np.float32)).astype(np.float32)
    activity_tiers = [classify_user_activity_tier(int(c)) for c in user_hist_events]

    user_feat_df = pd.DataFrame(
        {
            USER_IDX_COL: ordered_users[USER_IDX_COL].to_numpy(dtype=np.int32),
            "user_hist_events": user_hist_events,
            "user_unique_items": user_unique_items,
            "user_log_events": user_log_events,
            "user_repeat_ratio": user_repeat_ratio,
            "user_recency_days": user_recency_days,
            "user_tenure_days": user_tenure_days,
            "user_mean_event_value": user_mean_val,
            "user_total_event_value": user_sum_val,
            "user_mean_log_price": user_mean_log_price,
            "user_std_log_price": user_std_log_price,
            "user_category_entropy": user_cat_entropy,
            "user_activity_tier": activity_tiers,
        }
    )
    return user_feat_df, user_svd_profiles

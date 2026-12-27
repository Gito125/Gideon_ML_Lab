# ==============================================================================
# FILE: scripts/feature_engineering/01_item_content_features.py
# PURPOSE: Product TF-IDF + TruncatedSVD semantic representations and strictly
#          cutoff-bounded item popularity, velocity, price tier, and repeat features
# ==============================================================================

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from scripts.config import (
    EVENT_VALUE_COL,
    ITEM_IDX_COL,
    RANDOM_SEED,
    SVD_TEXT_COMPONENTS,
    TIMESTAMP_COL,
    USER_IDX_COL,
)


def build_item_corpus(items_df: pd.DataFrame) -> list[str]:
    """Assemble clean product metadata corpus from title, brand, category, and description."""
    ordered = items_df.sort_values(ITEM_IDX_COL).reset_index(drop=True)
    corpus = (
        ordered["title"].fillna("")
        + " "
        + ordered["brand_or_store"].fillna("")
        + " "
        + ordered["category"].fillna("")
        + " "
        + ordered["description_text"].fillna("")
    )
    return [str(text).strip() or "catalog item" for text in corpus.tolist()]


def fit_item_content_representations(
    items_df: pd.DataFrame,
    n_components: int = SVD_TEXT_COMPONENTS,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """
    Fit L2-normalized TF-IDF sparse vectors and dense TruncatedSVD item embeddings
    across catalog text metadata (intrinsic item attributes available at listing time).
    """
    corpus = build_item_corpus(items_df)
    vectorizer = TfidfVectorizer(
        max_features=12_000,
        ngram_range=(1, 2),
        min_df=2,
        stop_words="english",
        sublinear_tf=True,
        dtype=cast(Any, np.float32),
    )
    tfidf_raw = cast(sparse.csr_matrix, vectorizer.fit_transform(corpus).tocsr())
    tfidf_matrix = cast(sparse.csr_matrix, normalize(tfidf_raw, norm="l2", axis=1, copy=False))
    tfidf_shape = cast(tuple[int, int], tfidf_matrix.shape)

    max_comp = max(4, min(n_components, tfidf_shape[1] - 1, tfidf_shape[0] - 1))
    svd = TruncatedSVD(n_components=max_comp, random_state=seed)
    svd_raw = svd.fit_transform(tfidf_matrix).astype(np.float32)
    svd_normed = np.asarray(normalize(svd_raw, norm="l2", axis=1, copy=False), dtype=np.float32)

    return {
        "vectorizer": vectorizer,
        "svd_model": svd,
        "tfidf_matrix": tfidf_matrix,
        "item_svd_embeddings": svd_normed,
        "svd_explained_variance": float(np.sum(svd.explained_variance_ratio_)),
    }


def compute_item_historical_features(
    items_df: pd.DataFrame,
    history_df: pd.DataFrame,
    cutoff_utc: pd.Timestamp,
) -> pd.DataFrame:
    """
    Compute strictly leak-free item behavioral and price statistics using ONLY
    events with timestamp <= cutoff_utc.
    """
    if len(history_df) > 0:
        max_ts = cast(pd.Timestamp, pd.Timestamp(cast(Any, history_df[TIMESTAMP_COL].max())))
        if max_ts > cutoff_utc:
            raise ValueError(
                f"Temporal leakage detected in item features: max_ts={max_ts} > cutoff={cutoff_utc}"
            )

    ordered = items_df.sort_values(ITEM_IDX_COL).reset_index(drop=True)
    n_items = len(ordered)

    hist_events = np.zeros(n_items, dtype=np.int32)
    unique_users = np.zeros(n_items, dtype=np.int32)
    recent_30d_events = np.zeros(n_items, dtype=np.int32)
    recent_90d_events = np.zeros(n_items, dtype=np.int32)
    mean_event_val = np.zeros(n_items, dtype=np.float32)

    if len(history_df) > 0:
        grp = history_df.groupby(ITEM_IDX_COL, sort=False)
        ev_cnt = pd.Series(grp[USER_IDX_COL].count())
        uu_cnt = pd.Series(grp[USER_IDX_COL].nunique())
        mv_val = pd.Series(grp[EVENT_VALUE_COL].mean())

        idx_arr = ev_cnt.index.to_numpy(dtype=np.int32)
        hist_events[idx_arr] = ev_cnt.to_numpy(dtype=np.int32)
        unique_users[idx_arr] = uu_cnt.reindex(ev_cnt.index).to_numpy(dtype=np.int32)
        mean_event_val[idx_arr] = mv_val.reindex(ev_cnt.index).to_numpy(dtype=np.float32)

        cut_30 = cutoff_utc - pd.Timedelta(days=30)
        cut_90 = cutoff_utc - pd.Timedelta(days=90)
        r30 = history_df.loc[history_df[TIMESTAMP_COL] > cut_30].groupby(ITEM_IDX_COL)[USER_IDX_COL].count()
        r90 = history_df.loc[history_df[TIMESTAMP_COL] > cut_90].groupby(ITEM_IDX_COL)[USER_IDX_COL].count()
        if not r30.empty:
            recent_30d_events[r30.index.to_numpy(dtype=np.int32)] = r30.to_numpy(dtype=np.int32)
        if not r90.empty:
            recent_90d_events[r90.index.to_numpy(dtype=np.int32)] = r90.to_numpy(dtype=np.int32)

    repeat_events = np.maximum(0, hist_events - unique_users)
    repeat_rate = (repeat_events.astype(np.float32) / np.maximum(1.0, hist_events.astype(np.float32))).astype(
        np.float32
    )
    trending_ratio = (
        (recent_30d_events.astype(np.float32) + 0.5) / (hist_events.astype(np.float32) + 5.0)
    ).astype(np.float32)
    log_popularity = np.log1p(hist_events.astype(np.float32)).astype(np.float32)

    # Price imputation & tiering fit strictly on items observed in history_df
    raw_prices = pd.Series(pd.to_numeric(ordered["unit_price"], errors="coerce")).to_numpy(
        dtype=np.float64
    )
    observed_mask = (hist_events > 0) & np.isfinite(raw_prices) & (raw_prices > 0)
    if np.any(observed_mask):
        obs_prices = raw_prices[observed_mask]
        median_price = float(np.median(obs_prices))
        q25, q50, q75 = [float(x) for x in np.percentile(obs_prices, [25, 50, 75])]
    else:
        finite_all = raw_prices[np.isfinite(raw_prices) & (raw_prices > 0)]
        median_price = float(np.median(finite_all)) if finite_all.size > 0 else 12.0
        q25, q50, q75 = median_price * 0.6, median_price, median_price * 1.6

    imputed_price = np.where(
        np.isfinite(raw_prices) & (raw_prices > 0),
        raw_prices,
        median_price,
    ).astype(np.float32)
    price_missing_flag = (~(np.isfinite(raw_prices) & (raw_prices > 0))).astype(np.int8)
    log_price = np.log1p(imputed_price).astype(np.float32)

    log_obs = np.log1p(raw_prices[observed_mask]) if np.any(observed_mask) else log_price
    mu_lp = float(np.mean(log_obs))
    sd_lp = max(1e-4, float(np.std(log_obs)))
    price_zscore = ((log_price - mu_lp) / sd_lp).astype(np.float32)

    price_tier = np.zeros(n_items, dtype=np.int8)
    price_tier = np.where(imputed_price > q25, 1, price_tier)
    price_tier = np.where(imputed_price > q50, 2, price_tier)
    price_tier = np.where(imputed_price > q75, 3, price_tier).astype(np.int8)

    out = pd.DataFrame(
        {
            ITEM_IDX_COL: ordered[ITEM_IDX_COL].to_numpy(dtype=np.int32),
            "item_hist_events": hist_events,
            "item_unique_users": unique_users,
            "item_log_popularity": log_popularity,
            "item_recent_30d_events": recent_30d_events,
            "item_recent_90d_events": recent_90d_events,
            "item_trending_ratio": trending_ratio,
            "item_repeat_rate": repeat_rate,
            "item_mean_event_value": mean_event_val,
            "item_imputed_price": imputed_price,
            "item_price_missing_flag": price_missing_flag,
            "item_log_price": log_price,
            "item_price_zscore": price_zscore,
            "item_price_tier": price_tier,
            "is_cold_catalog_item": ordered["is_cold_catalog_item"].astype(np.int8).to_numpy(),
        }
    )
    return out

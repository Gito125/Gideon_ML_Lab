# ==============================================================================
# FILE: scripts/recommender/common.py
# PURPOSE: Shared zero-retraining Champion loader, human-readable attribution
#          tag generator, and catalog lookup helpers for scripts/recommender/
# ==============================================================================

from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd

from scripts.config import (
    ACTIVE_PHASE,
    EVENT_VALUE_COL,
    ITEM_IDX_COL,
    ITEM_ID_COL,
    LEADERBOARD_CSV,
    PHASE_CONFIG,
    TIMESTAMP_COL,
    USER_IDX_COL,
    USER_ID_COL,
    model_artifact_path,
)
from scripts.models.common import BaseRecommender, load_feature_bundle


def load_champion_or_best_bundle() -> dict[str, Any]:
    """Load champion_phase{N}.joblib, or fall back to top validation model bundle."""
    champ_path = model_artifact_path("champion")
    if champ_path.exists():
        return joblib.load(champ_path)

    if LEADERBOARD_CSV.exists():
        lb = pd.read_csv(LEADERBOARD_CSV, dtype={"phase": str})
        sub = lb.loc[lb["phase"] == str(ACTIVE_PHASE)].sort_values(
            "val_ndcg_at_10", ascending=False
        )
        for _, row in sub.iterrows():
            cand = model_artifact_path(str(row["slug"]))
            if cand.exists():
                return joblib.load(cand)

    for fallback_slug in ("hybrid_xgboost_ltr", "hybrid_rank_fusion", "cf_implicit_als", "pop_global"):
        cand = model_artifact_path(fallback_slug)
        if cand.exists():
            return joblib.load(cand)

    raise FileNotFoundError(
        f"No trained model artifact found for Phase {ACTIVE_PHASE}. Train models first."
    )


def format_price(price_val: Any) -> str:
    """Format unit price with the active phase currency code."""
    cur = str(PHASE_CONFIG["currency_label"])
    try:
        val = float(price_val)
        if np.isfinite(val) and val > 0:
            return f"{cur} {val:.2f}"
    except (TypeError, ValueError):
        pass
    return f"{cur} N/A"


def truncate_clean(text: Any, max_len: int = 44) -> str:
    """Clean and clip long product titles for compact tables and report cards."""
    s = str(text or "").strip()
    if len(s) <= max_len:
        return s
    return s[: max_len - 3].rstrip() + "..."


def pick_showcase_user_idx(history_df: pd.DataFrame, users_df: pd.DataFrame) -> int:
    """Select a representative warm shopper (5 to 14 prior events) for deterministic demos."""
    vc = history_df[USER_IDX_COL].value_counts()
    warm = vc.loc[(vc >= 5) & (vc <= 14)]
    if not warm.empty:
        return int(sorted(warm.index.tolist())[0])
    if not vc.empty:
        return int(vc.index[0])
    return int(users_df[USER_IDX_COL].iloc[0])


def explain_recommendation_driver(
    item_row: pd.Series,
    history_item_indices: list[int],
    items_df_indexed: pd.DataFrame,
    item_svd_embeddings: np.ndarray,
    is_repeat: bool = False,
) -> str:
    """Produce a plain-English attribution label without raw variable names or emojis."""
    if is_repeat:
        return "Repeat staple from shopper purchase history"

    cand_idx = int(item_row[ITEM_IDX_COL])
    if bool(item_row.get("is_cold_catalog_item", False)):
        return "Cold catalog discovery matched via text & price profile"

    if not history_item_indices:
        return "Trending popular item in target catalog segment"

    hist_vecs = item_svd_embeddings[history_item_indices]
    cand_vec = item_svd_embeddings[cand_idx]
    max_cos = float(np.max(hist_vecs @ cand_vec)) if len(hist_vecs) > 0 else 0.0

    hist_cats = set(items_df_indexed.loc[history_item_indices, "category"].astype(str).tolist())
    hist_brands = set(items_df_indexed.loc[history_item_indices, "brand_or_store"].astype(str).tolist())

    same_brand = (
        str(item_row["brand_or_store"]) in hist_brands
        and str(item_row["brand_or_store"]) not in {"UK Specialty Giftware", "Unknown Brand", "Independent Brand"}
    )
    same_cat = str(item_row["category"]) in hist_cats

    if same_brand and max_cos >= 0.45:
        return "Preferred brand & close semantic attribute match"
    if max_cos >= 0.58:
        return "High product content similarity + collaborative overlap"
    if same_cat:
        return "Collaborative co-purchase signal in favored category"
    return "Cross-category collaborative affinity & recency trend"


def get_user_recent_history(
    user_idx: int,
    history_df: pd.DataFrame,
    items_indexed: pd.DataFrame,
    limit: int = 6,
) -> list[dict[str, Any]]:
    """Return a shopper's most recent historical items with clean titles and timestamps."""
    sub = (
        history_df.loc[history_df[USER_IDX_COL] == int(user_idx)]
        .sort_values(TIMESTAMP_COL, ascending=False)
        .head(limit)
    )
    out: list[dict[str, Any]] = []
    for _, r in sub.iterrows():
        i_idx = int(r[ITEM_IDX_COL])
        meta = items_indexed.loc[i_idx]
        out.append(
            {
                "item_idx": i_idx,
                "item_id": str(meta[ITEM_ID_COL]),
                "title": str(meta["title"]),
                "category": str(meta["category"]),
                "brand_or_store": str(meta["brand_or_store"]),
                "price_display": format_price(meta["unit_price"]),
                "event_date": pd.Timestamp(r[TIMESTAMP_COL]).strftime("%Y-%m-%d"),
                "event_value": round(float(r[EVENT_VALUE_COL]), 2),
            }
        )
    return out


def rank_custom_slate(
    estimator: BaseRecommender,
    seed_items: list[tuple[int, float]],
    exclude_indices: set[int],
    items_indexed: pd.DataFrame,
    feature_bundle: dict[str, Any],
    top_k: int = 10,
    query_text: str | None = None,
    max_price: float | None = None,
) -> list[dict[str, Any]]:
    """Score and format Top-K catalog items for any user history, live cart, or cold query."""
    scores = estimator.score_custom_session(
        seed_items=seed_items,
        feature_bundle=feature_bundle,
        items_df=items_indexed.reset_index(drop=True),
        query_text=query_text,
        max_price=max_price,
    ).copy()

    for ex_idx in exclude_indices:
        if 0 <= ex_idx < len(scores):
            scores[ex_idx] = -1e9

    k_eff = min(top_k, len(scores))
    top_idx = np.argpartition(-scores, k_eff - 1)[:k_eff]
    top_idx = top_idx[np.argsort(-scores[top_idx])]

    seed_only_indices = [idx for idx, _ in seed_items if 0 <= idx < len(scores)]
    svd_emb = feature_bundle["item_svd_embeddings"]

    recs: list[dict[str, Any]] = []
    for rank_pos, i_raw in enumerate(top_idx, start=1):
        i_idx = int(i_raw)
        meta = items_indexed.loc[i_idx]
        is_rep = i_idx in set(seed_only_indices)
        reason = explain_recommendation_driver(
            meta,
            seed_only_indices,
            items_indexed,
            svd_emb,
            is_repeat=is_rep,
        )
        recs.append(
            {
                "rank": rank_pos,
                "item_idx": i_idx,
                "item_id": str(meta[ITEM_ID_COL]),
                "title": str(meta["title"]),
                "category": str(meta["category"]),
                "brand_or_store": str(meta["brand_or_store"]),
                "unit_price": float(meta["unit_price"]) if pd.notna(meta["unit_price"]) else None,
                "price_display": format_price(meta["unit_price"]),
                "is_cold_catalog_item": bool(meta["is_cold_catalog_item"]),
                "score": round(float(scores[i_idx]), 4),
                "reason": reason,
            }
        )
    return recs

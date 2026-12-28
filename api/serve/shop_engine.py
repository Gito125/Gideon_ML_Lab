"""Shared ShopML (03_ShopML Phases 1, 2 & 3) live cart recommendation engine.

Used by both api/serve (live local FastAPI via shop_worker.py) and
api/export/export_shop.py (saved examples.json).
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SHOP_ROOT = REPO_ROOT / "03_ShopML"

DATASET_TO_PHASE = {
    "retail": "1",
    "beauty": "2",
    "appliances": "3",
}


def _ensure_shop_on_path() -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
    for p in (str(SHOP_ROOT), str(SHOP_ROOT / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)


def clean_title(raw: Any, max_len: int = 72) -> str:
    text = " ".join(str(raw or "").strip().split())
    if not text:
        return "Unnamed product"
    if text.isupper():
        text = text.title()
    if len(text) > max_len:
        return text[: max_len - 1].rstrip() + "…"
    return text


def clean_price(raw: Any) -> float | None:
    try:
        v = float(raw)
        if math.isfinite(v) and v > 0:
            return round(v, 2)
    except (TypeError, ValueError):
        pass
    return None


class ShopEngine:
    """Lazy-loaded ShopML cart recommender for Online retail, Beauty, and Appliances."""

    def __init__(self) -> None:
        _ensure_shop_on_path()
        self._loaded: dict[str, dict[str, Any]] = {}

    def _get_bundle(self, dataset: str) -> dict[str, Any]:
        if dataset not in DATASET_TO_PHASE:
            raise ValueError("dataset must be 'retail', 'beauty', or 'appliances'.")
        if dataset not in self._loaded:
            phase = DATASET_TO_PHASE[dataset]
            art = joblib.load(SHOP_ROOT / f"models/champion_phase{phase}.joblib")
            feat_bundle = joblib.load(SHOP_ROOT / f"data/processed/feature_bundle_phase{phase}.joblib")
            items_df = pd.read_parquet(SHOP_ROOT / f"data/processed/items_clean_phase{phase}.parquet")
            self._loaded[dataset] = {
                "artifact": art,
                "estimator": art["estimator"],
                "feature_bundle": feat_bundle,
                "items_df": items_df,
                "n_items": len(items_df),
            }
        return self._loaded[dataset]

    def loaded_datasets(self) -> list[str]:
        return sorted(self._loaded.keys())

    def recommend(
        self,
        dataset: str,
        item_indices: list[int],
        k: int = 8,
    ) -> dict[str, Any]:
        if k < 1 or k > 20:
            raise ValueError("k must be between 1 and 20.")
        if not item_indices:
            raise ValueError("Cart must contain at least one item.")
        if len(item_indices) > 20:
            raise ValueError("Cart may contain at most 20 items.")

        bundle = self._get_bundle(dataset)
        n_items = bundle["n_items"]
        unique_cart: list[int] = []
        seen_set: set[int] = set()
        for raw_idx in item_indices:
            idx = int(raw_idx)
            if idx < 0 or idx >= n_items:
                raise ValueError(f"Item index {idx} out of range [0, {n_items - 1}].")
            if idx not in seen_set:
                seen_set.add(idx)
                unique_cart.append(idx)

        est = bundle["estimator"]
        items_df: pd.DataFrame = bundle["items_df"]
        seed_items = [(idx, 1.0) for idx in unique_cart]
        scores = np.asarray(
            est.score_custom_session(
                seed_items,
                bundle["feature_bundle"],
                items_df,
                query_text=None,
                max_price=None,
            ),
            dtype=np.float64,
        )
        # Mask items already in the cart
        for idx in unique_cart:
            scores[idx] = -np.inf

        top_k = np.argsort(scores)[::-1][:k]
        recs: list[dict[str, Any]] = []
        for rank, idx in enumerate(top_k, start=1):
            row = items_df.iloc[int(idx)]
            recs.append(
                {
                    "rank": rank,
                    "item_idx": int(idx),
                    "title": clean_title(row["title"]),
                    "category": str(row["category"]) if pd.notna(row["category"]) else "General",
                    "price": clean_price(row["unit_price"]),
                    "score": round(float(scores[int(idx)]), 4),
                }
            )

        return {
            "dataset": dataset,
            "model_name": str(bundle["artifact"]["display_name"]),
            "cart_indices": unique_cart,
            "recommendations": recs,
        }

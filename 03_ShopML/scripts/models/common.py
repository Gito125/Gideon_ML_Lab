# ==============================================================================
# FILE: scripts/models/common.py
# PURPOSE: Pickle-safe recommender classes (Popularity, Content, Collaborative
#          Filtering, and Two-Stage XGBoost Hybrid LTR), vectorized Top-K
#          candidate evaluation, artifact persistence, and master leaderboard I/O
# ==============================================================================

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, cast

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import implicit
import joblib
import numpy as np
import pandas as pd
import threadpoolctl
import xgboost as xgb
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

from scripts.config import (
    ACTIVE_PHASE,
    CANDIDATE_POOL_SIZE,
    EVENT_VALUE_COL,
    FEATURE_BUNDLE_JOBLIB,
    ITEM_IDX_COL,
    K_VALUES,
    LEADERBOARD_CSV,
    PHASE_CONFIG,
    PRIMARY_K,
    RANDOM_SEED,
    TIMESTAMP_COL,
    USER_IDX_COL,
    ensure_project_dirs,
    model_artifact_path,
)
from scripts.evaluation.beyond_accuracy import compute_beyond_accuracy_metrics
from scripts.evaluation.metrics import compute_ranking_metrics_at_ks
from scripts.evaluation.splits import (
    GroundTruthWindow,
    TemporalRecSplit,
    split_train_for_ltr,
)
from scripts.feature_engineering import (
    compute_item_historical_features,
    compute_user_historical_features,
)


# ------------------------------------------------------------------------------
# 1. SPARSE MATRIX & NORMALIZATION UTILITIES
# ------------------------------------------------------------------------------
def _as_csr(mat: Any) -> sparse.csr_matrix:
    """Narrow SciPy sparse matrix conversions cleanly for static type checkers."""
    return cast(sparse.csr_matrix, mat.tocsr())


def _item_prices_array(items_df: pd.DataFrame) -> np.ndarray:
    """Return a clean float64 array of item unit prices with missing values set to 0.0."""
    return pd.Series(pd.to_numeric(items_df["unit_price"], errors="coerce")).fillna(0.0).to_numpy(
        dtype=np.float64
    )


def build_user_item_csr(
    history_df: pd.DataFrame,
    n_users: int,
    n_items: int,
    weight_mode: str = "confidence",
    cutoff_utc: pd.Timestamp | None = None,
    half_life_days: float | None = None,
) -> sparse.csr_matrix:
    """Build an (n_users, n_items) float32 CSR interaction matrix strictly from history_df."""
    if len(history_df) == 0:
        return sparse.csr_matrix((n_users, n_items), dtype=np.float32)

    u = history_df[USER_IDX_COL].to_numpy(dtype=np.int32)
    i = history_df[ITEM_IDX_COL].to_numpy(dtype=np.int32)

    if weight_mode == "binary":
        w = np.ones(len(history_df), dtype=np.float32)
    else:
        w = np.clip(history_df[EVENT_VALUE_COL].to_numpy(dtype=np.float32), 0.2, 12.0)

    if cutoff_utc is not None and half_life_days is not None and half_life_days > 0:
        days_ago = (
            (cutoff_utc - history_df[TIMESTAMP_COL]).dt.total_seconds().to_numpy(dtype=np.float64)
            / 86400.0
        )
        decay = np.exp(-np.log(2.0) * np.clip(days_ago, 0.0, 3650.0) / float(half_life_days))
        w = (w * decay).astype(np.float32)

    mat = _as_csr(sparse.coo_matrix((w, (u, i)), shape=(n_users, n_items), dtype=np.float32))
    if weight_mode == "binary":
        mat.data[:] = 1.0
    else:
        mat.data = np.log1p(mat.data).astype(np.float32)
    return mat


def bm25_weight_user_item(
    ui_csr: sparse.csr_matrix,
    k1: float = 1.4,
    b: float = 0.75,
) -> sparse.csr_matrix:
    """Apply Okapi BM25 weighting to an (n_users, n_items) CSR matrix."""
    mat = ui_csr.tocoo(copy=True)
    if mat.nnz == 0:
        return _as_csr(mat)

    n_users, n_items = cast(tuple[int, int], mat.shape)
    doc_freq = np.bincount(mat.col, minlength=n_items).astype(np.float64)
    idf = np.log((float(n_users) - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0)

    row_sums = np.asarray(ui_csr.sum(axis=1)).ravel().astype(np.float64)
    nonzero_rows = row_sums[row_sums > 0]
    avg_len = float(np.mean(nonzero_rows)) if nonzero_rows.size > 0 else 1.0
    len_norm = (1.0 - b) + b * (row_sums / max(1e-6, avg_len))

    tf = mat.data.astype(np.float64)
    denom = tf + k1 * len_norm[mat.row]
    bm25_vals = (tf * (k1 + 1.0) / np.maximum(1e-8, denom)) * idf[mat.col]
    mat.data = bm25_vals.astype(np.float32)
    return _as_csr(mat)


def prune_sparse_topk_per_row(mat: sparse.csr_matrix, top_k: int = 80, zero_diag: bool = True) -> sparse.csr_matrix:
    """Retain only Top-K largest entries per row of a CSR similarity matrix."""
    mat = _as_csr(mat.copy())
    shape_2d = cast(tuple[int, int], mat.shape)
    if zero_diag and shape_2d[0] == shape_2d[1]:
        mat.setdiag(0.0)
        mat.eliminate_zeros()

    n_rows = shape_2d[0]
    rows_list: list[np.ndarray] = []
    cols_list: list[np.ndarray] = []
    vals_list: list[np.ndarray] = []

    indptr = mat.indptr
    indices = mat.indices
    data = mat.data

    for r in range(n_rows):
        start, end = indptr[r], indptr[r + 1]
        length = end - start
        if length <= 0:
            continue
        r_cols = indices[start:end]
        r_vals = data[start:end]
        if length > top_k:
            keep = np.argpartition(-r_vals, top_k - 1)[:top_k]
            r_cols = r_cols[keep]
            r_vals = r_vals[keep]
        rows_list.append(np.full(len(r_cols), r, dtype=np.int32))
        cols_list.append(r_cols.astype(np.int32))
        vals_list.append(r_vals.astype(np.float32))

    if not rows_list:
        return sparse.csr_matrix(shape_2d, dtype=np.float32)

    all_r = np.concatenate(rows_list)
    all_c = np.concatenate(cols_list)
    all_v = np.concatenate(vals_list)
    return _as_csr(sparse.coo_matrix((all_v, (all_r, all_c)), shape=shape_2d, dtype=np.float32))


def rowwise_zscore(scores: np.ndarray) -> np.ndarray:
    """Standardize a 2D (B, N) score matrix row-by-row cleanly."""
    finite = np.where(np.isfinite(scores), scores, 0.0)
    mu = np.mean(finite, axis=1, keepdims=True)
    sd = np.std(finite, axis=1, keepdims=True)
    return ((finite - mu) / np.where(sd > 1e-6, sd, 1.0)).astype(np.float32)


# ------------------------------------------------------------------------------
# 2. BASE RECOMMENDER INTERFACE
# ------------------------------------------------------------------------------
class BaseRecommender:
    """Pickle-safe base interface for all 03_ShopML recommender estimators."""

    slug: str = "base"
    display_name: str = "Base Recommender"
    family: str = "baseline"

    def __init__(self) -> None:
        self.n_users_: int = 0
        self.n_items_: int = 0
        self.fallback_scores_: np.ndarray = np.zeros(0, dtype=np.float32)

    def fit(
        self,
        history_df: pd.DataFrame,
        items_df: pd.DataFrame,
        users_df: pd.DataFrame,
        feature_bundle: dict[str, Any],
        cutoff_utc: pd.Timestamp,
    ) -> BaseRecommender:
        raise NotImplementedError

    def score_all_items_batch(self, user_indices: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def score_custom_session(
        self,
        seed_items: list[tuple[int, float]],
        feature_bundle: dict[str, Any],
        items_df: pd.DataFrame,
        query_text: str | None = None,
        max_price: float | None = None,
    ) -> np.ndarray:
        """Score all catalog items for an arbitrary live shopping cart or cold-start query."""
        scores = self.fallback_scores_.copy()
        if max_price is not None and max_price > 0:
            prices = _item_prices_array(items_df)
            over_mask = (prices > max_price) & (prices > 0)
            scores[over_mask] -= 1e4
        return scores

    def recommend_for_users(
        self,
        user_indices: np.ndarray,
        user_seen_items: dict[int, set[int]] | None = None,
        k: int = 20,
        exclude_seen: bool = True,
        batch_size: int = 384,
    ) -> np.ndarray:
        """Generate Top-K item_idx rankings for user_indices in memory-safe batches."""
        n_eval = len(user_indices)
        k_eff = min(k, self.n_items_)
        out = np.zeros((n_eval, k_eff), dtype=np.int32)
        if n_eval == 0 or k_eff == 0:
            return out

        for start in range(0, n_eval, batch_size):
            end = min(n_eval, start + batch_size)
            u_batch = user_indices[start:end]
            scores = self.score_all_items_batch(u_batch).astype(np.float32, copy=True)

            if exclude_seen and user_seen_items is not None:
                for r_idx, u_raw in enumerate(u_batch):
                    seen = user_seen_items.get(int(u_raw))
                    if seen:
                        seen_arr = np.fromiter(seen, dtype=np.int32, count=len(seen))
                        seen_arr = seen_arr[(seen_arr >= 0) & (seen_arr < self.n_items_)]
                        scores[r_idx, seen_arr] = -1e9

            if k_eff < self.n_items_:
                part_idx = np.argpartition(-scores, k_eff - 1, axis=1)[:, :k_eff]
                row_idx = np.arange(len(u_batch))[:, None]
                part_scores = scores[row_idx, part_idx]
                order = np.argsort(-part_scores, axis=1)
                out[start:end] = part_idx[row_idx, order]
            else:
                out[start:end] = np.argsort(-scores, axis=1)[:, :k_eff]

        return out

    def recommend_single_user_with_scores(
        self,
        u_idx: int,
        seen_set: set[int] | None = None,
        k: int = 10,
        exclude_seen: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (top_k_item_indices, top_k_scores) strictly ordered by relevance."""
        u_arr = np.array([int(u_idx)], dtype=np.int32)
        scores = self.score_all_items_batch(u_arr).ravel().astype(np.float32, copy=True)
        if exclude_seen and seen_set:
            s_arr = np.fromiter(seen_set, dtype=np.int32, count=len(seen_set))
            s_arr = s_arr[(s_arr >= 0) & (s_arr < self.n_items_)]
            scores[s_arr] = -1e9
        k_eff = min(k, self.n_items_)
        part = np.argpartition(-scores, k_eff - 1)[:k_eff]
        order = part[np.argsort(-scores[part])]
        return order.astype(np.int32), scores[order].astype(np.float32)


# ------------------------------------------------------------------------------
# 3. POPULARITY & HEURISTIC BASELINES
# ------------------------------------------------------------------------------
class GlobalPopularityRecommender(BaseRecommender):
    slug = "pop_global"
    display_name = "Global Popularity"
    family = "popularity"

    def fit(
        self,
        history_df: pd.DataFrame,
        items_df: pd.DataFrame,
        users_df: pd.DataFrame,
        feature_bundle: dict[str, Any],
        cutoff_utc: pd.Timestamp,
    ) -> GlobalPopularityRecommender:
        self.n_users_ = len(users_df)
        self.n_items_ = len(items_df)
        scores = np.zeros(self.n_items_, dtype=np.float32)
        if len(history_df) > 0:
            grp = history_df.groupby(ITEM_IDX_COL, sort=False)
            uu = grp[USER_IDX_COL].nunique()
            ev = grp[USER_IDX_COL].count()
            idx = uu.index.to_numpy(dtype=np.int32)
            scores[idx] = (uu.to_numpy(dtype=np.float32) + 0.35 * np.log1p(ev.to_numpy(dtype=np.float32)))
        # Tiny deterministic tie-breaker
        scores += np.linspace(1e-6, 0.0, self.n_items_, dtype=np.float32)
        self.item_scores_ = scores
        self.fallback_scores_ = scores.copy()
        return self

    def score_all_items_batch(self, user_indices: np.ndarray) -> np.ndarray:
        return np.broadcast_to(self.item_scores_[None, :], (len(user_indices), self.n_items_)).copy()


class TrendingPopularityRecommender(BaseRecommender):
    slug = "pop_trending"
    display_name = "Time-Decayed Trending"
    family = "popularity"

    def __init__(self, half_life_days: float = 45.0) -> None:
        super().__init__()
        self.half_life_days = float(half_life_days)

    def fit(
        self,
        history_df: pd.DataFrame,
        items_df: pd.DataFrame,
        users_df: pd.DataFrame,
        feature_bundle: dict[str, Any],
        cutoff_utc: pd.Timestamp,
    ) -> TrendingPopularityRecommender:
        self.n_users_ = len(users_df)
        self.n_items_ = len(items_df)
        scores = np.zeros(self.n_items_, dtype=np.float32)
        if len(history_df) > 0:
            days_ago = (
                (cutoff_utc - history_df[TIMESTAMP_COL]).dt.total_seconds().to_numpy(dtype=np.float64)
                / 86400.0
            )
            decay = np.exp(-np.log(2.0) * np.clip(days_ago, 0.0, 3650.0) / self.half_life_days)
            val_w = np.clip(history_df[EVENT_VALUE_COL].to_numpy(dtype=np.float64), 0.25, 8.0)
            w = (decay * np.log1p(val_w)).astype(np.float32)
            i_arr = history_df[ITEM_IDX_COL].to_numpy(dtype=np.int32)
            np.add.at(scores, i_arr, w)
        scores += np.linspace(1e-6, 0.0, self.n_items_, dtype=np.float32)
        self.item_scores_ = scores
        self.fallback_scores_ = scores.copy()
        return self

    def score_all_items_batch(self, user_indices: np.ndarray) -> np.ndarray:
        return np.broadcast_to(self.item_scores_[None, :], (len(user_indices), self.n_items_)).copy()


class SegmentPricePopularityRecommender(BaseRecommender):
    slug = "pop_price_segment"
    display_name = "Price & Category Segment Pop"
    family = "popularity"

    def __init__(self, price_penalty: float = 0.65, category_boost: float = 0.80) -> None:
        super().__init__()
        self.price_penalty = float(price_penalty)
        self.category_boost = float(category_boost)

    def fit(
        self,
        history_df: pd.DataFrame,
        items_df: pd.DataFrame,
        users_df: pd.DataFrame,
        feature_bundle: dict[str, Any],
        cutoff_utc: pd.Timestamp,
    ) -> SegmentPricePopularityRecommender:
        self.n_users_ = len(users_df)
        self.n_items_ = len(items_df)
        item_feat = compute_item_historical_features(items_df, history_df, cutoff_utc)
        user_feat, _ = compute_user_historical_features(
            users_df,
            items_df,
            history_df,
            item_feat,
            feature_bundle["item_svd_embeddings"],
            cutoff_utc,
        )
        base_pop = np.log1p(item_feat["item_unique_users"].to_numpy(dtype=np.float32)) + (
            1.2 * item_feat["item_trending_ratio"].to_numpy(dtype=np.float32)
        )
        self.base_pop_ = base_pop.astype(np.float32)
        self.fallback_scores_ = base_pop.copy()
        self.item_lp_ = item_feat["item_log_price"].to_numpy(dtype=np.float32)
        self.user_lp_ = user_feat["user_mean_log_price"].to_numpy(dtype=np.float32)

        ordered_items = items_df.sort_values(ITEM_IDX_COL).reset_index(drop=True)
        cats, cat_inv = np.unique(ordered_items["category"].astype(str).to_numpy(), return_inverse=True)
        self.n_cats_ = len(cats)
        self.item_cat_idx_ = cat_inv.astype(np.int32)

        user_cat_pref = np.zeros((self.n_users_, self.n_cats_), dtype=np.float32)
        if len(history_df) > 0:
            u_arr = history_df[USER_IDX_COL].to_numpy(dtype=np.int32)
            c_arr = self.item_cat_idx_[history_df[ITEM_IDX_COL].to_numpy(dtype=np.int32)]
            np.add.at(user_cat_pref, (u_arr, c_arr), 1.0)
            row_sums = user_cat_pref.sum(axis=1, keepdims=True)
            nz = row_sums.squeeze(-1) > 0
            user_cat_pref[nz] /= row_sums[nz]
        self.user_cat_pref_ = user_cat_pref
        return self

    def score_all_items_batch(self, user_indices: np.ndarray) -> np.ndarray:
        u_lp = self.user_lp_[user_indices][:, None]
        price_diff = np.abs(self.item_lp_[None, :] - u_lp)
        cat_match = self.user_cat_pref_[user_indices][:, self.item_cat_idx_]
        return (
            self.base_pop_[None, :]
            + self.category_boost * cat_match
            - self.price_penalty * price_diff
        ).astype(np.float32)


class CoPurchaseBasketRecommender(BaseRecommender):
    slug = "pop_copurchase"
    display_name = "Basket & Session Co-Purchase"
    family = "popularity"

    def __init__(self, top_neighbors: int = 80, shrinkage: float = 10.0) -> None:
        super().__init__()
        self.top_neighbors = int(top_neighbors)
        self.shrinkage = float(shrinkage)

    def fit(
        self,
        history_df: pd.DataFrame,
        items_df: pd.DataFrame,
        users_df: pd.DataFrame,
        feature_bundle: dict[str, Any],
        cutoff_utc: pd.Timestamp,
    ) -> CoPurchaseBasketRecommender:
        self.n_users_ = len(users_df)
        self.n_items_ = len(items_df)

        trend = TrendingPopularityRecommender(half_life_days=60.0).fit(
            history_df, items_df, users_df, feature_bundle, cutoff_utc
        )
        t_scores = trend.item_scores_
        max_t = max(1e-6, float(np.max(t_scores)))
        self.fallback_scores_ = (t_scores / max_t).astype(np.float32)

        self.ui_hist_ = build_user_item_csr(
            history_df,
            self.n_users_,
            self.n_items_,
            weight_mode="confidence",
            cutoff_utc=cutoff_utc,
            half_life_days=120.0,
        )

        # Build basket/session incidence matrix (session_or_basket_id in Phase 1; user-quarter in Phase 2)
        if len(history_df) > 0:
            if PHASE_CONFIG["interaction_kind"] == "implicit_purchase":
                sess_codes, _ = pd.factorize(history_df["session_or_basket_id"])
            else:
                ym = history_df[TIMESTAMP_COL].dt.strftime("%Y-%m")
                sess_key = history_df[USER_IDX_COL].astype(str) + "_" + ym
                sess_codes, _ = pd.factorize(sess_key)

            i_arr = history_df[ITEM_IDX_COL].to_numpy(dtype=np.int32)
            n_sess = int(sess_codes.max()) + 1 if len(sess_codes) > 0 else 1
            bi = sparse.coo_matrix(
                (np.ones(len(history_df), dtype=np.float32), (sess_codes.astype(np.int32), i_arr)),
                shape=(n_sess, self.n_items_),
                dtype=np.float32,
            ).tocsr()
            bi.data[:] = 1.0

            item_freq = np.asarray(bi.sum(axis=0)).ravel().astype(np.float32)
            co_mat = (bi.T @ bi).tocoo()
            denom = np.sqrt(
                np.maximum(1.0, item_freq[co_mat.row]) * np.maximum(1.0, item_freq[co_mat.col])
            ) + self.shrinkage
            co_mat.data = (co_mat.data / denom).astype(np.float32)
            self.co_sim_ = prune_sparse_topk_per_row(
                co_mat.tocsr(), top_k=self.top_neighbors, zero_diag=False
            )
        else:
            self.co_sim_ = sparse.csr_matrix((self.n_items_, self.n_items_), dtype=np.float32)
        return self

    def score_all_items_batch(self, user_indices: np.ndarray) -> np.ndarray:
        u_sub = self.ui_hist_[user_indices]
        co_scores = (u_sub @ self.co_sim_).toarray().astype(np.float32)
        return co_scores + 1e-3 * self.fallback_scores_[None, :]

    def score_custom_session(
        self,
        seed_items: list[tuple[int, float]],
        feature_bundle: dict[str, Any],
        items_df: pd.DataFrame,
        query_text: str | None = None,
        max_price: float | None = None,
    ) -> np.ndarray:
        scores = 1e-3 * self.fallback_scores_.copy()
        if seed_items:
            vec = np.zeros((1, self.n_items_), dtype=np.float32)
            for idx, w in seed_items:
                if 0 <= idx < self.n_items_:
                    vec[0, idx] += float(w)
            scores += np.asarray(cast(Any, sparse.csr_matrix(vec) @ self.co_sim_).toarray()).ravel()
        if max_price is not None and max_price > 0:
            prices = _item_prices_array(items_df)
            scores[(prices > max_price) & (prices > 0)] -= 1e4
        return scores


# ------------------------------------------------------------------------------
# 4. CONTENT-BASED RECOMMENDERS
# ------------------------------------------------------------------------------
class TfidfItemKnnContentRecommender(BaseRecommender):
    slug = "content_tfidf_knn"
    display_name = "TF-IDF Cosine Item-kNN"
    family = "content_based"

    def __init__(self, top_neighbors: int = 60) -> None:
        super().__init__()
        self.top_neighbors = int(top_neighbors)

    def fit(
        self,
        history_df: pd.DataFrame,
        items_df: pd.DataFrame,
        users_df: pd.DataFrame,
        feature_bundle: dict[str, Any],
        cutoff_utc: pd.Timestamp,
    ) -> TfidfItemKnnContentRecommender:
        self.n_users_ = len(users_df)
        self.n_items_ = len(items_df)
        tfidf_mat: sparse.csr_matrix = feature_bundle["tfidf_matrix"]

        trend = TrendingPopularityRecommender(half_life_days=60.0).fit(
            history_df, items_df, users_df, feature_bundle, cutoff_utc
        )
        t_scores = trend.item_scores_
        self.fallback_scores_ = (t_scores / max(1e-6, float(np.max(t_scores)))).astype(np.float32)

        self.ui_hist_ = build_user_item_csr(
            history_df,
            self.n_users_,
            self.n_items_,
            weight_mode="confidence",
            cutoff_utc=cutoff_utc,
            half_life_days=150.0,
        )

        # Build sparse Top-K cosine similarity in item blocks to keep memory low
        block = 1024
        sim_blocks: list[sparse.csr_matrix] = []
        for start in range(0, self.n_items_, block):
            end = min(self.n_items_, start + block)
            sub_sim = (tfidf_mat[start:end] @ tfidf_mat.T).tocsr()
            # Zero out self-diagonal entries inside this block
            sub_coo = sub_sim.tocoo()
            keep_diag = (sub_coo.row + start) != sub_coo.col
            sub_clean = _as_csr(
                sparse.coo_matrix(
                    (sub_coo.data[keep_diag], (sub_coo.row[keep_diag], sub_coo.col[keep_diag])),
                    shape=sub_sim.shape,
                    dtype=np.float32,
                )
            )
            sim_blocks.append(prune_sparse_topk_per_row(sub_clean, top_k=self.top_neighbors, zero_diag=False))
        self.content_sim_ = sparse.vstack(sim_blocks, format="csr")
        return self

    def score_all_items_batch(self, user_indices: np.ndarray) -> np.ndarray:
        u_sub = self.ui_hist_[user_indices]
        c_scores = (u_sub @ self.content_sim_).toarray().astype(np.float32)
        return c_scores + 1e-3 * self.fallback_scores_[None, :]

    def score_custom_session(
        self,
        seed_items: list[tuple[int, float]],
        feature_bundle: dict[str, Any],
        items_df: pd.DataFrame,
        query_text: str | None = None,
        max_price: float | None = None,
    ) -> np.ndarray:
        scores = 1e-3 * self.fallback_scores_.copy()
        if seed_items:
            vec = np.zeros((1, self.n_items_), dtype=np.float32)
            for idx, w in seed_items:
                if 0 <= idx < self.n_items_:
                    vec[0, idx] += float(w)
            scores += np.asarray(cast(Any, sparse.csr_matrix(vec) @ self.content_sim_).toarray()).ravel()
        if query_text and query_text.strip():
            q_tfidf = feature_bundle["vectorizer"].transform([query_text.strip()])
            q_sim = np.asarray(cast(Any, q_tfidf @ feature_bundle["tfidf_matrix"].T).toarray()).ravel()
            scores += 1.5 * q_sim.astype(np.float32)
        if max_price is not None and max_price > 0:
            prices = _item_prices_array(items_df)
            scores[(prices > max_price) & (prices > 0)] -= 1e4
        return scores


class SvdMetadataProfileContentRecommender(BaseRecommender):
    slug = "content_svd_profile"
    display_name = "SVD & Metadata User-Profile"
    family = "content_based"

    def __init__(self, price_weight: float = 0.12, pop_prior_weight: float = 0.08) -> None:
        super().__init__()
        self.price_weight = float(price_weight)
        self.pop_prior_weight = float(pop_prior_weight)

    def fit(
        self,
        history_df: pd.DataFrame,
        items_df: pd.DataFrame,
        users_df: pd.DataFrame,
        feature_bundle: dict[str, Any],
        cutoff_utc: pd.Timestamp,
    ) -> SvdMetadataProfileContentRecommender:
        self.n_users_ = len(users_df)
        self.n_items_ = len(items_df)
        self.item_svd_ = feature_bundle["item_svd_embeddings"].astype(np.float32)

        item_feat = compute_item_historical_features(items_df, history_df, cutoff_utc)
        user_feat, user_svd = compute_user_historical_features(
            users_df,
            items_df,
            history_df,
            item_feat,
            self.item_svd_,
            cutoff_utc,
        )
        self.user_svd_ = user_svd.astype(np.float32)
        self.item_lp_ = item_feat["item_log_price"].to_numpy(dtype=np.float32)
        self.user_lp_ = user_feat["user_mean_log_price"].to_numpy(dtype=np.float32)

        pop_raw = item_feat["item_log_popularity"].to_numpy(dtype=np.float32)
        max_pop = max(1e-6, float(np.max(pop_raw)))
        self.pop_norm_ = (pop_raw / max_pop).astype(np.float32)
        self.fallback_scores_ = self.pop_norm_.copy()

        ordered_items = items_df.sort_values(ITEM_IDX_COL).reset_index(drop=True)
        brands, b_inv = np.unique(
            ordered_items["brand_or_store"].astype(str).to_numpy(), return_inverse=True
        )
        self.item_brand_idx_ = b_inv.astype(np.int32)
        self.n_brands_ = len(brands)

        # Sparse user-brand affinity for brand/store matching
        if len(history_df) > 0 and self.n_brands_ > 1:
            u_arr = history_df[USER_IDX_COL].to_numpy(dtype=np.int32)
            b_arr = self.item_brand_idx_[history_df[ITEM_IDX_COL].to_numpy(dtype=np.int32)]
            ub = sparse.coo_matrix(
                (np.ones(len(history_df), dtype=np.float32), (u_arr, b_arr)),
                shape=(self.n_users_, self.n_brands_),
                dtype=np.float32,
            ).tocsr()
            self.user_brand_csr_: sparse.csr_matrix | None = _as_csr(normalize(ub, norm="l1", axis=1))
        else:
            self.user_brand_csr_ = None
        return self

    def score_all_items_batch(self, user_indices: np.ndarray) -> np.ndarray:
        cos_scores = self.user_svd_[user_indices] @ self.item_svd_.T
        price_diff = np.abs(self.item_lp_[None, :] - self.user_lp_[user_indices][:, None])
        scores = (
            cos_scores
            + self.pop_prior_weight * self.pop_norm_[None, :]
            - self.price_weight * price_diff
        )
        if self.user_brand_csr_ is not None:
            ub_dense = cast(Any, self.user_brand_csr_[user_indices]).toarray()
            scores += 0.18 * ub_dense[:, self.item_brand_idx_]
        return scores.astype(np.float32)

    def score_custom_session(
        self,
        seed_items: list[tuple[int, float]],
        feature_bundle: dict[str, Any],
        items_df: pd.DataFrame,
        query_text: str | None = None,
        max_price: float | None = None,
    ) -> np.ndarray:
        prof = np.zeros(self.item_svd_.shape[1], dtype=np.float32)
        for idx, w in seed_items:
            if 0 <= idx < self.n_items_:
                prof += float(w) * self.item_svd_[idx]
        if query_text and query_text.strip():
            q_tfidf = feature_bundle["vectorizer"].transform([query_text.strip()])
            q_svd = feature_bundle["svd_model"].transform(q_tfidf).ravel().astype(np.float32)
            prof += 1.4 * q_svd
        norm = float(np.linalg.norm(prof))
        if norm > 1e-8:
            prof /= norm
            scores = (prof @ self.item_svd_.T) + self.pop_prior_weight * self.pop_norm_
        else:
            scores = self.fallback_scores_.copy()

        if max_price is not None and max_price > 0:
            prices = _item_prices_array(items_df)
            scores[(prices > max_price) & (prices > 0)] -= 1e4
        return scores.astype(np.float32)


# ------------------------------------------------------------------------------
# 5. COLLABORATIVE FILTERING RECOMMENDERS (kNN & MATRIX FACTORIZATION)
# ------------------------------------------------------------------------------
class ItemKnnBM25CollaborativeRecommender(BaseRecommender):
    slug = "cf_item_knn_bm25"
    display_name = "BM25 Item-Item CF"
    family = "collaborative_filtering"

    def __init__(self, k1: float = 1.4, b: float = 0.75, top_neighbors: int = 100, shrinkage: float = 12.0) -> None:
        super().__init__()
        self.k1 = float(k1)
        self.b = float(b)
        self.top_neighbors = int(top_neighbors)
        self.shrinkage = float(shrinkage)

    def fit(
        self,
        history_df: pd.DataFrame,
        items_df: pd.DataFrame,
        users_df: pd.DataFrame,
        feature_bundle: dict[str, Any],
        cutoff_utc: pd.Timestamp,
    ) -> ItemKnnBM25CollaborativeRecommender:
        self.n_users_ = len(users_df)
        self.n_items_ = len(items_df)

        trend = TrendingPopularityRecommender(half_life_days=60.0).fit(
            history_df, items_df, users_df, feature_bundle, cutoff_utc
        )
        self.fallback_scores_ = (
            trend.item_scores_ / max(1e-6, float(np.max(trend.item_scores_)))
        ).astype(np.float32)

        ui_raw = build_user_item_csr(
            history_df,
            self.n_users_,
            self.n_items_,
            weight_mode="confidence",
            cutoff_utc=cutoff_utc,
            half_life_days=180.0,
        )
        self.ui_bm25_ = bm25_weight_user_item(ui_raw, k1=self.k1, b=self.b)

        col_norms = np.sqrt(np.asarray(self.ui_bm25_.power(2).sum(axis=0)).ravel()).astype(np.float32)
        raw_gram = (self.ui_bm25_.T @ self.ui_bm25_).tocoo()
        denom = (col_norms[raw_gram.row] * col_norms[raw_gram.col]) + self.shrinkage
        raw_gram.data = (raw_gram.data / np.maximum(1e-6, denom)).astype(np.float32)
        self.item_sim_ = prune_sparse_topk_per_row(
            raw_gram.tocsr(), top_k=self.top_neighbors, zero_diag=True
        )
        return self

    def score_all_items_batch(self, user_indices: np.ndarray) -> np.ndarray:
        u_sub = self.ui_bm25_[user_indices]
        cf_scores = (u_sub @ self.item_sim_).toarray().astype(np.float32)
        return cf_scores + 1e-4 * self.fallback_scores_[None, :]

    def score_custom_session(
        self,
        seed_items: list[tuple[int, float]],
        feature_bundle: dict[str, Any],
        items_df: pd.DataFrame,
        query_text: str | None = None,
        max_price: float | None = None,
    ) -> np.ndarray:
        scores = 1e-4 * self.fallback_scores_.copy()
        if seed_items:
            vec = np.zeros((1, self.n_items_), dtype=np.float32)
            for idx, w in seed_items:
                if 0 <= idx < self.n_items_:
                    vec[0, idx] += float(w)
            scores += np.asarray(cast(Any, sparse.csr_matrix(vec) @ self.item_sim_).toarray()).ravel()
        if max_price is not None and max_price > 0:
            prices = _item_prices_array(items_df)
            scores[(prices > max_price) & (prices > 0)] -= 1e4
        return scores


class UserKnnCollaborativeRecommender(BaseRecommender):
    slug = "cf_user_knn"
    display_name = "Cosine User-User CF"
    family = "collaborative_filtering"

    def __init__(self, top_neighbors: int = 80) -> None:
        super().__init__()
        self.top_neighbors = int(top_neighbors)

    def fit(
        self,
        history_df: pd.DataFrame,
        items_df: pd.DataFrame,
        users_df: pd.DataFrame,
        feature_bundle: dict[str, Any],
        cutoff_utc: pd.Timestamp,
    ) -> UserKnnCollaborativeRecommender:
        self.n_users_ = len(users_df)
        self.n_items_ = len(items_df)

        trend = TrendingPopularityRecommender(half_life_days=60.0).fit(
            history_df, items_df, users_df, feature_bundle, cutoff_utc
        )
        self.fallback_scores_ = (
            trend.item_scores_ / max(1e-6, float(np.max(trend.item_scores_)))
        ).astype(np.float32)

        ui_raw = build_user_item_csr(
            history_df,
            self.n_users_,
            self.n_items_,
            weight_mode="confidence",
            cutoff_utc=cutoff_utc,
            half_life_days=180.0,
        )
        ui_bm25 = bm25_weight_user_item(ui_raw, k1=1.2, b=0.75)
        self.ui_norm_: sparse.csr_matrix = _as_csr(normalize(ui_bm25, norm="l2", axis=1))
        return self

    def score_all_items_batch(self, user_indices: np.ndarray) -> np.ndarray:
        u_sub = self.ui_norm_[user_indices]
        u_sim = cast(Any, u_sub @ self.ui_norm_.T).toarray()
        # Zero self-similarity and keep Top-K peer shoppers per row
        for r_idx, u_raw in enumerate(user_indices):
            u_sim[r_idx, int(u_raw)] = 0.0

        if self.n_users_ > self.top_neighbors:
            part = np.argpartition(-u_sim, self.top_neighbors - 1, axis=1)[:, : self.top_neighbors]
            pruned = np.zeros_like(u_sim, dtype=np.float32)
            rows = np.arange(len(user_indices))[:, None]
            pruned[rows, part] = u_sim[rows, part]
            u_sim_sparse = sparse.csr_matrix(pruned)
        else:
            u_sim_sparse = sparse.csr_matrix(u_sim.astype(np.float32))

        scores = cast(Any, u_sim_sparse @ self.ui_norm_).toarray().astype(np.float32)
        return scores + 1e-4 * self.fallback_scores_[None, :]


class TruncatedSVDCollaborativeRecommender(BaseRecommender):
    slug = "cf_truncated_svd"
    display_name = "TruncatedSVD Latent CF"
    family = "collaborative_filtering"

    def __init__(self, n_factors: int = 64) -> None:
        super().__init__()
        self.n_factors = int(n_factors)

    def fit(
        self,
        history_df: pd.DataFrame,
        items_df: pd.DataFrame,
        users_df: pd.DataFrame,
        feature_bundle: dict[str, Any],
        cutoff_utc: pd.Timestamp,
    ) -> TruncatedSVDCollaborativeRecommender:
        self.n_users_ = len(users_df)
        self.n_items_ = len(items_df)

        trend = TrendingPopularityRecommender(half_life_days=60.0).fit(
            history_df, items_df, users_df, feature_bundle, cutoff_utc
        )
        self.fallback_scores_ = (
            trend.item_scores_ / max(1e-6, float(np.max(trend.item_scores_)))
        ).astype(np.float32)

        ui_raw = build_user_item_csr(
            history_df,
            self.n_users_,
            self.n_items_,
            weight_mode="confidence",
            cutoff_utc=cutoff_utc,
            half_life_days=210.0,
        )
        ui_bm25 = bm25_weight_user_item(ui_raw, k1=1.3, b=0.7)
        bm25_shape = cast(tuple[int, int], ui_bm25.shape)
        max_k = max(4, min(self.n_factors, min(bm25_shape) - 2))
        svd = TruncatedSVD(n_components=max_k, random_state=RANDOM_SEED)
        self.user_factors_ = svd.fit_transform(ui_bm25).astype(np.float32)
        self.item_factors_ = np.asarray(svd.components_, dtype=np.float32).T
        return self

    def score_all_items_batch(self, user_indices: np.ndarray) -> np.ndarray:
        scores = self.user_factors_[user_indices] @ self.item_factors_.T
        return (scores + 1e-4 * self.fallback_scores_[None, :]).astype(np.float32)

    def score_custom_session(
        self,
        seed_items: list[tuple[int, float]],
        feature_bundle: dict[str, Any],
        items_df: pd.DataFrame,
        query_text: str | None = None,
        max_price: float | None = None,
    ) -> np.ndarray:
        scores = 1e-4 * self.fallback_scores_.copy()
        if seed_items:
            u_vec = np.zeros(self.item_factors_.shape[1], dtype=np.float32)
            for idx, w in seed_items:
                if 0 <= idx < self.n_items_:
                    u_vec += float(w) * self.item_factors_[idx]
            scores += (u_vec @ self.item_factors_.T).astype(np.float32)
        if max_price is not None and max_price > 0:
            prices = _item_prices_array(items_df)
            scores[(prices > max_price) & (prices > 0)] -= 1e4
        return scores


class ImplicitALSRecommender(BaseRecommender):
    slug = "cf_implicit_als"
    display_name = "Implicit ALS Matrix Factorization"
    family = "collaborative_filtering"

    def __init__(
        self,
        factors: int = 64,
        regularization: float = 0.08,
        alpha: float = 12.0,
        iterations: int = 18,
    ) -> None:
        super().__init__()
        self.factors = int(factors)
        self.regularization = float(regularization)
        self.alpha = float(alpha)
        self.iterations = int(iterations)

    def fit(
        self,
        history_df: pd.DataFrame,
        items_df: pd.DataFrame,
        users_df: pd.DataFrame,
        feature_bundle: dict[str, Any],
        cutoff_utc: pd.Timestamp,
    ) -> ImplicitALSRecommender:
        self.n_users_ = len(users_df)
        self.n_items_ = len(items_df)

        trend = TrendingPopularityRecommender(half_life_days=60.0).fit(
            history_df, items_df, users_df, feature_bundle, cutoff_utc
        )
        self.fallback_scores_ = (
            trend.item_scores_ / max(1e-6, float(np.max(trend.item_scores_)))
        ).astype(np.float32)

        ui_mat = build_user_item_csr(
            history_df,
            self.n_users_,
            self.n_items_,
            weight_mode="confidence",
            cutoff_utc=cutoff_utc,
            half_life_days=210.0,
        )
        conf_mat = (ui_mat * self.alpha).tocsr()

        with threadpoolctl.threadpool_limits(1, "blas"):
            als = implicit.als.AlternatingLeastSquares(
                factors=self.factors,
                regularization=self.regularization,
                iterations=self.iterations,
                num_threads=4,
                random_state=RANDOM_SEED,
            )
            als.fit(conf_mat, show_progress=False)

        self.user_factors_ = np.asarray(als.user_factors, dtype=np.float32)
        self.item_factors_ = np.asarray(als.item_factors, dtype=np.float32)
        return self

    def score_all_items_batch(self, user_indices: np.ndarray) -> np.ndarray:
        scores = self.user_factors_[user_indices] @ self.item_factors_.T
        return (scores + 1e-4 * self.fallback_scores_[None, :]).astype(np.float32)

    def score_custom_session(
        self,
        seed_items: list[tuple[int, float]],
        feature_bundle: dict[str, Any],
        items_df: pd.DataFrame,
        query_text: str | None = None,
        max_price: float | None = None,
    ) -> np.ndarray:
        scores = 1e-4 * self.fallback_scores_.copy()
        if seed_items:
            u_vec = np.zeros(self.item_factors_.shape[1], dtype=np.float32)
            for idx, w in seed_items:
                if 0 <= idx < self.n_items_:
                    u_vec += float(w) * self.item_factors_[idx]
            scores += (u_vec @ self.item_factors_.T).astype(np.float32)
        if max_price is not None and max_price > 0:
            prices = _item_prices_array(items_df)
            scores[(prices > max_price) & (prices > 0)] -= 1e4
        return scores


class ImplicitBPRRecommender(BaseRecommender):
    slug = "cf_implicit_bpr"
    display_name = "Implicit BPR Pairwise CF"
    family = "collaborative_filtering"

    def __init__(
        self,
        factors: int = 64,
        learning_rate: float = 0.02,
        regularization: float = 0.02,
        iterations: int = 80,
    ) -> None:
        super().__init__()
        self.factors = int(factors)
        self.learning_rate = float(learning_rate)
        self.regularization = float(regularization)
        self.iterations = int(iterations)

    def fit(
        self,
        history_df: pd.DataFrame,
        items_df: pd.DataFrame,
        users_df: pd.DataFrame,
        feature_bundle: dict[str, Any],
        cutoff_utc: pd.Timestamp,
    ) -> ImplicitBPRRecommender:
        self.n_users_ = len(users_df)
        self.n_items_ = len(items_df)

        trend = TrendingPopularityRecommender(half_life_days=60.0).fit(
            history_df, items_df, users_df, feature_bundle, cutoff_utc
        )
        self.fallback_scores_ = (
            trend.item_scores_ / max(1e-6, float(np.max(trend.item_scores_)))
        ).astype(np.float32)

        ui_mat = build_user_item_csr(
            history_df,
            self.n_users_,
            self.n_items_,
            weight_mode="binary",
        )
        bpr = implicit.bpr.BayesianPersonalizedRanking(
            factors=self.factors,
            learning_rate=self.learning_rate,
            regularization=self.regularization,
            iterations=self.iterations,
            num_threads=4,
            verify_negative_samples=True,
            random_state=RANDOM_SEED,
        )
        with threadpoolctl.threadpool_limits(1, "blas"):
            bpr.fit(ui_mat, show_progress=False)

        self.user_factors_ = np.asarray(bpr.user_factors, dtype=np.float32)
        self.item_factors_ = np.asarray(bpr.item_factors, dtype=np.float32)
        return self

    def score_all_items_batch(self, user_indices: np.ndarray) -> np.ndarray:
        scores = self.user_factors_[user_indices] @ self.item_factors_.T
        return (scores + 1e-4 * self.fallback_scores_[None, :]).astype(np.float32)


# ------------------------------------------------------------------------------
# 6. HYBRID RECOMMENDERS (SCORE FUSION & TWO-STAGE XGBOOST LTR RE-RANKER)
# ------------------------------------------------------------------------------
class RankScoreFusionHybridRecommender(BaseRecommender):
    slug = "hybrid_rank_fusion"
    display_name = "Convex Score & Rank Fusion"
    family = "hybrid"

    def __init__(
        self,
        w_als: float = 0.34,
        w_bm25: float = 0.32,
        w_copurchase: float = 0.14,
        w_content: float = 0.14,
        w_trending: float = 0.06,
    ) -> None:
        super().__init__()
        self.w_als = float(w_als)
        self.w_bm25 = float(w_bm25)
        self.w_copurchase = float(w_copurchase)
        self.w_content = float(w_content)
        self.w_trending = float(w_trending)

    def fit(
        self,
        history_df: pd.DataFrame,
        items_df: pd.DataFrame,
        users_df: pd.DataFrame,
        feature_bundle: dict[str, Any],
        cutoff_utc: pd.Timestamp,
    ) -> RankScoreFusionHybridRecommender:
        self.n_users_ = len(users_df)
        self.n_items_ = len(items_df)
        self.als_ = ImplicitALSRecommender(factors=64, regularization=0.08, alpha=12.0).fit(
            history_df, items_df, users_df, feature_bundle, cutoff_utc
        )
        self.bm25_ = ItemKnnBM25CollaborativeRecommender(k1=1.4, shrinkage=12.0).fit(
            history_df, items_df, users_df, feature_bundle, cutoff_utc
        )
        self.copurchase_ = CoPurchaseBasketRecommender(top_neighbors=80, shrinkage=10.0).fit(
            history_df, items_df, users_df, feature_bundle, cutoff_utc
        )
        self.content_ = SvdMetadataProfileContentRecommender(price_weight=0.10).fit(
            history_df, items_df, users_df, feature_bundle, cutoff_utc
        )
        self.trending_ = TrendingPopularityRecommender(half_life_days=45.0).fit(
            history_df, items_df, users_df, feature_bundle, cutoff_utc
        )
        self.fallback_scores_ = self.trending_.fallback_scores_.copy()
        return self

    def score_all_items_batch(self, user_indices: np.ndarray) -> np.ndarray:
        s_als = rowwise_zscore(self.als_.score_all_items_batch(user_indices))
        s_bm25 = rowwise_zscore(self.bm25_.score_all_items_batch(user_indices))
        s_cop = rowwise_zscore(self.copurchase_.score_all_items_batch(user_indices))
        s_cnt = rowwise_zscore(self.content_.score_all_items_batch(user_indices))
        s_trd = rowwise_zscore(self.trending_.score_all_items_batch(user_indices))
        return (
            self.w_als * s_als
            + self.w_bm25 * s_bm25
            + self.w_copurchase * s_cop
            + self.w_content * s_cnt
            + self.w_trending * s_trd
        ).astype(np.float32)

    def score_custom_session(
        self,
        seed_items: list[tuple[int, float]],
        feature_bundle: dict[str, Any],
        items_df: pd.DataFrame,
        query_text: str | None = None,
        max_price: float | None = None,
    ) -> np.ndarray:
        s_als = rowwise_zscore(
            self.als_.score_custom_session(seed_items, feature_bundle, items_df, query_text, None)[None, :]
        ).ravel()
        s_bm25 = rowwise_zscore(
            self.bm25_.score_custom_session(seed_items, feature_bundle, items_df, query_text, None)[None, :]
        ).ravel()
        s_cop = rowwise_zscore(
            self.copurchase_.score_custom_session(seed_items, feature_bundle, items_df, query_text, None)[None, :]
        ).ravel()
        s_cnt = rowwise_zscore(
            self.content_.score_custom_session(seed_items, feature_bundle, items_df, query_text, None)[None, :]
        ).ravel()
        s_trd = rowwise_zscore(self.trending_.fallback_scores_[None, :]).ravel()

        has_query_only = (len(seed_items) == 0) and bool(query_text and query_text.strip())
        if has_query_only:
            out = 0.78 * s_cnt + 0.22 * s_trd
        else:
            out = (
                self.w_als * s_als
                + self.w_bm25 * s_bm25
                + self.w_copurchase * s_cop
                + self.w_content * s_cnt
                + self.w_trending * s_trd
            )
        if max_price is not None and max_price > 0:
            prices = _item_prices_array(items_df)
            out[(prices > max_price) & (prices > 0)] -= 1e4
        return out.astype(np.float32)


LTR_FEATURE_NAMES: list[str] = [
    "als_zscore",
    "bm25_cf_zscore",
    "svd_cf_zscore",
    "copurchase_zscore",
    "content_svd_zscore",
    "tfidf_knn_zscore",
    "trending_zscore",
    "stage1_blend_score",
    "als_recip_rank",
    "bm25_recip_rank",
    "content_recip_rank",
    "multi_retriever_agreement",
    "item_log_popularity",
    "item_trending_ratio",
    "item_repeat_rate",
    "item_log_price",
    "item_price_zscore",
    "is_cold_catalog_item",
    "user_log_events",
    "user_recency_days",
    "user_repeat_ratio",
    "user_category_entropy",
    "abs_log_price_diff",
    "cold_item_x_content",
]


class TwoStageXGBoostHybridRecommender(BaseRecommender):
    """
    Two-Stage Learning-to-Rank Hybrid Recommender:
      - Stage 1 retrieves Top-M union candidates from CF (ALS, BM25, SVD),
        Co-Purchase, Content (SVD + TF-IDF), and Trending (including dedicated
        pure-content slots for zero-history cold items).
      - Stage 2 fits an out-of-time XGBRanker (objective='rank:ndcg') on an
        internal chronological Train_Base (82%) -> Train_LTR (18%) split, then
        refits Stage-1 retrievers & features on 100% of history_df!
    """

    slug = "hybrid_xgboost_ltr"
    display_name = "Two-Stage XGBoost Hybrid LTR"
    family = "hybrid"

    def __init__(
        self,
        candidate_pool_size: int = CANDIDATE_POOL_SIZE,
        n_estimators: int = 160,
        max_depth: int = 5,
        learning_rate: float = 0.05,
        max_ltr_train_users: int = 1_800,
    ) -> None:
        super().__init__()
        self.candidate_pool_size = int(candidate_pool_size)
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.learning_rate = float(learning_rate)
        self.max_ltr_train_users = int(max_ltr_train_users)

    def _fit_stage1_components(
        self,
        hist_df: pd.DataFrame,
        items_df: pd.DataFrame,
        users_df: pd.DataFrame,
        feature_bundle: dict[str, Any],
        cutoff_utc: pd.Timestamp,
    ) -> dict[str, Any]:
        als = ImplicitALSRecommender(factors=64, regularization=0.08, alpha=12.0).fit(
            hist_df, items_df, users_df, feature_bundle, cutoff_utc
        )
        bm25 = ItemKnnBM25CollaborativeRecommender(k1=1.4, shrinkage=12.0).fit(
            hist_df, items_df, users_df, feature_bundle, cutoff_utc
        )
        svd_cf = TruncatedSVDCollaborativeRecommender(n_factors=64).fit(
            hist_df, items_df, users_df, feature_bundle, cutoff_utc
        )
        copurchase = CoPurchaseBasketRecommender(top_neighbors=80, shrinkage=10.0).fit(
            hist_df, items_df, users_df, feature_bundle, cutoff_utc
        )
        content_svd = SvdMetadataProfileContentRecommender(price_weight=0.10).fit(
            hist_df, items_df, users_df, feature_bundle, cutoff_utc
        )
        tfidf_knn = TfidfItemKnnContentRecommender(top_neighbors=50).fit(
            hist_df, items_df, users_df, feature_bundle, cutoff_utc
        )
        trending = TrendingPopularityRecommender(half_life_days=45.0).fit(
            hist_df, items_df, users_df, feature_bundle, cutoff_utc
        )
        item_feat = compute_item_historical_features(items_df, hist_df, cutoff_utc).sort_values(ITEM_IDX_COL)
        user_feat, _ = compute_user_historical_features(
            users_df,
            items_df,
            hist_df,
            item_feat,
            feature_bundle["item_svd_embeddings"],
            cutoff_utc,
        )
        user_feat = user_feat.sort_values(USER_IDX_COL)

        return {
            "als": als,
            "bm25": bm25,
            "svd_cf": svd_cf,
            "copurchase": copurchase,
            "content_svd": content_svd,
            "tfidf_knn": tfidf_knn,
            "trending": trending,
            "item_log_pop": item_feat["item_log_popularity"].to_numpy(dtype=np.float32),
            "item_trend_ratio": item_feat["item_trending_ratio"].to_numpy(dtype=np.float32),
            "item_repeat_rate": item_feat["item_repeat_rate"].to_numpy(dtype=np.float32),
            "item_log_price": item_feat["item_log_price"].to_numpy(dtype=np.float32),
            "item_price_z": item_feat["item_price_zscore"].to_numpy(dtype=np.float32),
            "item_is_cold": item_feat["is_cold_catalog_item"].to_numpy(dtype=np.float32),
            "user_log_ev": user_feat["user_log_events"].to_numpy(dtype=np.float32),
            "user_rec_days": user_feat["user_recency_days"].to_numpy(dtype=np.float32),
            "user_rep_ratio": user_feat["user_repeat_ratio"].to_numpy(dtype=np.float32),
            "user_cat_ent": user_feat["user_category_entropy"].to_numpy(dtype=np.float32),
            "user_mean_lp": user_feat["user_mean_log_price"].to_numpy(dtype=np.float32),
        }

    def _retrieve_and_featurize_batch(
        self,
        comp: dict[str, Any],
        u_batch: np.ndarray,
        seen_dict: dict[int, set[int]] | None,
        exclude_seen: bool,
        pool_size: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Retrieve Top-M candidates per user and build (B * M, 24) LTR feature matrix."""
        bsz = len(u_batch)
        m_eff = min(pool_size, self.n_items_)

        s_als = rowwise_zscore(comp["als"].score_all_items_batch(u_batch))
        s_bm25 = rowwise_zscore(comp["bm25"].score_all_items_batch(u_batch))
        s_svd = rowwise_zscore(comp["svd_cf"].score_all_items_batch(u_batch))
        s_cop = rowwise_zscore(comp["copurchase"].score_all_items_batch(u_batch))
        s_cnt = rowwise_zscore(comp["content_svd"].score_all_items_batch(u_batch))
        s_tfi = rowwise_zscore(comp["tfidf_knn"].score_all_items_batch(u_batch))
        s_trd = rowwise_zscore(comp["trending"].score_all_items_batch(u_batch))

        blend = (
            0.28 * s_als
            + 0.25 * s_bm25
            + 0.13 * s_svd
            + 0.12 * s_cop
            + 0.10 * s_cnt
            + 0.06 * s_tfi
            + 0.06 * s_trd
        ).astype(np.float32)

        blend_retrieve = blend.copy()
        cnt_retrieve = s_cnt.copy()
        if exclude_seen and seen_dict is not None:
            for r_idx, u_raw in enumerate(u_batch):
                seen = seen_dict.get(int(u_raw))
                if seen:
                    s_arr = np.fromiter(seen, dtype=np.int32, count=len(seen))
                    s_arr = s_arr[(s_arr >= 0) & (s_arr < self.n_items_)]
                    blend_retrieve[r_idx, s_arr] = -1e9
                    cnt_retrieve[r_idx, s_arr] = -1e9

        # Reserve 12 pure content slots so cold/long-tail catalog items enter Stage 2
        n_content_slots = min(12, max(2, m_eff // 8))
        n_blend_slots = m_eff - n_content_slots

        top_blend = np.argpartition(-blend_retrieve, min(self.n_items_ - 1, m_eff + 16), axis=1)[
            :, : m_eff + 16
        ]
        top_cnt = np.argpartition(-cnt_retrieve, min(self.n_items_ - 1, n_content_slots + 8), axis=1)[
            :, : n_content_slots + 8
        ]

        cand_items = np.zeros((bsz, m_eff), dtype=np.int32)
        for r_idx in range(bsz):
            b_row = top_blend[r_idx]
            b_ord = b_row[np.argsort(-blend_retrieve[r_idx, b_row])]
            chosen = list(b_ord[:n_blend_slots])
            chosen_set = set(chosen)

            c_row = top_cnt[r_idx]
            c_ord = c_row[np.argsort(-cnt_retrieve[r_idx, c_row])]
            for cid in c_ord:
                if len(chosen) >= m_eff:
                    break
                if int(cid) not in chosen_set:
                    chosen.append(int(cid))
                    chosen_set.add(int(cid))
            for bid in b_ord[n_blend_slots:]:
                if len(chosen) >= m_eff:
                    break
                if int(bid) not in chosen_set:
                    chosen.append(int(bid))
                    chosen_set.add(int(bid))
            cand_items[r_idx] = np.asarray(chosen[:m_eff], dtype=np.int32)

        row_grid = np.arange(bsz, dtype=np.int32)[:, None]
        u_grid = np.repeat(u_batch[:, None], m_eff, axis=1)

        c_als = s_als[row_grid, cand_items]
        c_bm25 = s_bm25[row_grid, cand_items]
        c_svd = s_svd[row_grid, cand_items]
        c_cop = s_cop[row_grid, cand_items]
        c_cnt = s_cnt[row_grid, cand_items]
        c_tfi = s_tfi[row_grid, cand_items]
        c_trd = s_trd[row_grid, cand_items]
        c_bld = blend[row_grid, cand_items]

        # Within-pool reciprocal ranks (fast argsort of argsort on size M=100)
        als_rr = 1.0 / (1.0 + np.argsort(np.argsort(-c_als, axis=1), axis=1).astype(np.float32))
        bm25_rr = 1.0 / (1.0 + np.argsort(np.argsort(-c_bm25, axis=1), axis=1).astype(np.float32))
        cnt_rr = 1.0 / (1.0 + np.argsort(np.argsort(-c_cnt, axis=1), axis=1).astype(np.float32))

        agreement = (
            (c_als > 1.0).astype(np.float32)
            + (c_bm25 > 1.0).astype(np.float32)
            + (c_svd > 1.0).astype(np.float32)
            + (c_cop > 1.0).astype(np.float32)
            + (c_cnt > 1.0).astype(np.float32)
        )

        i_lp = comp["item_log_price"][cand_items]
        u_lp = comp["user_mean_lp"][u_grid]
        i_cold = comp["item_is_cold"][cand_items]

        feats_3d = np.stack(
            [
                c_als,
                c_bm25,
                c_svd,
                c_cop,
                c_cnt,
                c_tfi,
                c_trd,
                c_bld,
                als_rr,
                bm25_rr,
                cnt_rr,
                agreement,
                comp["item_log_pop"][cand_items],
                comp["item_trend_ratio"][cand_items],
                comp["item_repeat_rate"][cand_items],
                i_lp,
                comp["item_price_z"][cand_items],
                i_cold,
                comp["user_log_ev"][u_grid],
                comp["user_rec_days"][u_grid],
                comp["user_rep_ratio"][u_grid],
                comp["user_cat_ent"][u_grid],
                np.abs(i_lp - u_lp),
                i_cold * c_cnt,
            ],
            axis=-1,
        ).astype(np.float32)

        return cand_items, feats_3d.reshape(bsz * m_eff, len(LTR_FEATURE_NAMES))

    def fit(
        self,
        history_df: pd.DataFrame,
        items_df: pd.DataFrame,
        users_df: pd.DataFrame,
        feature_bundle: dict[str, Any],
        cutoff_utc: pd.Timestamp,
    ) -> TwoStageXGBoostHybridRecommender:
        self.n_users_ = len(users_df)
        self.n_items_ = len(items_df)

        # 1. Internal out-of-time split: Train_Base (82%) -> Train_LTR (18%)
        base_df, ltr_df = split_train_for_ltr(history_df, base_frac=0.82)
        base_cutoff = cast(pd.Timestamp, pd.Timestamp(cast(Any, base_df[TIMESTAMP_COL].max())))
        base_comp = self._fit_stage1_components(
            base_df, items_df, users_df, feature_bundle, base_cutoff
        )

        # Build out-of-time seen & discovery targets on Train_LTR
        base_seen: dict[int, set[int]] = {}
        for u_idx, grp in base_df.groupby(USER_IDX_COL, sort=False)[ITEM_IDX_COL]:
            base_seen[int(cast(Any, u_idx))] = {int(x) for x in grp.to_numpy()}

        ltr_targets: dict[int, set[int]] = {}
        for u_idx, grp in ltr_df.groupby(USER_IDX_COL, sort=False)[ITEM_IDX_COL]:
            u = int(cast(Any, u_idx))
            seen = base_seen.get(u, set())
            if not seen:
                continue
            novel = {int(x) for x in grp.to_numpy()} - seen
            if novel:
                ltr_targets[u] = novel

        ltr_users = np.array(sorted(ltr_targets.keys()), dtype=np.int32)
        rng = np.random.default_rng(RANDOM_SEED)
        if len(ltr_users) > self.max_ltr_train_users:
            ltr_users = np.sort(
                rng.choice(ltr_users, size=self.max_ltr_train_users, replace=False)
            )

        m_eff = min(self.candidate_pool_size, self.n_items_)
        x_chunks: list[np.ndarray] = []
        y_chunks: list[np.ndarray] = []
        group_sizes: list[int] = []

        for start in range(0, len(ltr_users), 256):
            u_sub = ltr_users[start : start + 256]
            cands, x_sub = self._retrieve_and_featurize_batch(
                base_comp,
                u_sub,
                seen_dict=base_seen,
                exclude_seen=True,
                pool_size=m_eff,
            )
            x_3d = x_sub.reshape(len(u_sub), m_eff, -1)
            for r_idx, u_raw in enumerate(u_sub):
                gt = ltr_targets[int(u_raw)]
                labels = np.fromiter(
                    (1.0 if int(it) in gt else 0.0 for it in cands[r_idx]),
                    dtype=np.float32,
                    count=m_eff,
                )
                # Keep user query groups with >= 1 retrieved positive so pairwise NDCG gradients are sharp
                if float(np.sum(labels)) > 0.0:
                    x_chunks.append(x_3d[r_idx])
                    y_chunks.append(labels)
                    group_sizes.append(m_eff)

        if x_chunks:
            x_train_ltr = np.vstack(x_chunks)
            y_train_ltr = np.concatenate(y_chunks)
            ranker = xgb.XGBRanker(
                objective="rank:ndcg",
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_lambda=2.0,
                min_child_weight=5.0,
                tree_method="hist",
                n_jobs=4,
                random_state=RANDOM_SEED,
            )
            ranker.fit(x_train_ltr, y_train_ltr, group=group_sizes, verbose=False)
            self.ranker_: xgb.XGBRanker | None = ranker
            importances = np.asarray(ranker.feature_importances_, dtype=np.float64)
            self.feature_importances_ = {
                name: round(float(val), 5)
                for name, val in zip(LTR_FEATURE_NAMES, importances)
            }
        else:
            self.ranker_ = None
            self.feature_importances_ = {name: 0.0 for name in LTR_FEATURE_NAMES}

        # 2. Refit Stage-1 retrievers & historical features on 100% of history_df!
        self.full_comp_ = self._fit_stage1_components(
            history_df, items_df, users_df, feature_bundle, cutoff_utc
        )
        self.fallback_scores_ = self.full_comp_["trending"].fallback_scores_.copy()
        return self

    def recommend_for_users(
        self,
        user_indices: np.ndarray,
        user_seen_items: dict[int, set[int]] | None = None,
        k: int = 20,
        exclude_seen: bool = True,
        batch_size: int = 256,
    ) -> np.ndarray:
        n_eval = len(user_indices)
        k_eff = min(k, self.n_items_)
        m_eff = min(max(self.candidate_pool_size, k_eff), self.n_items_)
        out = np.zeros((n_eval, k_eff), dtype=np.int32)
        if n_eval == 0 or k_eff == 0:
            return out

        for start in range(0, n_eval, batch_size):
            end = min(n_eval, start + batch_size)
            u_sub = user_indices[start:end]
            cands, x_flat = self._retrieve_and_featurize_batch(
                self.full_comp_,
                u_sub,
                seen_dict=user_seen_items,
                exclude_seen=exclude_seen,
                pool_size=m_eff,
            )
            if self.ranker_ is not None:
                pred = self.ranker_.predict(x_flat).reshape(len(u_sub), m_eff)
                # Blend subtle Stage-1 tie-breaking stability
                stage1_blend = x_flat[:, LTR_FEATURE_NAMES.index("stage1_blend_score")].reshape(
                    len(u_sub), m_eff
                )
                final_scores = pred + 0.08 * stage1_blend
            else:
                final_scores = x_flat[:, LTR_FEATURE_NAMES.index("stage1_blend_score")].reshape(
                    len(u_sub), m_eff
                )

            order = np.argsort(-final_scores, axis=1)[:, :k_eff]
            rows = np.arange(len(u_sub))[:, None]
            out[start:end] = cands[rows, order]

        return out

    def recommend_single_user_with_scores(
        self,
        u_idx: int,
        seen_set: set[int] | None = None,
        k: int = 10,
        exclude_seen: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        u_arr = np.array([int(u_idx)], dtype=np.int32)
        k_eff = min(k, self.n_items_)
        m_eff = min(max(self.candidate_pool_size, k_eff), self.n_items_)
        cands, x_flat = self._retrieve_and_featurize_batch(
            self.full_comp_,
            u_arr,
            seen_dict={int(u_idx): seen_set or set()},
            exclude_seen=exclude_seen,
            pool_size=m_eff,
        )
        stage1_blend = x_flat[:, LTR_FEATURE_NAMES.index("stage1_blend_score")]
        if self.ranker_ is not None:
            final_scores = self.ranker_.predict(x_flat).ravel() + 0.08 * stage1_blend
        else:
            final_scores = stage1_blend
        order = np.argsort(-final_scores)[:k_eff]
        return cands[0, order].astype(np.int32), final_scores[order].astype(np.float32)

    def score_all_items_batch(self, user_indices: np.ndarray) -> np.ndarray:
        """Dense score helper when all-item scores are requested directly."""
        bsz = len(user_indices)
        comp = self.full_comp_
        scores = (
            0.30 * rowwise_zscore(comp["als"].score_all_items_batch(user_indices))
            + 0.28 * rowwise_zscore(comp["bm25"].score_all_items_batch(user_indices))
            + 0.14 * rowwise_zscore(comp["svd_cf"].score_all_items_batch(user_indices))
            + 0.12 * rowwise_zscore(comp["copurchase"].score_all_items_batch(user_indices))
            + 0.10 * rowwise_zscore(comp["content_svd"].score_all_items_batch(user_indices))
            + 0.06 * rowwise_zscore(comp["trending"].score_all_items_batch(user_indices))
        ).astype(np.float32)
        if self.ranker_ is not None and bsz > 0:
            m_eff = min(self.candidate_pool_size, self.n_items_)
            cands, x_flat = self._retrieve_and_featurize_batch(
                comp, user_indices, seen_dict=None, exclude_seen=False, pool_size=m_eff
            )
            ltr_pred = self.ranker_.predict(x_flat).reshape(bsz, m_eff)
            stage1_blend = x_flat[:, LTR_FEATURE_NAMES.index("stage1_blend_score")].reshape(
                bsz, m_eff
            )
            final_pool_scores = 10.0 + rowwise_zscore(ltr_pred + 0.08 * stage1_blend)
            rows = np.arange(bsz)[:, None]
            scores[rows, cands] = final_pool_scores
        return scores

    def score_custom_session(
        self,
        seed_items: list[tuple[int, float]],
        feature_bundle: dict[str, Any],
        items_df: pd.DataFrame,
        query_text: str | None = None,
        max_price: float | None = None,
    ) -> np.ndarray:
        comp = self.full_comp_
        s_als = rowwise_zscore(
            comp["als"].score_custom_session(seed_items, feature_bundle, items_df, query_text, None)[None, :]
        ).ravel()
        s_bm25 = rowwise_zscore(
            comp["bm25"].score_custom_session(seed_items, feature_bundle, items_df, query_text, None)[None, :]
        ).ravel()
        s_svd = rowwise_zscore(
            comp["svd_cf"].score_custom_session(seed_items, feature_bundle, items_df, query_text, None)[None, :]
        ).ravel()
        s_cop = rowwise_zscore(
            comp["copurchase"].score_custom_session(seed_items, feature_bundle, items_df, query_text, None)[None, :]
        ).ravel()
        s_cnt = rowwise_zscore(
            comp["content_svd"].score_custom_session(seed_items, feature_bundle, items_df, query_text, None)[None, :]
        ).ravel()
        s_tfi = rowwise_zscore(
            comp["tfidf_knn"].score_custom_session(seed_items, feature_bundle, items_df, query_text, None)[None, :]
        ).ravel()
        s_trd = rowwise_zscore(comp["trending"].fallback_scores_[None, :]).ravel()

        has_query_only = (len(seed_items) == 0) and bool(query_text and query_text.strip())
        if has_query_only:
            blend = 0.55 * s_cnt + 0.30 * s_tfi + 0.15 * s_trd
        else:
            blend = (
                0.28 * s_als
                + 0.25 * s_bm25
                + 0.13 * s_svd
                + 0.12 * s_cop
                + 0.10 * s_cnt
                + 0.06 * s_tfi
                + 0.06 * s_trd
            )

        # Re-rank Top-M candidates using the fitted XGBRanker!
        if self.ranker_ is not None and not has_query_only:
            m_eff = min(self.candidate_pool_size, self.n_items_)
            cands = np.argpartition(-blend, m_eff - 1)[:m_eff]
            cands = cands[np.argsort(-blend[cands])]

            seed_idx_list = [idx for idx, _ in seed_items if 0 <= idx < self.n_items_]
            u_hist_cnt = len(seed_idx_list)
            u_lp = (
                float(np.mean(comp["item_log_price"][seed_idx_list]))
                if seed_idx_list
                else float(np.mean(comp["item_log_price"]))
            )
            als_rr = 1.0 / (1.0 + np.argsort(np.argsort(-s_als[cands])).astype(np.float32))
            bm25_rr = 1.0 / (1.0 + np.argsort(np.argsort(-s_bm25[cands])).astype(np.float32))
            cnt_rr = 1.0 / (1.0 + np.argsort(np.argsort(-s_cnt[cands])).astype(np.float32))
            agree = (
                (s_als[cands] > 1.0).astype(np.float32)
                + (s_bm25[cands] > 1.0).astype(np.float32)
                + (s_svd[cands] > 1.0).astype(np.float32)
                + (s_cop[cands] > 1.0).astype(np.float32)
                + (s_cnt[cands] > 1.0).astype(np.float32)
            )
            i_lp = comp["item_log_price"][cands]
            i_cold = comp["item_is_cold"][cands]
            x_custom = np.column_stack(
                [
                    s_als[cands],
                    s_bm25[cands],
                    s_svd[cands],
                    s_cop[cands],
                    s_cnt[cands],
                    s_tfi[cands],
                    s_trd[cands],
                    blend[cands],
                    als_rr,
                    bm25_rr,
                    cnt_rr,
                    agree,
                    comp["item_log_pop"][cands],
                    comp["item_trend_ratio"][cands],
                    comp["item_repeat_rate"][cands],
                    i_lp,
                    comp["item_price_z"][cands],
                    i_cold,
                    np.full(m_eff, np.log1p(u_hist_cnt), dtype=np.float32),
                    np.zeros(m_eff, dtype=np.float32),
                    np.zeros(m_eff, dtype=np.float32),
                    np.full(m_eff, 1.0, dtype=np.float32),
                    np.abs(i_lp - u_lp),
                    i_cold * s_cnt[cands],
                ]
            ).astype(np.float32)
            ltr_s = rowwise_zscore(self.ranker_.predict(x_custom)[None, :]).ravel()
            blend = blend.copy()
            blend[cands] = 5.0 + ltr_s + 0.10 * blend[cands]

        if max_price is not None and max_price > 0:
            prices = _item_prices_array(items_df)
            blend[(prices > max_price) & (prices > 0)] -= 1e4
        return blend.astype(np.float32)


# ------------------------------------------------------------------------------
# 7. EVALUATION HARNESS, ARTIFACT SERIALIZATION & LEADERBOARD MANAGEMENT
# ------------------------------------------------------------------------------
MODEL_REGISTRY: dict[str, type[BaseRecommender]] = {
    GlobalPopularityRecommender.slug: GlobalPopularityRecommender,
    TrendingPopularityRecommender.slug: TrendingPopularityRecommender,
    SegmentPricePopularityRecommender.slug: SegmentPricePopularityRecommender,
    CoPurchaseBasketRecommender.slug: CoPurchaseBasketRecommender,
    TfidfItemKnnContentRecommender.slug: TfidfItemKnnContentRecommender,
    SvdMetadataProfileContentRecommender.slug: SvdMetadataProfileContentRecommender,
    ItemKnnBM25CollaborativeRecommender.slug: ItemKnnBM25CollaborativeRecommender,
    UserKnnCollaborativeRecommender.slug: UserKnnCollaborativeRecommender,
    TruncatedSVDCollaborativeRecommender.slug: TruncatedSVDCollaborativeRecommender,
    ImplicitALSRecommender.slug: ImplicitALSRecommender,
    ImplicitBPRRecommender.slug: ImplicitBPRRecommender,
    RankScoreFusionHybridRecommender.slug: RankScoreFusionHybridRecommender,
    TwoStageXGBoostHybridRecommender.slug: TwoStageXGBoostHybridRecommender,
}


def load_feature_bundle() -> dict[str, Any]:
    """Load the active phase's TF-IDF + SVD feature bundle."""
    if not FEATURE_BUNDLE_JOBLIB.exists():
        raise FileNotFoundError(
            f"Missing {FEATURE_BUNDLE_JOBLIB}. Run scripts/feature_engineering/03_build_features.py first."
        )
    return joblib.load(FEATURE_BUNDLE_JOBLIB)


def evaluate_recommender_on_window(
    model: BaseRecommender,
    split: TemporalRecSplit,
    gt_window: GroundTruthWindow,
    feature_bundle: dict[str, Any],
    k_values: tuple[int, ...] = K_VALUES,
) -> dict[str, Any]:
    """
    Evaluate a fitted recommender on both Primary New-Item Discovery (masking
    prior seen items) and Secondary Repeat-Inclusive ranking, plus Beyond-Accuracy.
    """
    max_k = max(k_values)
    t0 = time.perf_counter()

    recs_disc = model.recommend_for_users(
        gt_window.eval_users_discovery,
        user_seen_items=gt_window.user_seen_items,
        k=max_k,
        exclude_seen=True,
    )
    disc_metrics = compute_ranking_metrics_at_ks(
        gt_window.eval_users_discovery,
        recs_disc,
        gt_window.discovery_targets,
        k_values=k_values,
        prefix="",
    )

    recs_repeat = model.recommend_for_users(
        gt_window.eval_users_all,
        user_seen_items=gt_window.user_seen_items,
        k=PRIMARY_K,
        exclude_seen=False,
    )
    rep_metrics = compute_ranking_metrics_at_ks(
        gt_window.eval_users_all,
        recs_repeat,
        gt_window.all_targets,
        k_values=(PRIMARY_K,),
        prefix="repeat_inclusive_",
    )

    ordered_items = split.items_df.sort_values(ITEM_IDX_COL)
    beyond = compute_beyond_accuracy_metrics(
        recs_disc,
        gt_window.item_history_counts,
        ordered_items["is_cold_catalog_item"].to_numpy(dtype=bool),
        item_svd_embeddings=feature_bundle.get("item_svd_embeddings"),
        k=PRIMARY_K,
    )

    eval_sec = round(time.perf_counter() - t0, 3)
    combined: dict[str, Any] = {
        **disc_metrics,
        "repeat_inclusive_ndcg_at_10": rep_metrics["repeat_inclusive_ndcg_at_10"],
        "repeat_inclusive_recall_at_10": rep_metrics["repeat_inclusive_recall_at_10"],
        "repeat_inclusive_hit_rate_at_10": rep_metrics["repeat_inclusive_hit_rate_at_10"],
        **beyond,
        "eval_users_discovery": len(gt_window.eval_users_discovery),
        "eval_users_all": len(gt_window.eval_users_all),
        "eval_seconds": eval_sec,
    }
    return combined


def save_model_bundle(
    model: BaseRecommender,
    params: dict[str, Any],
    val_metrics: dict[str, Any],
    fit_seconds: float,
    slug_override: str | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    """Persist a fitted phase-scoped .joblib model bundle."""
    ensure_project_dirs()
    slug = slug_override or model.slug
    out_path = model_artifact_path(slug)
    payload = {
        "phase": ACTIVE_PHASE,
        "phase_label": PHASE_CONFIG["short_label"],
        "slug": slug,
        "model_slug": model.slug,
        "display_name": model.display_name,
        "family": model.family,
        "params": params,
        "val_metrics": val_metrics,
        "fit_seconds": round(fit_seconds, 3),
        "estimator": model,
    }
    if extra_meta:
        payload.update(extra_meta)
    joblib.dump(payload, out_path, compress=3)
    return out_path


def reset_active_phase_leaderboard() -> None:
    """Remove only ACTIVE_PHASE rows from the shared cross-phase leaderboard CSV."""
    if not LEADERBOARD_CSV.exists():
        return
    df = pd.read_csv(LEADERBOARD_CSV, dtype={"phase": str})
    kept = df.loc[df["phase"] != str(ACTIVE_PHASE)].copy()
    if kept.empty:
        LEADERBOARD_CSV.unlink(missing_ok=True)
    else:
        kept.to_csv(LEADERBOARD_CSV, index=False)


def upsert_leaderboard_row(
    model: BaseRecommender,
    params: dict[str, Any],
    val_metrics: dict[str, Any],
    fit_seconds: float,
) -> pd.DataFrame:
    """Insert or update a model's validation row in model_leaderboard_all_phases.csv."""
    ensure_project_dirs()
    row: dict[str, Any] = {
        "phase": str(ACTIVE_PHASE),
        "phase_label": str(PHASE_CONFIG["short_label"]),
        "slug": model.slug,
        "display_name": model.display_name,
        "family": model.family,
        "val_ndcg_at_5": val_metrics["ndcg_at_5"],
        "val_ndcg_at_10": val_metrics["ndcg_at_10"],
        "val_ndcg_at_20": val_metrics["ndcg_at_20"],
        "val_recall_at_10": val_metrics["recall_at_10"],
        "val_precision_at_10": val_metrics["precision_at_10"],
        "val_map_at_10": val_metrics["map_at_10"],
        "val_hit_rate_at_10": val_metrics["hit_rate_at_10"],
        "val_mrr_at_10": val_metrics["mrr_at_10"],
        "val_repeat_ndcg_at_10": val_metrics["repeat_inclusive_ndcg_at_10"],
        "val_repeat_recall_at_10": val_metrics["repeat_inclusive_recall_at_10"],
        "val_catalog_coverage_at_10": val_metrics["catalog_coverage_at_10"],
        "val_active_coverage_at_10": val_metrics["active_coverage_at_10"],
        "val_novelty_at_10": val_metrics["novelty_at_10"],
        "val_exposure_gini_at_10": val_metrics["exposure_gini_at_10"],
        "val_long_tail_share_at_10": val_metrics["long_tail_share_at_10"],
        "val_cold_item_share_at_10": val_metrics["cold_item_share_at_10"],
        "val_diversity_at_10": val_metrics["intra_list_diversity_at_10"],
        "fit_seconds": round(fit_seconds, 3),
        "params_json": json.dumps(params, sort_keys=True),
    }

    new_df = pd.DataFrame([row])
    if LEADERBOARD_CSV.exists():
        old_df = pd.read_csv(LEADERBOARD_CSV, dtype={"phase": str})
        mask = (old_df["phase"] == str(ACTIVE_PHASE)) & (old_df["slug"] == model.slug)
        old_df = old_df.loc[~mask]
        merged = pd.concat([old_df, new_df], ignore_index=True)
    else:
        merged = new_df

    merged = merged.sort_values(
        ["phase", "val_ndcg_at_10"],
        ascending=[True, False],
    ).reset_index(drop=True)
    merged.to_csv(LEADERBOARD_CSV, index=False)
    return merged


def instantiate_recommender_by_slug(slug: str, params: dict[str, Any] | None = None) -> BaseRecommender:
    """Construct a fresh recommender instance from its slug and tuned parameter dict."""
    if slug not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model slug '{slug}'. Available: {sorted(MODEL_REGISTRY)}")
    cls = MODEL_REGISTRY[slug]
    clean_params = dict(params or {})
    return cls(**clean_params)

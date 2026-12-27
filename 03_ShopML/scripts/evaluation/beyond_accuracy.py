# ==============================================================================
# FILE: scripts/evaluation/beyond_accuracy.py
# PURPOSE: Beyond-accuracy recommendation diagnostics: Catalog Coverage, Novelty,
#          Popularity Bias (Exposure Gini), Intra-List Diversity, and Cold-Start
#          User/Item Slice Audits
# ==============================================================================

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from scripts.config import PRIMARY_K
from scripts.evaluation.metrics import per_user_ndcg_and_recall_at_k
from scripts.evaluation.splits import build_item_popularity_tiers, classify_user_activity_tier


def compute_exposure_gini(exposure_counts: np.ndarray) -> float:
    """Compute Gini concentration across ALL catalog items (0 = equal exposure, 1 = monopoly)."""
    arr = np.asarray(exposure_counts, dtype=np.float64)
    if arr.size <= 1 or float(arr.sum()) <= 0.0:
        return 0.0
    arr = np.sort(arr)
    n = arr.size
    cum = np.cumsum(arr)
    return float((n + 1.0 - 2.0 * np.sum(cum) / cum[-1]) / n)


def compute_beyond_accuracy_metrics(
    recs_matrix: np.ndarray,
    item_history_counts: np.ndarray,
    is_cold_catalog_item: np.ndarray,
    item_svd_embeddings: np.ndarray | None = None,
    k: int = PRIMARY_K,
) -> dict[str, float]:
    """
    Measure catalog coverage, long-tail & zero-history cold exposure, self-information
    novelty, recommendation popularity Gini, and intra-list semantic diversity at K.
    """
    n_items = len(item_history_counts)
    if recs_matrix.shape[0] == 0 or n_items == 0:
        return {
            f"catalog_coverage_at_{k}": 0.0,
            f"active_coverage_at_{k}": 0.0,
            f"novelty_at_{k}": 0.0,
            f"exposure_gini_at_{k}": 0.0,
            f"long_tail_share_at_{k}": 0.0,
            f"cold_item_share_at_{k}": 0.0,
            f"intra_list_diversity_at_{k}": 0.0,
        }

    top_k = recs_matrix[:, :k]
    valid_recs = top_k[(top_k >= 0) & (top_k < n_items)]
    if valid_recs.size == 0:
        return {
            f"catalog_coverage_at_{k}": 0.0,
            f"active_coverage_at_{k}": 0.0,
            f"novelty_at_{k}": 0.0,
            f"exposure_gini_at_{k}": 0.0,
            f"long_tail_share_at_{k}": 0.0,
            f"cold_item_share_at_{k}": 0.0,
            f"intra_list_diversity_at_{k}": 0.0,
        }

    unique_rec_items = np.unique(valid_recs)
    catalog_cov = float(len(unique_rec_items)) / float(n_items)

    active_mask = ~is_cold_catalog_item.astype(bool)
    n_active = max(1, int(np.sum(active_mask)))
    active_rec_count = int(np.sum(active_mask[unique_rec_items]))
    active_cov = float(active_rec_count) / float(n_active)

    # Exposure counts across entire catalog for Gini popularity bias
    exposure = np.bincount(valid_recs, minlength=n_items)
    gini_val = compute_exposure_gini(exposure)

    # Self-information novelty: -log2((count + 1) / (total_events + n_items))
    total_hist = float(np.sum(item_history_counts))
    probs = (item_history_counts.astype(np.float64) + 1.0) / (total_hist + float(n_items))
    self_info = -np.log2(np.clip(probs, 1e-12, 1.0))
    novelty_val = float(np.mean(self_info[valid_recs]))

    tiers = build_item_popularity_tiers(item_history_counts)
    rec_tiers = tiers[valid_recs]
    cold_share = float(np.mean(rec_tiers == "Zero-History Cold"))
    tail_share = float(
        np.mean((rec_tiers == "Long-Tail (Bottom 50%)") | (rec_tiers == "Zero-History Cold"))
    )

    # Intra-list cosine diversity on L2-normalized SVD item vectors
    ild_val = 0.0
    if item_svd_embeddings is not None and k >= 2:
        norms = np.linalg.norm(item_svd_embeddings, axis=1, keepdims=True)
        normed = item_svd_embeddings / np.where(norms > 1e-9, norms, 1.0)
        sample_rows = top_k[: min(600, top_k.shape[0])]
        ild_scores: list[float] = []
        for row in sample_rows:
            row_valid = row[(row >= 0) & (row < n_items)]
            if len(row_valid) < 2:
                continue
            vecs = normed[row_valid]
            sim_mat = vecs @ vecs.T
            n_r = len(row_valid)
            off_diag_mean = float((np.sum(sim_mat) - n_r) / (n_r * (n_r - 1)))
            ild_scores.append(max(0.0, 1.0 - off_diag_mean))
        ild_val = float(np.mean(ild_scores)) if ild_scores else 0.0

    return {
        f"catalog_coverage_at_{k}": round(catalog_cov, 5),
        f"active_coverage_at_{k}": round(active_cov, 5),
        f"novelty_at_{k}": round(novelty_val, 4),
        f"exposure_gini_at_{k}": round(gini_val, 4),
        f"long_tail_share_at_{k}": round(tail_share, 5),
        f"cold_item_share_at_{k}": round(cold_share, 5),
        f"intra_list_diversity_at_{k}": round(ild_val, 4),
    }


def evaluate_user_activity_slices(
    model_name: str,
    eval_users: np.ndarray,
    recs_matrix: np.ndarray,
    targets_dict: dict[int, set[int]],
    user_history_counts: np.ndarray,
    k: int = PRIMARY_K,
) -> list[dict[str, Any]]:
    """Audit NDCG@K, Recall@K, and HitRate@K stratified by shopper prior activity tier."""
    ndcgs, recalls, hits = per_user_ndcg_and_recall_at_k(eval_users, recs_matrix, targets_dict, k=k)
    tiers = np.array([classify_user_activity_tier(int(user_history_counts[int(u)])) for u in eval_users])

    ordered_tiers = [
        "Cold (0 Prior)",
        "Light (1-2 Prior)",
        "Warm (3-9 Prior)",
        "Heavy (10+ Prior)",
    ]
    rows: list[dict[str, Any]] = []
    for tier in ordered_tiers:
        mask = tiers == tier
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        rows.append(
            {
                "model_name": model_name,
                "slice_dimension": "user_activity_tier",
                "slice_label": tier,
                "n_users": cnt,
                f"ndcg_at_{k}": round(float(np.mean(ndcgs[mask])), 5),
                f"recall_at_{k}": round(float(np.mean(recalls[mask])), 5),
                f"hit_rate_at_{k}": round(float(np.mean(hits[mask])), 5),
            }
        )
    return rows


def evaluate_item_tier_recall_slices(
    model_name: str,
    eval_users: np.ndarray,
    recs_matrix: np.ndarray,
    targets_dict: dict[int, set[int]],
    item_history_counts: np.ndarray,
    k: int = PRIMARY_K,
) -> list[dict[str, Any]]:
    """Measure Recall@K broken down by ground-truth item popularity tier (Cold, Long-Tail, Mid-Tail, Head)."""
    item_tiers = build_item_popularity_tiers(item_history_counts)
    tier_totals: dict[str, int] = {
        "Zero-History Cold": 0,
        "Long-Tail (Bottom 50%)": 0,
        "Mid-Tail (50-90%)": 0,
        "Head (Top 10%)": 0,
    }
    tier_hits: dict[str, int] = {key: 0 for key in tier_totals}

    for row_idx, u_raw in enumerate(eval_users):
        gt = targets_dict.get(int(u_raw))
        if not gt:
            continue
        rec_set = set(int(x) for x in recs_matrix[row_idx, :k])
        for gt_item in gt:
            t_lbl = str(item_tiers[gt_item])
            if t_lbl in tier_totals:
                tier_totals[t_lbl] += 1
                if gt_item in rec_set:
                    tier_hits[t_lbl] += 1

    rows: list[dict[str, Any]] = []
    for t_lbl, tot in tier_totals.items():
        if tot == 0:
            continue
        rows.append(
            {
                "model_name": model_name,
                "slice_dimension": "target_item_tier",
                "slice_label": t_lbl,
                "n_target_events": tot,
                f"item_recall_at_{k}": round(float(tier_hits[t_lbl]) / float(tot), 5),
            }
        )
    return rows

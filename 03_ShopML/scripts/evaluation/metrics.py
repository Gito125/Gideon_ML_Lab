# ==============================================================================
# FILE: scripts/evaluation/metrics.py
# PURPOSE: Top-K ranking evaluation metrics (NDCG@K, Recall@K, Precision@K,
#          MAP@K, HitRate@K, MRR@K) for New-Item Discovery and Repeat-Inclusive
# ==============================================================================

from __future__ import annotations

from typing import Any

import numpy as np

from scripts.config import K_VALUES, PRIMARY_K


def compute_ranking_metrics_at_ks(
    eval_users: np.ndarray,
    recs_matrix: np.ndarray,
    targets_dict: dict[int, set[int]],
    k_values: tuple[int, ...] = K_VALUES,
    prefix: str = "",
) -> dict[str, float]:
    """
    Compute mean Top-K ranking metrics across evaluated users.
    recs_matrix has shape (len(eval_users), max_k) containing ranked item_idx predictions.
    """
    max_k = max(k_values)
    if len(eval_users) == 0 or recs_matrix.shape[0] == 0:
        empty: dict[str, float] = {}
        for k in k_values:
            for m in ("ndcg", "recall", "precision", "map", "hit_rate", "mrr"):
                empty[f"{prefix}{m}_at_{k}"] = 0.0
        return empty

    discounts = 1.0 / np.log2(np.arange(2, max_k + 2, dtype=np.float64))
    ideal_cum_dcg = np.cumsum(discounts)

    acc: dict[str, list[float]] = {
        f"{prefix}{m}_at_{k}": []
        for k in k_values
        for m in ("ndcg", "recall", "precision", "map", "hit_rate", "mrr")
    }

    for row_idx, u_raw in enumerate(eval_users):
        u = int(u_raw)
        gt = targets_dict.get(u)
        if not gt:
            continue
        gt_len = len(gt)
        ranked = recs_matrix[row_idx, :max_k]
        hits = np.fromiter((1.0 if int(item) in gt else 0.0 for item in ranked), dtype=np.float64, count=max_k)
        cum_hits = np.cumsum(hits)

        for k in k_values:
            h_k = hits[:k]
            n_hits = float(cum_hits[k - 1])
            prec_k = n_hits / float(k)
            rec_k = n_hits / float(gt_len)
            hit_k = 1.0 if n_hits > 0.0 else 0.0

            if n_hits > 0.0:
                dcg_k = float(np.dot(h_k, discounts[:k]))
                idcg_k = float(ideal_cum_dcg[min(k, gt_len) - 1])
                ndcg_k = dcg_k / idcg_k if idcg_k > 0.0 else 0.0

                hit_positions = np.flatnonzero(h_k > 0.0)
                precisions_at_hits = cum_hits[hit_positions] / (hit_positions + 1.0)
                ap_k = float(np.sum(precisions_at_hits) / float(min(k, gt_len)))
                mrr_k = float(1.0 / float(hit_positions[0] + 1))
            else:
                ndcg_k = 0.0
                ap_k = 0.0
                mrr_k = 0.0

            acc[f"{prefix}ndcg_at_{k}"].append(ndcg_k)
            acc[f"{prefix}recall_at_{k}"].append(rec_k)
            acc[f"{prefix}precision_at_{k}"].append(prec_k)
            acc[f"{prefix}map_at_{k}"].append(ap_k)
            acc[f"{prefix}hit_rate_at_{k}"].append(hit_k)
            acc[f"{prefix}mrr_at_{k}"].append(mrr_k)

    return {
        key: round(float(np.mean(vals)), 5) if vals else 0.0
        for key, vals in acc.items()
    }


def per_user_ndcg_and_recall_at_k(
    eval_users: np.ndarray,
    recs_matrix: np.ndarray,
    targets_dict: dict[int, set[int]],
    k: int = PRIMARY_K,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-user (ndcg@k, recall@k, hit@k) arrays for slice & cold-start audits."""
    n = len(eval_users)
    ndcgs = np.zeros(n, dtype=np.float64)
    recalls = np.zeros(n, dtype=np.float64)
    hits_arr = np.zeros(n, dtype=np.float64)
    if n == 0:
        return ndcgs, recalls, hits_arr

    discounts = 1.0 / np.log2(np.arange(2, k + 2, dtype=np.float64))
    ideal_cum_dcg = np.cumsum(discounts)

    for i, u_raw in enumerate(eval_users):
        gt = targets_dict.get(int(u_raw))
        if not gt:
            continue
        ranked = recs_matrix[i, :k]
        h_k = np.fromiter((1.0 if int(it) in gt else 0.0 for it in ranked), dtype=np.float64, count=k)
        n_hits = float(np.sum(h_k))
        if n_hits > 0.0:
            hits_arr[i] = 1.0
            recalls[i] = n_hits / float(len(gt))
            dcg = float(np.dot(h_k, discounts))
            idcg = float(ideal_cum_dcg[min(k, len(gt)) - 1])
            ndcgs[i] = dcg / idcg if idcg > 0.0 else 0.0

    return ndcgs, recalls, hits_arr

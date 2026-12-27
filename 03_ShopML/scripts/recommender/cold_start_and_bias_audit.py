# ==============================================================================
# FILE: scripts/recommender/cold_start_and_bias_audit.py
# PURPOSE: Audit cold-start resilience (0-event, 1-2 event holdout, light, warm,
#          and heavy shoppers), target item popularity slices (Zero-History Cold,
#          Long-Tail, Mid-Tail, Head), and catalog popularity bias (Exposure Gini)
# ==============================================================================

from __future__ import annotations

from datetime import datetime, timezone
import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    COLD_START_AUDIT_CSV,
    COLD_START_AUDIT_JSON,
    COLD_START_INTERACTIONS_PARQUET,
    EVENT_VALUE_COL,
    ITEM_IDX_COL,
    PHASE_CONFIG,
    PRIMARY_K,
    RANDOM_SEED,
    TIMESTAMP_COL,
    ensure_project_dirs,
    model_artifact_path,
    phase_log_stem,
)
from scripts.evaluation.beyond_accuracy import (
    compute_beyond_accuracy_metrics,
    evaluate_item_tier_recall_slices,
    evaluate_user_activity_slices,
)
from scripts.evaluation.metrics import compute_ranking_metrics_at_ks
from scripts.evaluation.splits import build_ground_truth_window, load_temporal_split
from scripts.models.common import (
    BaseRecommender,
    GlobalPopularityRecommender,
    SvdMetadataProfileContentRecommender,
    load_feature_bundle,
)
from scripts.recommender.common import load_champion_or_best_bundle
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner


def _evaluate_dedicated_2event_cold_holdout(
    model_name: str,
    estimator: BaseRecommender,
    items_df: pd.DataFrame,
    feature_bundle: dict[str, Any],
    max_users: int = 400,
) -> dict[str, Any] | None:
    """
    Evaluate 2-interaction holdout shoppers excluded from the k-core active matrix:
    fold in interaction #1 as single-item seed history, predict interaction #2!
    """
    if not COLD_START_INTERACTIONS_PARQUET.exists():
        return None
    cold_df = pd.read_parquet(COLD_START_INTERACTIONS_PARQUET)
    cold_df = cold_df.loc[cold_df[ITEM_IDX_COL] >= 0].sort_values(TIMESTAMP_COL)
    if cold_df.empty:
        return None

    vc = cold_df["raw_user_id"].value_counts()
    two_event_users = vc.loc[vc >= 2].index.tolist()
    if not two_event_users:
        return None

    rng = np.random.default_rng(RANDOM_SEED)
    if len(two_event_users) > max_users:
        chosen = set(rng.choice(two_event_users, size=max_users, replace=False).tolist())
    else:
        chosen = set(two_event_users)

    sub = cold_df.loc[cold_df["raw_user_id"].isin(chosen)]
    eval_ids: list[int] = []
    targets: dict[int, set[int]] = {}
    recs_rows: list[np.ndarray] = []

    for pseudo_u, (_, grp) in enumerate(sub.groupby("raw_user_id", sort=False)):
        items_seq = grp[ITEM_IDX_COL].to_numpy(dtype=np.int32)
        vals_seq = grp[EVENT_VALUE_COL].to_numpy(dtype=np.float32)
        seed_item = int(items_seq[0])
        novel_targets = set(int(x) for x in items_seq[1:]) - {seed_item}
        if not novel_targets:
            continue

        scores = estimator.score_custom_session(
            seed_items=[(seed_item, float(vals_seq[0]))],
            feature_bundle=feature_bundle,
            items_df=items_df,
        ).copy()
        scores[seed_item] = -1e9
        top_k = np.argpartition(-scores, PRIMARY_K - 1)[:PRIMARY_K]
        top_k = top_k[np.argsort(-scores[top_k])]

        eval_ids.append(pseudo_u)
        targets[pseudo_u] = novel_targets
        recs_rows.append(top_k.astype(np.int32))

    if not eval_ids:
        return None

    eval_arr = np.asarray(eval_ids, dtype=np.int32)
    recs_mat = np.vstack(recs_rows)
    met = compute_ranking_metrics_at_ks(eval_arr, recs_mat, targets, k_values=(PRIMARY_K,))
    return {
        "model_name": model_name,
        "slice_dimension": "user_activity_tier",
        "slice_label": "Holdout 1-Seed Shoppers",
        "n_users": int(len(eval_arr)),
        "ndcg_at_10": met["ndcg_at_10"],
        "recall_at_10": met["recall_at_10"],
        "hit_rate_at_10": met["hit_rate_at_10"],
    }


def main() -> None:
    t0 = time.perf_counter()
    ensure_project_dirs()
    logger = get_file_logger(
        "cold_start_and_bias_audit",
        phase_log_stem("cold_start_and_bias_audit"),
    )

    print_banner(
        "03_ShopML: Cold-Start Resilience & Popularity Bias Audit",
        [
            f"Active Phase : {PHASE_CONFIG['name']}",
            f"Audit Output : {COLD_START_AUDIT_CSV.relative_to(PROJECT_ROOT)}",
        ],
    )

    split = load_temporal_split()
    feature_bundle = load_feature_bundle()
    test_gt = build_ground_truth_window(
        split.train_val_df,
        split.test_df,
        split.n_users,
        split.n_items,
        window_name="test",
    )

    # Assemble 4 contrasting model archetypes fitted on Train+Val
    pop_model = GlobalPopularityRecommender().fit(
        split.train_val_df, split.items_df, split.users_df, feature_bundle, split.val_cutoff_utc
    )
    content_model = SvdMetadataProfileContentRecommender(price_weight=0.10, pop_prior_weight=0.06).fit(
        split.train_val_df, split.items_df, split.users_df, feature_bundle, split.val_cutoff_utc
    )

    models_to_audit: list[tuple[str, BaseRecommender]] = [
        ("Global Popularity", pop_model),
        ("SVD Content Profile", content_model),
    ]

    pure_path = model_artifact_path("finalist_pure")
    if pure_path.exists():
        pure_b = joblib.load(pure_path)
        if pure_b["slug"] not in {"pop_global", "content_svd_profile"}:
            models_to_audit.append((f"Best Pure ({pure_b['display_name']})", pure_b["estimator"]))

    champ_b = load_champion_or_best_bundle()
    existing_names = {n for n, _ in models_to_audit}
    champ_label = f"Champion ({champ_b['display_name']})"
    if champ_label not in existing_names:
        models_to_audit.append((champ_label, champ_b["estimator"]))

    ordered_items = split.items_df.sort_values(ITEM_IDX_COL)
    is_cold_item_arr = ordered_items["is_cold_catalog_item"].to_numpy(dtype=bool)

    all_slice_rows: list[dict[str, Any]] = []
    bias_summary: list[dict[str, Any]] = []

    for label, est in models_to_audit:
        # 1. Active discovery users on Locked Test
        recs_disc = est.recommend_for_users(
            test_gt.eval_users_discovery,
            user_seen_items=test_gt.user_seen_items,
            k=PRIMARY_K,
            exclude_seen=True,
        )
        u_slices = evaluate_user_activity_slices(
            label,
            test_gt.eval_users_discovery,
            recs_disc,
            test_gt.discovery_targets,
            test_gt.user_history_counts,
            k=PRIMARY_K,
        )
        all_slice_rows.extend(u_slices)

        # 2. Temporal 0-prior-event cold users in Locked Test
        if len(test_gt.eval_users_cold_zero_hist) > 0:
            recs_zero = est.recommend_for_users(
                test_gt.eval_users_cold_zero_hist,
                user_seen_items={},
                k=PRIMARY_K,
                exclude_seen=False,
            )
            zero_slices = evaluate_user_activity_slices(
                label,
                test_gt.eval_users_cold_zero_hist,
                recs_zero,
                test_gt.cold_user_targets,
                test_gt.user_history_counts,
                k=PRIMARY_K,
            )
            all_slice_rows.extend(zero_slices)

        # 3. Dedicated 1-seed holdout shoppers from cold_start_interactions
        holdout_row = _evaluate_dedicated_2event_cold_holdout(
            label, est, ordered_items, feature_bundle
        )
        if holdout_row is not None:
            all_slice_rows.append(holdout_row)

        # 4. Ground-truth item popularity tier recall slices
        i_slices = evaluate_item_tier_recall_slices(
            label,
            test_gt.eval_users_discovery,
            recs_disc,
            test_gt.discovery_targets,
            test_gt.item_history_counts,
            k=PRIMARY_K,
        )
        all_slice_rows.extend(i_slices)

        # 5. Catalog exposure & popularity bias summary
        beyond = compute_beyond_accuracy_metrics(
            recs_disc,
            test_gt.item_history_counts,
            is_cold_item_arr,
            item_svd_embeddings=feature_bundle.get("item_svd_embeddings"),
            k=PRIMARY_K,
        )
        bias_summary.append({"model_name": label, **beyond})

    audit_df = pd.DataFrame(all_slice_rows)
    audit_df.to_csv(COLD_START_AUDIT_CSV, index=False)

    payload = {
        "phase": str(ACTIVE_PHASE),
        "phase_label": str(PHASE_CONFIG["short_label"]),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "exposure_and_bias_summary": bias_summary,
        "slice_rows": all_slice_rows,
    }
    COLD_START_AUDIT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Saved cold-start and bias audit to %s", COLD_START_AUDIT_CSV)

    table = make_table(
        f"Popularity Bias & Catalog Exposure Summary (Phase {ACTIVE_PHASE})",
        [
            ("Model Archetype", "left", "bold white"),
            ("Catalog Cov@10", "right", "cyan"),
            ("Exposure Gini", "right", "yellow"),
            ("Long-Tail Share", "right", "green"),
            ("Cold-Item Share", "right", "magenta"),
            ("Novelty (bits)", "right", "white"),
        ],
    )
    for row in bias_summary:
        table.add_row(
            str(row["model_name"]),
            f"{float(row['catalog_coverage_at_10']) * 100.0:.2f}%",
            f"{float(row['exposure_gini_at_10']):.4f}",
            f"{float(row['long_tail_share_at_10']) * 100.0:.2f}%",
            f"{float(row['cold_item_share_at_10']) * 100.0:.2f}%",
            f"{float(row['novelty_at_10']):.2f}",
        )
    console.print(table)
    console.print(
        f"[dim]Cold-start and popularity-bias audit completed in {time.perf_counter() - t0:.1f}s.[/dim]"
    )


if __name__ == "__main__":
    main()

# ==============================================================================
# FILE: scripts/models/content_based/train.py
# PURPOSE: Train & evaluate TF-IDF Cosine Item-kNN and SVD + Metadata User-Profile
#          content recommenders on Validation
# ==============================================================================

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    PHASE_CONFIG,
    ensure_project_dirs,
    phase_log_stem,
)
from scripts.evaluation.splits import build_ground_truth_window, load_temporal_split
from scripts.models.common import (
    BaseRecommender,
    SvdMetadataProfileContentRecommender,
    TfidfItemKnnContentRecommender,
    evaluate_recommender_on_window,
    load_feature_bundle,
    save_model_bundle,
    upsert_leaderboard_row,
)
from scripts.utils.logging_setup import log_experiment_metrics
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner


def _tune_content_model(
    cls: type[BaseRecommender],
    param_grid: list[dict[str, Any]],
    split: Any,
    val_gt: Any,
    feature_bundle: dict[str, Any],
    logger: Any,
) -> tuple[BaseRecommender, dict[str, Any], dict[str, Any], float]:
    best_model: BaseRecommender | None = None
    best_params: dict[str, Any] = {}
    best_metrics: dict[str, Any] = {}
    best_fit_sec = 0.0
    best_score = -1.0

    for params in param_grid:
        t0 = time.perf_counter()
        cand = cls(**params).fit(
            split.train_df,
            split.items_df,
            split.users_df,
            feature_bundle,
            split.train_cutoff_utc,
        )
        fit_sec = time.perf_counter() - t0
        metrics = evaluate_recommender_on_window(cand, split, val_gt, feature_bundle)
        log_experiment_metrics(logger, cand.slug, "val_grid", metrics, params)
        if float(metrics["ndcg_at_10"]) > best_score:
            best_score = float(metrics["ndcg_at_10"])
            best_model = cand
            best_params = params
            best_metrics = metrics
            best_fit_sec = fit_sec

    assert best_model is not None
    return best_model, best_params, best_metrics, best_fit_sec


def main() -> None:
    t0 = time.perf_counter()
    ensure_project_dirs()
    logger = get_file_logger("train_content_based", phase_log_stem("train_content_based"))

    print_banner(
        "03_ShopML: Content-Based Product Recommenders",
        [
            f"Active Phase : {PHASE_CONFIG['name']}",
            "Models       : TF-IDF Cosine Item-kNN, SVD & Metadata User-Profile",
        ],
    )

    split = load_temporal_split()
    feature_bundle = load_feature_bundle()
    val_gt = build_ground_truth_window(
        split.train_df,
        split.val_df,
        split.n_users,
        split.n_items,
        window_name="val",
    )

    specs: list[tuple[type[BaseRecommender], list[dict[str, Any]]]] = [
        (
            TfidfItemKnnContentRecommender,
            [{"top_neighbors": 40}, {"top_neighbors": 80}],
        ),
        (
            SvdMetadataProfileContentRecommender,
            [
                {"price_weight": 0.04, "pop_prior_weight": 0.02},
                {"price_weight": 0.10, "pop_prior_weight": 0.06},
                {"price_weight": 0.18, "pop_prior_weight": 0.12},
            ],
        ),
    ]

    rows: list[tuple[str, float, float, float, float]] = []
    for cls, grid in specs:
        model, best_params, val_metrics, fit_sec = _tune_content_model(
            cls, grid, split, val_gt, feature_bundle, logger
        )
        save_model_bundle(model, best_params, val_metrics, fit_sec)
        upsert_leaderboard_row(model, best_params, val_metrics, fit_sec)
        rows.append(
            (
                model.display_name,
                val_metrics["ndcg_at_10"],
                val_metrics["recall_at_10"],
                val_metrics["catalog_coverage_at_10"] * 100.0,
                val_metrics["cold_item_share_at_10"] * 100.0,
            )
        )

    table = make_table(
        f"Content-Based Validation Summary (Phase {ACTIVE_PHASE})",
        [
            ("Content Model", "left", "bold white"),
            ("Discovery NDCG@10", "right", "cyan"),
            ("Discovery Recall@10", "right", "green"),
            ("Catalog Cov@10", "right", "yellow"),
            ("Cold-Item Share@10", "right", "magenta"),
        ],
    )
    for name, ndcg, rec, cov, cold_sh in rows:
        table.add_row(name, f"{ndcg:.4f}", f"{rec:.4f}", f"{cov:.2f}%", f"{cold_sh:.2f}%")
    console.print(table)
    console.print(f"[dim]Content models trained in {time.perf_counter() - t0:.1f}s.[/dim]")


if __name__ == "__main__":
    main()

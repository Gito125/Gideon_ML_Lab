# ==============================================================================
# FILE: scripts/models/popularity/train.py
# PURPOSE: Train & evaluate 4 Popularity and Basket Co-Purchase baselines on
#          Validation (with optional --reset-leaderboard for the active phase)
# ==============================================================================

from __future__ import annotations

import argparse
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
    CoPurchaseBasketRecommender,
    GlobalPopularityRecommender,
    SegmentPricePopularityRecommender,
    TrendingPopularityRecommender,
    evaluate_recommender_on_window,
    load_feature_bundle,
    reset_active_phase_leaderboard,
    save_model_bundle,
    upsert_leaderboard_row,
)
from scripts.utils.logging_setup import log_experiment_metrics
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train popularity and basket baselines.")
    parser.add_argument(
        "--reset-leaderboard",
        action="store_true",
        help="Clear existing leaderboard rows for the active SHOP_PHASE before training.",
    )
    return parser.parse_args()


def _fit_and_select_best(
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
    args = parse_args()
    ensure_project_dirs()
    logger = get_file_logger("train_popularity", phase_log_stem("train_popularity"))

    if args.reset_leaderboard:
        reset_active_phase_leaderboard()
        logger.info("Reset leaderboard entries for Phase %s", ACTIVE_PHASE)

    print_banner(
        "03_ShopML: Popularity & Heuristic Baselines",
        [
            f"Active Phase       : {PHASE_CONFIG['name']}",
            f"Reset Leaderboard  : {args.reset_leaderboard}",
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
        (GlobalPopularityRecommender, [{}]),
        (
            TrendingPopularityRecommender,
            [{"half_life_days": 21.0}, {"half_life_days": 45.0}, {"half_life_days": 90.0}, {"half_life_days": 180.0}],
        ),
        (
            SegmentPricePopularityRecommender,
            [
                {"price_penalty": 0.35, "category_boost": 0.65},
                {"price_penalty": 0.70, "category_boost": 0.90},
            ],
        ),
        (
            CoPurchaseBasketRecommender,
            [
                {"top_neighbors": 80, "shrinkage": 5.0},
                {"top_neighbors": 80, "shrinkage": 15.0},
            ],
        ),
    ]

    summary_rows: list[tuple[str, float, float, float, float]] = []
    for cls, grid in specs:
        model, best_params, val_metrics, fit_sec = _fit_and_select_best(
            cls, grid, split, val_gt, feature_bundle, logger
        )
        save_model_bundle(model, best_params, val_metrics, fit_sec)
        upsert_leaderboard_row(model, best_params, val_metrics, fit_sec)
        summary_rows.append(
            (
                model.display_name,
                val_metrics["ndcg_at_10"],
                val_metrics["recall_at_10"],
                val_metrics["repeat_inclusive_ndcg_at_10"],
                val_metrics["catalog_coverage_at_10"] * 100.0,
            )
        )

    table = make_table(
        f"Validation Baselines Summary (Phase {ACTIVE_PHASE})",
        [
            ("Baseline Model", "left", "bold white"),
            ("Discovery NDCG@10", "right", "cyan"),
            ("Discovery Recall@10", "right", "green"),
            ("Repeat-Incl NDCG@10", "right", "yellow"),
            ("Catalog Cov@10", "right", "magenta"),
        ],
    )
    for name, ndcg, rec, rep_ndcg, cov in summary_rows:
        table.add_row(name, f"{ndcg:.4f}", f"{rec:.4f}", f"{rep_ndcg:.4f}", f"{cov:.2f}%")
    console.print(table)
    console.print(f"[dim]Popularity baselines trained in {time.perf_counter() - t0:.1f}s.[/dim]")


if __name__ == "__main__":
    main()

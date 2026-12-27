# ==============================================================================
# FILE: scripts/models/hybrid/train.py
# PURPOSE: Train Hybrid Recommenders (Convex Score Fusion + Two-Stage XGBoost
#          LTR Re-Ranker) on Validation, and with --evaluate-test execute the
#          Locked Test Finalist Showdown (Best Pure vs. Best Hybrid) and
#          20%-to-100% Interaction-History Learning Curve
# ==============================================================================

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    LEADERBOARD_CSV,
    LEARNING_CURVE_CSV,
    PHASE_CONFIG,
    TEST_FINALISTS_SUMMARY_JSON,
    TIMESTAMP_COL,
    ensure_project_dirs,
    phase_log_stem,
)
from scripts.evaluation.splits import build_ground_truth_window, load_temporal_split
from scripts.models.common import (
    GlobalPopularityRecommender,
    RankScoreFusionHybridRecommender,
    SvdMetadataProfileContentRecommender,
    TwoStageXGBoostHybridRecommender,
    evaluate_recommender_on_window,
    instantiate_recommender_by_slug,
    load_feature_bundle,
    save_model_bundle,
    upsert_leaderboard_row,
)
from scripts.utils.logging_setup import log_experiment_metrics
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train hybrid recommenders or run the Locked Test Finalist Showdown."
    )
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Refit Best Pure & Best Hybrid finalists on Train+Val, evaluate once on Locked Test, and run Learning Curve.",
    )
    return parser.parse_args()


def _train_validation_hybrids(logger: Any) -> None:
    t0 = time.perf_counter()
    print_banner(
        "03_ShopML: Hybrid Recommenders & Two-Stage XGBoost Re-Ranker",
        [
            f"Active Phase : {PHASE_CONFIG['name']}",
            "Models       : Convex Score Fusion, Two-Stage XGBoost Hybrid LTR",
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

    # 1. Tune Convex Score & Rank Fusion weights on Validation
    fusion_grid = [
        {"w_als": 0.36, "w_bm25": 0.34, "w_copurchase": 0.14, "w_content": 0.10, "w_trending": 0.06},
        {"w_als": 0.28, "w_bm25": 0.26, "w_copurchase": 0.14, "w_content": 0.24, "w_trending": 0.08},
        {"w_als": 0.22, "w_bm25": 0.22, "w_copurchase": 0.12, "w_content": 0.36, "w_trending": 0.08},
    ]
    t_f0 = time.perf_counter()
    base_fusion = RankScoreFusionHybridRecommender(**fusion_grid[0]).fit(
        split.train_df,
        split.items_df,
        split.users_df,
        feature_bundle,
        split.train_cutoff_utc,
    )
    base_fit_sec = time.perf_counter() - t_f0

    best_fusion_params = fusion_grid[0]
    best_fusion_metrics: dict[str, Any] = {}
    best_fusion_score = -1.0
    for params in fusion_grid:
        for k_attr, v_val in params.items():
            setattr(base_fusion, k_attr, float(v_val))
        metrics = evaluate_recommender_on_window(base_fusion, split, val_gt, feature_bundle)
        log_experiment_metrics(logger, base_fusion.slug, "val_grid", metrics, params)
        if float(metrics["ndcg_at_10"]) > best_fusion_score:
            best_fusion_score = float(metrics["ndcg_at_10"])
            best_fusion_params = dict(params)
            best_fusion_metrics = metrics

    for k_attr, v_val in best_fusion_params.items():
        setattr(base_fusion, k_attr, float(v_val))
    save_model_bundle(base_fusion, best_fusion_params, best_fusion_metrics, base_fit_sec)
    upsert_leaderboard_row(base_fusion, best_fusion_params, best_fusion_metrics, base_fit_sec)

    # 2. Train out-of-time Two-Stage XGBoost Hybrid LTR Re-Ranker
    ltr_grid = [
        {"n_estimators": 150, "max_depth": 4, "learning_rate": 0.05},
        {"n_estimators": 180, "max_depth": 5, "learning_rate": 0.05},
    ]
    best_ltr: TwoStageXGBoostHybridRecommender | None = None
    best_ltr_params: dict[str, Any] = {}
    best_ltr_metrics: dict[str, Any] = {}
    best_ltr_fit_sec = 0.0
    best_ltr_score = -1.0

    for params in ltr_grid:
        t_l0 = time.perf_counter()
        cand = TwoStageXGBoostHybridRecommender(**params).fit(
            split.train_df,
            split.items_df,
            split.users_df,
            feature_bundle,
            split.train_cutoff_utc,
        )
        fit_sec = time.perf_counter() - t_l0
        metrics = evaluate_recommender_on_window(cand, split, val_gt, feature_bundle)
        log_experiment_metrics(logger, cand.slug, "val_grid", metrics, params)
        if float(metrics["ndcg_at_10"]) > best_ltr_score:
            best_ltr_score = float(metrics["ndcg_at_10"])
            best_ltr = cand
            best_ltr_params = params
            best_ltr_metrics = metrics
            best_ltr_fit_sec = fit_sec

    assert best_ltr is not None
    save_model_bundle(
        best_ltr,
        best_ltr_params,
        best_ltr_metrics,
        best_ltr_fit_sec,
        extra_meta={"feature_importances": best_ltr.feature_importances_},
    )
    lb_df = upsert_leaderboard_row(best_ltr, best_ltr_params, best_ltr_metrics, best_ltr_fit_sec)

    phase_lb = lb_df.loc[lb_df["phase"] == str(ACTIVE_PHASE)].sort_values(
        "val_ndcg_at_10", ascending=False
    )
    table = make_table(
        f"Complete Validation Leaderboard (Phase {ACTIVE_PHASE})",
        [
            ("Rank", "right", "bold white"),
            ("Model", "left", "bold white"),
            ("Family", "left", "cyan"),
            ("Discovery NDCG@10", "right", "green"),
            ("Recall@10", "right", "yellow"),
            ("Repeat NDCG@10", "right", "white"),
            ("Coverage@10", "right", "magenta"),
        ],
    )
    for rank_idx, (_, row) in enumerate(phase_lb.iterrows(), start=1):
        table.add_row(
            str(rank_idx),
            str(row["display_name"]),
            str(row["family"]),
            f"{float(row['val_ndcg_at_10']):.4f}",
            f"{float(row['val_recall_at_10']):.4f}",
            f"{float(row['val_repeat_ndcg_at_10']):.4f}",
            f"{float(row['val_catalog_coverage_at_10']) * 100.0:.2f}%",
        )
    console.print(table)
    console.print(f"[dim]Hybrid training completed in {time.perf_counter() - t0:.1f}s.[/dim]")


def _run_locked_test_showdown_and_learning_curve(logger: Any) -> None:
    t0 = time.perf_counter()
    if not LEADERBOARD_CSV.exists():
        raise FileNotFoundError(
            f"Missing {LEADERBOARD_CSV}. Train validation models before running --evaluate-test."
        )

    lb_df = pd.read_csv(LEADERBOARD_CSV, dtype={"phase": str})
    phase_lb = lb_df.loc[lb_df["phase"] == str(ACTIVE_PHASE)].sort_values(
        "val_ndcg_at_10", ascending=False
    )
    if phase_lb.empty:
        raise RuntimeError(f"No Phase {ACTIVE_PHASE} rows found in {LEADERBOARD_CSV}.")

    pure_rows = phase_lb.loc[phase_lb["family"] != "hybrid"]
    hybrid_rows = phase_lb.loc[phase_lb["family"] == "hybrid"]
    if pure_rows.empty or hybrid_rows.empty:
        raise RuntimeError(
            "Both pure (non-hybrid) and hybrid models must be trained before --evaluate-test."
        )

    best_pure_row = pure_rows.iloc[0]
    best_hybrid_row = hybrid_rows.iloc[0]

    print_banner(
        "03_ShopML: Locked Test Finalist Showdown & Learning Curve",
        [
            f"Active Phase          : {PHASE_CONFIG['name']}",
            f"Best Pure Finalist    : {best_pure_row['display_name']} (Val NDCG@10 = {best_pure_row['val_ndcg_at_10']:.4f})",
            f"Best Hybrid Finalist  : {best_hybrid_row['display_name']} (Val NDCG@10 = {best_hybrid_row['val_ndcg_at_10']:.4f})",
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

    pure_params = json.loads(str(best_pure_row["params_json"])) if best_pure_row.get("params_json") else {}
    hybrid_params = json.loads(str(best_hybrid_row["params_json"])) if best_hybrid_row.get("params_json") else {}

    # Refit Reference Baseline + Two Principled Finalists on Train + Val
    t_b = time.perf_counter()
    pop_ref = GlobalPopularityRecommender().fit(
        split.train_val_df, split.items_df, split.users_df, feature_bundle, split.val_cutoff_utc
    )
    pop_fit_sec = time.perf_counter() - t_b
    pop_test_metrics = evaluate_recommender_on_window(pop_ref, split, test_gt, feature_bundle)

    t_p = time.perf_counter()
    pure_model = instantiate_recommender_by_slug(str(best_pure_row["slug"]), pure_params).fit(
        split.train_val_df, split.items_df, split.users_df, feature_bundle, split.val_cutoff_utc
    )
    pure_fit_sec = time.perf_counter() - t_p
    pure_test_metrics = evaluate_recommender_on_window(pure_model, split, test_gt, feature_bundle)

    t_h = time.perf_counter()
    hybrid_model = instantiate_recommender_by_slug(str(best_hybrid_row["slug"]), hybrid_params).fit(
        split.train_val_df, split.items_df, split.users_df, feature_bundle, split.val_cutoff_utc
    )
    hybrid_fit_sec = time.perf_counter() - t_h
    hybrid_test_metrics = evaluate_recommender_on_window(hybrid_model, split, test_gt, feature_bundle)

    # Also ensure we grab XGBoost LTR feature importances if trained
    ltr_importances: dict[str, float] = {}
    if isinstance(hybrid_model, TwoStageXGBoostHybridRecommender):
        ltr_importances = hybrid_model.feature_importances_
    else:
        xgb_ref = TwoStageXGBoostHybridRecommender(n_estimators=150, max_depth=4).fit(
            split.train_val_df, split.items_df, split.users_df, feature_bundle, split.val_cutoff_utc
        )
        ltr_importances = xgb_ref.feature_importances_

    if float(hybrid_test_metrics["ndcg_at_10"]) >= float(pure_test_metrics["ndcg_at_10"]):
        champion_model = hybrid_model
        champion_params = hybrid_params
        champion_metrics = hybrid_test_metrics
        champion_fit_sec = hybrid_fit_sec
        champion_role = "Best Hybrid Recommender"
    else:
        champion_model = pure_model
        champion_params = pure_params
        champion_metrics = pure_test_metrics
        champion_fit_sec = pure_fit_sec
        champion_role = "Best Pure Recommender"

    save_model_bundle(
        pure_model,
        pure_params,
        pure_test_metrics,
        pure_fit_sec,
        slug_override="finalist_pure",
        extra_meta={"split_evaluated": "locked_test"},
    )
    save_model_bundle(
        hybrid_model,
        hybrid_params,
        hybrid_test_metrics,
        hybrid_fit_sec,
        slug_override="finalist_hybrid",
        extra_meta={"split_evaluated": "locked_test", "feature_importances": ltr_importances},
    )
    champ_path = save_model_bundle(
        champion_model,
        champion_params,
        champion_metrics,
        champion_fit_sec,
        slug_override="champion",
        extra_meta={
            "split_evaluated": "locked_test",
            "champion_role": champion_role,
            "feature_importances": ltr_importances,
        },
    )

    log_experiment_metrics(logger, "baseline_pop_global", "locked_test", pop_test_metrics, {})
    log_experiment_metrics(logger, pure_model.slug, "locked_test", pure_test_metrics, pure_params)
    log_experiment_metrics(logger, hybrid_model.slug, "locked_test", hybrid_test_metrics, hybrid_params)

    # Run 20% -> 100% Chronological History Volume Learning Curve (most recent tail of Train+Val)
    fractions = [0.20, 0.40, 0.60, 0.80, 1.00]
    ordered_tv = split.train_val_df.sort_values([TIMESTAMP_COL, "interaction_id"], kind="mergesort")
    n_tv = len(ordered_tv)
    lc_rows: list[dict[str, Any]] = []

    for frac in fractions:
        keep_n = max(500, int(round(n_tv * frac)))
        sub_hist = ordered_tv.iloc[n_tv - keep_n :].copy()
        sub_gt = build_ground_truth_window(
            sub_hist,
            split.test_df,
            split.n_users,
            split.n_items,
            window_name=f"test_lc_{int(frac * 100)}",
        )
        # Keep evaluation target set fixed to full test_gt discovery users for strict apples-to-apples
        fixed_users = test_gt.eval_users_discovery
        fixed_targets = test_gt.discovery_targets

        for label, builder in [
            ("Global Popularity", lambda: GlobalPopularityRecommender()),
            (
                "SVD Content Profile",
                lambda: SvdMetadataProfileContentRecommender(price_weight=0.10, pop_prior_weight=0.06),
            ),
            (
                f"Best Pure ({pure_model.display_name})",
                lambda: instantiate_recommender_by_slug(pure_model.slug, pure_params),
            ),
            (
                f"Best Hybrid ({hybrid_model.display_name})",
                lambda: instantiate_recommender_by_slug(hybrid_model.slug, hybrid_params),
            ),
        ]:
            m_inst = builder().fit(
                sub_hist, split.items_df, split.users_df, feature_bundle, split.val_cutoff_utc
            )
            eval_gt = build_ground_truth_window(
                sub_hist, split.test_df, split.n_users, split.n_items, window_name="lc"
            )
            eval_gt.eval_users_discovery = fixed_users
            eval_gt.discovery_targets = fixed_targets
            m_res = evaluate_recommender_on_window(m_inst, split, eval_gt, feature_bundle)
            lc_rows.append(
                {
                    "phase": str(ACTIVE_PHASE),
                    "history_fraction": frac,
                    "history_events": int(len(sub_hist)),
                    "model_label": label,
                    "test_ndcg_at_10": m_res["ndcg_at_10"],
                    "test_recall_at_10": m_res["recall_at_10"],
                    "test_catalog_coverage_at_10": m_res["catalog_coverage_at_10"],
                }
            )

    pd.DataFrame(lc_rows).to_csv(LEARNING_CURVE_CSV, index=False)

    summary_payload = {
        "phase": str(ACTIVE_PHASE),
        "phase_name": str(PHASE_CONFIG["name"]),
        "phase_short_label": str(PHASE_CONFIG["short_label"]),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "champion_slug": champion_model.slug,
        "champion_display_name": champion_model.display_name,
        "champion_role": champion_role,
        "champion_artifact": str(champ_path.relative_to(PROJECT_ROOT)),
        "baseline_popularity_test": {
            "slug": pop_ref.slug,
            "display_name": pop_ref.display_name,
            "metrics": pop_test_metrics,
        },
        "best_pure_finalist": {
            "slug": pure_model.slug,
            "display_name": pure_model.display_name,
            "family": pure_model.family,
            "val_ndcg_at_10": float(best_pure_row["val_ndcg_at_10"]),
            "test_metrics": pure_test_metrics,
        },
        "best_hybrid_finalist": {
            "slug": hybrid_model.slug,
            "display_name": hybrid_model.display_name,
            "family": hybrid_model.family,
            "val_ndcg_at_10": float(best_hybrid_row["val_ndcg_at_10"]),
            "test_metrics": hybrid_test_metrics,
        },
        "ltr_feature_importances": ltr_importances,
    }
    TEST_FINALISTS_SUMMARY_JSON.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    table = make_table(
        f"Locked Test Finalist Showdown (Phase {ACTIVE_PHASE})",
        [
            ("Contender", "left", "bold white"),
            ("Model Name", "left", "cyan"),
            ("Test NDCG@10", "right", "green"),
            ("Test Recall@10", "right", "yellow"),
            ("Repeat NDCG@10", "right", "white"),
            ("Coverage@10", "right", "magenta"),
        ],
    )
    for role_lbl, disp, met in [
        ("Reference Baseline", pop_ref.display_name, pop_test_metrics),
        ("Best Pure Finalist", pure_model.display_name, pure_test_metrics),
        ("Best Hybrid Finalist", hybrid_model.display_name, hybrid_test_metrics),
    ]:
        table.add_row(
            role_lbl,
            disp,
            f"{met['ndcg_at_10']:.4f}",
            f"{met['recall_at_10']:.4f}",
            f"{met['repeat_inclusive_ndcg_at_10']:.4f}",
            f"{met['catalog_coverage_at_10'] * 100.0:.2f}%",
        )
    console.print(table)
    console.print(
        f"[bold green]Crowned Phase {ACTIVE_PHASE} Test Champion:[/bold green] "
        f"[bold white]{champion_model.display_name}[/bold white] "
        f"(Test Discovery NDCG@10 = {champion_metrics['ndcg_at_10']:.4f}) in {time.perf_counter() - t0:.1f}s."
    )


def main() -> None:
    args = parse_args()
    ensure_project_dirs()
    logger = get_file_logger("train_hybrid", phase_log_stem("train_hybrid"))
    if args.evaluate_test:
        _run_locked_test_showdown_and_learning_curve(logger)
    else:
        _train_validation_hybrids(logger)


if __name__ == "__main__":
    main()

# ==============================================================================
# FILE: scripts/visualization/03_plot_model_comparison.py
# PURPOSE: Validation Model Comparison Visuals (Charts 08-10):
#          08 Validation Leaderboard (Discovery NDCG@10 vs. Repeat-Inclusive NDCG@10)
#          09 Accuracy (Discovery NDCG@10) vs. Catalog Coverage@10 Pareto Frontier
#          10 Top-K Ranking Sensitivity Curves across K = 5, 10, 20
# ==============================================================================

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib

from scripts.config import (
    ACTIVE_PHASE,
    LEADERBOARD_CSV,
    PHASE_CONFIG,
    PHASE_VISUALIZATIONS_DIR,
    ensure_project_dirs,
    model_artifact_path,
    phase_log_stem,
)
from scripts.evaluation.metrics import compute_ranking_metrics_at_ks
from scripts.evaluation.splits import build_ground_truth_window, load_temporal_split
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner
from scripts.visualization.viz_style import (
    AMBER_COLOR,
    CHARCOAL,
    CRIMSON_COLOR,
    FAMILY_LABELS,
    FAMILY_PALETTE,
    NAVY_COLOR,
    TEAL_COLOR,
    add_header_and_footer,
    apply_pub_style,
    save_fig,
    style_bar_axes,
)


def _plot_08_val_leaderboard(phase_lb: pd.DataFrame, out_dir: Path, logger: Any) -> Path:
    ordered = phase_lb.sort_values("val_ndcg_at_10", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(ordered))
    colors = [FAMILY_PALETTE.get(str(f), NAVY_COLOR) for f in ordered["family"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 6.8), sharey=True)
    fig.subplots_adjust(top=0.79, bottom=0.13, left=0.23, right=0.96, wspace=0.13)
    style_bar_axes(ax1, "horizontal")
    style_bar_axes(ax2, "horizontal")

    b1 = ax1.barh(y_pos, ordered["val_ndcg_at_10"], color=colors, height=0.64, edgecolor="white")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(ordered["display_name"].tolist(), fontsize=9.2)
    max_d = max(0.01, float(np.max(ordered["val_ndcg_at_10"].to_numpy(dtype=float))))
    ax1.set_xlim(0, max_d * 1.22)
    ax1.set_xlabel("Validation New-Item Discovery NDCG@10 (Primary)")
    ax1.set_title("Primary Metric: New-Item Discovery NDCG@10", pad=10)
    for rect in b1:
        v = float(rect.get_width())
        ax1.text(v + max_d * 0.016, rect.get_y() + rect.get_height() / 2.0, f"{v:.4f}", va="center", fontsize=8.2, color=CHARCOAL)

    b2 = ax2.barh(y_pos, ordered["val_repeat_ndcg_at_10"], color=colors, height=0.64, edgecolor="white", alpha=0.88)
    max_r = max(0.01, float(np.max(ordered["val_repeat_ndcg_at_10"].to_numpy(dtype=float))))
    ax2.set_xlim(0, max_r * 1.22)
    ax2.set_xlabel("Validation Repeat-Inclusive NDCG@10 (Secondary)")
    ax2.set_title("Secondary Metric: All Next Interactions (Incl. Repeats)", pad=10)
    for rect in b2:
        v = float(rect.get_width())
        ax2.text(v + max_r * 0.016, rect.get_y() + rect.get_height() / 2.0, f"{v:.4f}", va="center", fontsize=8.2, color=CHARCOAL)

    legend_handles = [
        Patch(facecolor=col, edgecolor="white", label=FAMILY_LABELS[fam])
        for fam, col in FAMILY_PALETTE.items()
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.56, 0.885), ncol=4, frameon=True)

    add_header_and_footer(
        fig,
        f"Validation Leaderboard Across All 13 Recommendation Models | {PHASE_CONFIG['short_label']}",
        "Models ranked by New-Item Discovery NDCG@10 (masking prior history) alongside Repeat-Inclusive NDCG@10",
    )
    return save_fig(fig, out_dir / "08_validation_model_leaderboard.png", logger=logger)


def _plot_09_accuracy_coverage_pareto(phase_lb: pd.DataFrame, out_dir: Path, logger: Any) -> Path:
    df = phase_lb.copy()
    df["cov_pct"] = df["val_catalog_coverage_at_10"] * 100.0

    # Identify non-dominated Pareto frontier on (cov_pct, val_ndcg_at_10)
    pareto_pts: list[tuple[float, float]] = []
    sorted_by_cov = df.sort_values("cov_pct", ascending=False)
    best_ndcg_so_far = -1.0
    for _, r in sorted_by_cov.iterrows():
        nd = float(np.asarray(r["val_ndcg_at_10"]).item())
        cv = float(np.asarray(r["cov_pct"]).item())
        if nd >= best_ndcg_so_far:
            pareto_pts.append((cv, nd))
            best_ndcg_so_far = nd
    pareto_pts.sort(key=lambda t: t[0])

    fig, ax = plt.subplots(figsize=(11.8, 6.2))
    fig.subplots_adjust(top=0.80, bottom=0.14, left=0.09, right=0.96)

    for fam, col in FAMILY_PALETTE.items():
        sub = df.loc[df["family"] == fam]
        if sub.empty:
            continue
        ax.scatter(
            sub["cov_pct"],
            sub["val_ndcg_at_10"],
            s=115,
            color=col,
            edgecolors="white",
            linewidth=1.1,
            label=FAMILY_LABELS[fam],
            zorder=4,
        )

    if len(pareto_pts) >= 2:
        px, py = zip(*pareto_pts)
        ax.plot(px, py, color=TEAL_COLOR, linestyle="--", linewidth=1.6, alpha=0.75, label="Accuracy-Coverage Pareto Frontier", zorder=3)

    max_x = max(5.0, float(np.max(df["cov_pct"].to_numpy(dtype=float))))
    max_y = max(0.01, float(np.max(df["val_ndcg_at_10"].to_numpy(dtype=float))))
    ax.set_xlim(-max_x * 0.10, max_x * 1.26)
    ax.set_ylim(0, max_y * 1.22)

    # Greedy normalized repulsion placer so clustered scatter labels do not collide
    candidate_offsets = [
        (8, 7, "left"),
        (8, -11, "left"),
        (-8, 8, "right"),
        (-8, -12, "right"),
        (10, 16, "left"),
        (10, -20, "left"),
        (-10, 17, "right"),
        (0, 14, "center"),
    ]
    placed_norm: list[tuple[float, float]] = []
    ordered_lbl = df.sort_values("val_ndcg_at_10", ascending=False).reset_index(drop=True)
    for _, r in ordered_lbl.iterrows():
        x_val = float(np.asarray(r["cov_pct"]).item())
        y_val = float(np.asarray(r["val_ndcg_at_10"]).item())
        xn = x_val / max_x
        yn = y_val / max_y

        best_cand = candidate_offsets[0]
        best_clearance = -1.0
        for dx, dy, ha_align in candidate_offsets:
            shift_x = (dx / 320.0) + (0.08 if ha_align == "left" else (-0.08 if ha_align == "right" else 0.0))
            shift_y = dy / 210.0
            cx, cy = xn + shift_x, yn + shift_y
            if cx < -0.04 or cx > 1.18 or cy < 0.02 or cy > 1.16:
                continue
            if not placed_norm:
                best_cand = (dx, dy, ha_align)
                break
            min_dist = min(
                ((cx - px) / 1.5) ** 2 + ((cy - py) * 2.2) ** 2
                for px, py in placed_norm
            )
            if min_dist > best_clearance:
                best_clearance = min_dist
                best_cand = (dx, dy, ha_align)

        dx_f, dy_f, ha_f = best_cand
        placed_norm.append(
            (
                xn + (dx_f / 320.0) + (0.08 if ha_f == "left" else (-0.08 if ha_f == "right" else 0.0)),
                yn + (dy_f / 210.0),
            )
        )
        ax.annotate(
            str(r["display_name"]),
            (x_val, y_val),
            xytext=(dx_f, dy_f),
            textcoords="offset points",
            ha=ha_f,
            fontsize=8.1,
            color=CHARCOAL,
            arrowprops={"arrowstyle": "-", "color": "#CBD5E1", "lw": 0.7},
        )

    ax.set_xlabel("Validation Catalog Coverage@10 (% of Total Catalog Recommended)")
    ax.set_ylabel("Validation New-Item Discovery NDCG@10")
    ax.set_title("Recommendation Accuracy vs. Catalog Exposure Diversity Tradeoff", loc="left")
    ax.legend(loc="lower right")

    add_header_and_footer(
        fig,
        f"Accuracy vs. Catalog Coverage Pareto Frontier | {PHASE_CONFIG['short_label']}",
        "Global popularity concentrates exposure on a handful of head products, while personalized CF, Content, and Hybrid expand catalog reach",
    )
    return save_fig(fig, out_dir / "09_accuracy_vs_coverage_pareto.png", logger=logger)


def _plot_10_topk_curves(phase_lb: pd.DataFrame, out_dir: Path, logger: Any) -> Path:
    split = load_temporal_split()
    val_gt = build_ground_truth_window(
        split.train_df, split.val_df, split.n_users, split.n_items, window_name="val"
    )

    # Pick top representative from each of the 4 model families
    reps: list[tuple[str, str, str]] = []
    for fam, col in [
        ("popularity", CRIMSON_COLOR),
        ("content_based", AMBER_COLOR),
        ("collaborative_filtering", NAVY_COLOR),
        ("hybrid", TEAL_COLOR),
    ]:
        sub = phase_lb.loc[phase_lb["family"] == fam].sort_values("val_ndcg_at_10", ascending=False)
        if not sub.empty:
            reps.append((str(sub.iloc[0]["slug"]), str(sub.iloc[0]["display_name"]), col))

    ks = (1, 3, 5, 10, 15, 20)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.7))
    fig.subplots_adjust(top=0.79, bottom=0.14, left=0.08, right=0.96, wspace=0.22)

    for slug, disp, col in reps:
        p = model_artifact_path(slug)
        if not p.exists():
            continue
        bundle = joblib.load(p)
        est = bundle["estimator"]
        recs = est.recommend_for_users(
            val_gt.eval_users_discovery,
            user_seen_items=val_gt.user_seen_items,
            k=max(ks),
            exclude_seen=True,
        )
        m_ks = compute_ranking_metrics_at_ks(
            val_gt.eval_users_discovery, recs, val_gt.discovery_targets, k_values=ks
        )
        ndcg_vals = [m_ks[f"ndcg_at_{k}"] for k in ks]
        rec_vals = [m_ks[f"recall_at_{k}"] for k in ks]
        ax1.plot(ks, ndcg_vals, marker="o", linewidth=2.1, color=col, label=disp)
        ax2.plot(ks, rec_vals, marker="s", linewidth=2.1, color=col, label=disp)

    ax1.set_xticks(list(ks))
    ax1.set_xlabel("Slate Cutoff K")
    ax1.set_ylabel("Validation Discovery NDCG@K")
    ax1.set_title("Discovery NDCG@K Across Top-K Cutoffs")
    ax1.legend(loc="lower right")

    ax2.set_xticks(list(ks))
    ax2.set_xlabel("Slate Cutoff K")
    ax2.set_ylabel("Validation Discovery Recall@K")
    ax2.set_title("Discovery Recall@K Across Top-K Cutoffs")
    ax2.legend(loc="lower right")

    add_header_and_footer(
        fig,
        f"Top-K Slate Sensitivity Across Model Families | {PHASE_CONFIG['short_label']}",
        "Best model from each family evaluated across cutoff depths K = 1, 3, 5, 10, 15, and 20 on Validation",
    )
    return save_fig(fig, out_dir / "10_topk_ranking_sensitivity.png", logger=logger)


def main() -> None:
    t0 = time.perf_counter()
    ensure_project_dirs()
    apply_pub_style()
    logger = get_file_logger(
        "03_plot_model_comparison",
        phase_log_stem("03_plot_model_comparison"),
    )

    if not LEADERBOARD_CSV.exists():
        raise FileNotFoundError(f"Missing {LEADERBOARD_CSV}. Train validation models first.")

    lb_df = pd.read_csv(LEADERBOARD_CSV, dtype={"phase": str})
    phase_lb = lb_df.loc[lb_df["phase"] == str(ACTIVE_PHASE)].copy()
    if phase_lb.empty:
        raise RuntimeError(f"No Phase {ACTIVE_PHASE} rows in {LEADERBOARD_CSV}.")

    print_banner(
        "03_ShopML: Validation Model Comparison Figures (Charts 08-10)",
        [
            f"Active Phase : {PHASE_CONFIG['name']}",
            f"Models Found : {len(phase_lb)}",
        ],
    )

    saved = [
        _plot_08_val_leaderboard(phase_lb, PHASE_VISUALIZATIONS_DIR, logger),
        _plot_09_accuracy_coverage_pareto(phase_lb, PHASE_VISUALIZATIONS_DIR, logger),
        _plot_10_topk_curves(phase_lb, PHASE_VISUALIZATIONS_DIR, logger),
    ]

    table = make_table(
        f"Exported Validation Comparison Figures (Phase {ACTIVE_PHASE})",
        [("Chart File", "left", "bold white"), ("Size (KB)", "right", "green")],
    )
    for p in saved:
        table.add_row(str(p.relative_to(PROJECT_ROOT)), f"{p.stat().st_size / 1024.0:.1f}")
    console.print(table)
    console.print(f"[dim]Validation charts rendered in {time.perf_counter() - t0:.1f}s.[/dim]")


if __name__ == "__main__":
    main()

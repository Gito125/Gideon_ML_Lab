# ==============================================================================
# FILE: scripts/visualization/05_plot_cold_start_and_bias.py
# PURPOSE: Cold-Start Resilience & Popularity Bias Visuals (Charts 13-15):
#          13 Shopper Prior-Activity Tier NDCG@10 (Cold/1-Seed to Heavy)
#          14 Ground-Truth Item Popularity Tier Recall@10 (Cold/Long-Tail to Head)
#          15 Catalog Exposure Bias (1 - Exposure Gini vs. Novelty & Long-Tail Share)
# ==============================================================================

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    COLD_START_AUDIT_CSV,
    COLD_START_AUDIT_JSON,
    PHASE_CONFIG,
    PHASE_VISUALIZATIONS_DIR,
    ensure_project_dirs,
    phase_log_stem,
)
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner
from scripts.visualization.viz_style import (
    AMBER_COLOR,
    CHARCOAL,
    CRIMSON_COLOR,
    NAVY_COLOR,
    PLUM_COLOR,
    TEAL_COLOR,
    add_header_and_footer,
    apply_pub_style,
    save_fig,
    style_bar_axes,
)


def _model_colors(models: list[str]) -> dict[str, str]:
    seq = [CRIMSON_COLOR, AMBER_COLOR, NAVY_COLOR, TEAL_COLOR, PLUM_COLOR]
    return {m: seq[i % len(seq)] for i, m in enumerate(models)}


def _plot_13_user_activity_slices(audit_df: pd.DataFrame, out_dir: Path, logger: Any) -> Path:
    u_df = audit_df.loc[audit_df["slice_dimension"] == "user_activity_tier"].copy()
    tier_order = [
        "Cold (0 Prior)",
        "Holdout 1-Seed Shoppers",
        "Light (1-2 Prior)",
        "Warm (3-9 Prior)",
        "Heavy (10+ Prior)",
    ]
    present_tiers = [t for t in tier_order if t in set(u_df["slice_label"].tolist())]
    models = u_df["model_name"].unique().tolist()
    m_cols = _model_colors(models)

    fig, ax = plt.subplots(figsize=(12.6, 5.9))
    fig.subplots_adjust(top=0.79, bottom=0.14, left=0.08, right=0.96)
    style_bar_axes(ax, "vertical")

    x = np.arange(len(present_tiers))
    n_m = max(1, len(models))
    width = min(0.20, 0.76 / n_m)
    offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * width

    max_y = 0.02
    for idx, m_name in enumerate(models):
        sub = u_df.loc[u_df["model_name"] == m_name].set_index("slice_label")
        vals = [float(sub.loc[t, "ndcg_at_10"]) if t in sub.index else 0.0 for t in present_tiers]
        max_y = max(max_y, max(vals) if vals else 0.0)
        bars = ax.bar(x + offsets[idx], vals, width=width, color=m_cols[m_name], edgecolor="white", label=m_name)
        for rect in bars:
            v = float(rect.get_height())
            if v > 0:
                ax.text(
                    rect.get_x() + rect.get_width() / 2.0,
                    v + max_y * 0.015,
                    f"{v:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    color=CHARCOAL,
                )

    ax.set_xticks(x)
    ax.set_xticklabels(present_tiers)
    ax.set_ylim(0, max_y * 1.24)
    ax.set_ylabel("Locked Test NDCG@10")
    ax.set_xlabel("Shopper Historical Interaction Depth")
    ax.set_title("Recommendation Accuracy Stratified by Shopper Cold-Start vs. Warm Depth", pad=10)
    ax.legend(loc="upper left", ncol=min(4, len(models)))

    add_header_and_footer(
        fig,
        f"Shopper Cold-Start and Activity-Depth Slice Audit | {PHASE_CONFIG['short_label']}",
        "Evaluates 0-prior temporal cold users, 1-seed holdout shoppers, and active light/warm/heavy cohorts on Locked Test",
    )
    return save_fig(fig, out_dir / "13_user_cold_start_activity_slices.png", logger=logger)


def _plot_14_item_tier_recall(audit_df: pd.DataFrame, out_dir: Path, logger: Any) -> Path:
    i_df = audit_df.loc[audit_df["slice_dimension"] == "target_item_tier"].copy()
    tier_order = [
        "Zero-History Cold",
        "Long-Tail (Bottom 50%)",
        "Mid-Tail (50-90%)",
        "Head (Top 10%)",
    ]
    present_tiers = [t for t in tier_order if t in set(i_df["slice_label"].tolist())]
    models = i_df["model_name"].unique().tolist()
    m_cols = _model_colors(models)

    fig, ax = plt.subplots(figsize=(12.4, 5.8))
    fig.subplots_adjust(top=0.79, bottom=0.14, left=0.08, right=0.96)
    style_bar_axes(ax, "vertical")

    x = np.arange(len(present_tiers))
    n_m = max(1, len(models))
    width = min(0.20, 0.76 / n_m)
    offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * width

    max_y = 0.02
    for idx, m_name in enumerate(models):
        sub = i_df.loc[i_df["model_name"] == m_name].set_index("slice_label")
        vals = [float(sub.loc[t, "item_recall_at_10"]) * 100.0 if t in sub.index else 0.0 for t in present_tiers]
        max_y = max(max_y, max(vals) if vals else 0.0)
        bars = ax.bar(x + offsets[idx], vals, width=width, color=m_cols[m_name], edgecolor="white", label=m_name)
        for rect in bars:
            v = float(rect.get_height())
            if v > 0.01:
                ax.text(
                    rect.get_x() + rect.get_width() / 2.0,
                    v + max_y * 0.015,
                    f"{v:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                    color=CHARCOAL,
                )

    ax.set_xticks(x)
    ax.set_xticklabels(present_tiers)
    ax.set_ylim(0, max_y * 1.24)
    ax.set_ylabel("Ground-Truth Item Recall@10 (%)")
    ax.set_xlabel("Target Product Historical Popularity Tier")
    ax.set_title("Recall@10 Across Cold, Long-Tail, Mid-Tail, and Head Products", pad=10)
    ax.legend(loc="upper left", ncol=min(4, len(models)))

    add_header_and_footer(
        fig,
        f"Product Long-Tail and Cold-Catalog Discovery Audit | {PHASE_CONFIG['short_label']}",
        "Popularity baselines recover only head bestsellers, while content and hybrid models lift mid-tail and long-tail discovery",
    )
    return save_fig(fig, out_dir / "14_item_popularity_tier_recall.png", logger=logger)


def _plot_15_exposure_bias_and_novelty(bias_rows: list[dict[str, Any]], out_dir: Path, logger: Any) -> Path:
    bdf = pd.DataFrame(bias_rows)
    models = bdf["model_name"].tolist()
    m_cols = [ _model_colors(models)[m] for m in models ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.7), sharey=True)
    fig.subplots_adjust(top=0.79, bottom=0.14, left=0.22, right=0.96, wspace=0.15)
    style_bar_axes(ax1, "horizontal")
    style_bar_axes(ax2, "horizontal")

    y_pos = np.arange(len(bdf))
    # Lower Exposure Gini = less popularity monopoly
    b1 = ax1.barh(y_pos, bdf["exposure_gini_at_10"], color=m_cols, height=0.56, edgecolor="white")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(models, fontsize=9.2)
    ax1.set_xlim(0, 1.12)
    ax1.set_xlabel("Catalog Exposure Gini@10 (Lower = Less Popularity Monopoly)")
    ax1.set_title("Catalog Popularity Bias (Exposure Gini)")
    for rect in b1:
        w = float(rect.get_width())
        ax1.text(w + 0.018, rect.get_y() + rect.get_height() / 2.0, f"{w:.3f}", va="center", fontsize=8.4, color=CHARCOAL)

    b2 = ax2.barh(y_pos, bdf["novelty_at_10"], color=m_cols, height=0.56, edgecolor="white")
    max_nov = max(1.0, float(np.max(bdf["novelty_at_10"].to_numpy(dtype=float))))
    ax2.set_xlim(0, max_nov * 1.18)
    ax2.set_xlabel("Mean Self-Information Novelty@10 in Bits (Higher = More Novel)")
    ax2.set_title("Recommendation Novelty & Discovery Depth")
    for rect in b2:
        w = float(rect.get_width())
        ax2.text(w + max_nov * 0.018, rect.get_y() + rect.get_height() / 2.0, f"{w:.2f} bits", va="center", fontsize=8.4, color=CHARCOAL)

    add_header_and_footer(
        fig,
        f"Popularity Concentration vs. Self-Information Novelty | {PHASE_CONFIG['short_label']}",
        "Auditing whether recommendations monopolize a narrow set of head items or surface diverse catalog inventory",
    )
    return save_fig(fig, out_dir / "15_popularity_bias_and_novelty.png", logger=logger)


def main() -> None:
    t0 = time.perf_counter()
    ensure_project_dirs()
    apply_pub_style()
    logger = get_file_logger(
        "05_plot_cold_start_and_bias",
        phase_log_stem("05_plot_cold_start_and_bias"),
    )

    for p in (COLD_START_AUDIT_CSV, COLD_START_AUDIT_JSON):
        if not p.exists():
            raise FileNotFoundError(
                f"Missing {p}. Run scripts/recommender/cold_start_and_bias_audit.py first."
            )

    audit_df = pd.read_csv(COLD_START_AUDIT_CSV)
    payload = json.loads(COLD_START_AUDIT_JSON.read_text(encoding="utf-8"))

    print_banner(
        "03_ShopML: Cold-Start & Popularity-Bias Figures (Charts 13-15)",
        [
            f"Active Phase : {PHASE_CONFIG['name']}",
            f"Output Dir   : {PHASE_VISUALIZATIONS_DIR.relative_to(PROJECT_ROOT)}",
        ],
    )

    saved = [
        _plot_13_user_activity_slices(audit_df, PHASE_VISUALIZATIONS_DIR, logger),
        _plot_14_item_tier_recall(audit_df, PHASE_VISUALIZATIONS_DIR, logger),
        _plot_15_exposure_bias_and_novelty(
            payload["exposure_and_bias_summary"], PHASE_VISUALIZATIONS_DIR, logger
        ),
    ]

    table = make_table(
        f"Exported Cold-Start & Bias Figures (Phase {ACTIVE_PHASE})",
        [("Chart File", "left", "bold white"), ("Size (KB)", "right", "green")],
    )
    for p in saved:
        table.add_row(str(p.relative_to(PROJECT_ROOT)), f"{p.stat().st_size / 1024.0:.1f}")
    console.print(table)
    console.print(f"[dim]Cold-start & bias charts rendered in {time.perf_counter() - t0:.1f}s.[/dim]")


if __name__ == "__main__":
    main()

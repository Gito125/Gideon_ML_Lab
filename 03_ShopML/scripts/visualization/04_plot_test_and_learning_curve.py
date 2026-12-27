# ==============================================================================
# FILE: scripts/visualization/04_plot_test_and_learning_curve.py
# PURPOSE: Locked Test Finalist Showdown & Learning Curve Visuals (Charts 11-12):
#          11 Locked Test Finalist Showdown + XGBoost LTR Feature Importances
#          12 20% to 100% Historical Interaction-Volume Learning Curve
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
    LEARNING_CURVE_CSV,
    PHASE_CONFIG,
    PHASE_VISUALIZATIONS_DIR,
    TEST_FINALISTS_SUMMARY_JSON,
    ensure_project_dirs,
    phase_log_stem,
)
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner
from scripts.visualization.viz_style import (
    AMBER_COLOR,
    CHARCOAL,
    CRIMSON_COLOR,
    NAVY_COLOR,
    TEAL_COLOR,
    add_header_and_footer,
    apply_pub_style,
    pretty_feature_name,
    save_fig,
    style_bar_axes,
)


def _plot_11_test_showdown_and_ltr_drivers(summary: dict[str, Any], out_dir: Path, logger: Any) -> Path:
    pop_m = summary["baseline_popularity_test"]["metrics"]
    pure_m = summary["best_pure_finalist"]["test_metrics"]
    hyb_m = summary["best_hybrid_finalist"]["test_metrics"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 6.2))
    fig.subplots_adjust(top=0.79, bottom=0.14, left=0.06, right=0.96, wspace=0.54)

    metric_keys = ["ndcg_at_10", "recall_at_10", "hit_rate_at_10", "repeat_inclusive_ndcg_at_10"]
    metric_labels = ["Discovery\nNDCG@10", "Discovery\nRecall@10", "Discovery\nHitRate@10", "Repeat-Incl\nNDCG@10"]

    x = np.arange(len(metric_keys))
    width = 0.25
    contenders = [
        ("Global Popularity", pop_m, CRIMSON_COLOR, -width),
        (f"Pure: {summary['best_pure_finalist']['display_name'][:32]}", pure_m, NAVY_COLOR, 0.0),
        (f"Hybrid: {summary['best_hybrid_finalist']['display_name'][:32]}", hyb_m, TEAL_COLOR, width),
    ]

    max_v = 0.05
    for label, met, col, offset in contenders:
        vals = [float(met[k]) for k in metric_keys]
        max_v = max(max_v, max(vals))
        bars = ax1.bar(x + offset, vals, width=width, color=col, edgecolor="white", label=label)
        for rect in bars:
            h = float(rect.get_height())
            ax1.text(
                rect.get_x() + rect.get_width() / 2.0,
                h + max_v * 0.015,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                color=CHARCOAL,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(metric_labels)
    ax1.set_ylim(0, max_v * 1.22)
    ax1.set_ylabel("Locked Test Metric Score")
    ax1.set_title("Locked Test Showdown: Baseline vs. Finalists", pad=10)
    ax1.legend(loc="upper left", fontsize=8.3)
    style_bar_axes(ax1, "vertical")

    # Right Panel: Top-12 Stage-2 XGBoost LTR Feature Importances
    imp_dict: dict[str, float] = summary.get("ltr_feature_importances") or {}
    imp_pairs = sorted(imp_dict.items(), key=lambda kv: kv[1], reverse=True)[:12][::-1]
    style_bar_axes(ax2, "horizontal")
    if imp_pairs:
        f_labels = [pretty_feature_name(k) for k, _ in imp_pairs]
        f_vals = [float(v) for _, v in imp_pairs]
        y_pos = np.arange(len(f_labels))
        bars2 = ax2.barh(y_pos, f_vals, color=TEAL_COLOR, height=0.62, edgecolor="white")
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(f_labels, fontsize=8.6)
        max_imp = max(1e-4, max(f_vals))
        ax2.set_xlim(0, max_imp * 1.20)
        for rect in bars2:
            w = float(rect.get_width())
            ax2.text(
                w + max_imp * 0.018,
                rect.get_y() + rect.get_height() / 2.0,
                f"{w:.3f}",
                va="center",
                fontsize=8.0,
                color=CHARCOAL,
            )
    ax2.set_xlabel("Relative Gain Importance in XGBoost Re-Ranker")
    ax2.set_title("Top-12 Stage-2 Hybrid Re-Ranker Signal Drivers", pad=10)

    add_header_and_footer(
        fig,
        f"Locked Test Finalist Showdown and Hybrid Re-Ranker Drivers | {PHASE_CONFIG['short_label']}",
        f"Crowned Phase {ACTIVE_PHASE} Test Champion: {summary['champion_display_name']} "
        f"({summary['champion_role']})",
    )
    return save_fig(fig, out_dir / "11_locked_test_finalist_showdown.png", logger=logger)


def _plot_12_learning_curve(lc_df: pd.DataFrame, out_dir: Path, logger: Any) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 6.0))
    fig.subplots_adjust(top=0.77, bottom=0.14, left=0.08, right=0.96, wspace=0.22)

    models = lc_df["model_label"].unique().tolist()
    palette_seq = [CRIMSON_COLOR, AMBER_COLOR, NAVY_COLOR, TEAL_COLOR]
    markers = ["o", "^", "s", "D"]
    handles: list[Any] = []

    for idx, m_lbl in enumerate(models):
        sub = lc_df.loc[lc_df["model_label"] == m_lbl].sort_values("history_fraction")
        pct_x = sub["history_fraction"] * 100.0
        col = palette_seq[idx % len(palette_seq)]
        mk = markers[idx % len(markers)]
        (line_h,) = ax1.plot(pct_x, sub["test_ndcg_at_10"], marker=mk, linewidth=2.2, color=col, label=m_lbl)
        handles.append(line_h)
        ax2.plot(
            pct_x,
            sub["test_catalog_coverage_at_10"] * 100.0,
            marker=mk,
            linewidth=2.2,
            color=col,
            label=m_lbl,
        )

    ax1.set_xticks([20, 40, 60, 80, 100])
    ax1.set_xlabel("Historical Training Window Fraction Retained (%)")
    ax1.set_ylabel("Locked Test Discovery NDCG@10")
    ax1.set_title("Ranking Accuracy Scaling With Historical Data", pad=10)

    ax2.set_xticks([20, 40, 60, 80, 100])
    ax2.set_xlabel("Historical Training Window Fraction Retained (%)")
    ax2.set_ylabel("Locked Test Catalog Coverage@10 (%)")
    ax2.set_title("Catalog Coverage Scaling With Historical Data", pad=10)

    fig.legend(
        handles,
        models,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.885),
        ncol=min(4, len(models)),
        frameon=True,
        fontsize=8.5,
    )

    add_header_and_footer(
        fig,
        f"Historical Interaction-Volume Learning Curve | {PHASE_CONFIG['short_label']}",
        "Models refit on the most recent 20%, 40%, 60%, 80%, and 100% of Train+Val events and evaluated on fixed Locked Test users",
    )
    return save_fig(fig, out_dir / "12_interaction_volume_learning_curve.png", logger=logger)


def main() -> None:
    t0 = time.perf_counter()
    ensure_project_dirs()
    apply_pub_style()
    logger = get_file_logger(
        "04_plot_test_and_learning_curve",
        phase_log_stem("04_plot_test_and_learning_curve"),
    )

    for p in (TEST_FINALISTS_SUMMARY_JSON, LEARNING_CURVE_CSV):
        if not p.exists():
            raise FileNotFoundError(
                f"Missing {p}. Run 'scripts/models/hybrid/train.py --evaluate-test' first."
            )

    summary = json.loads(TEST_FINALISTS_SUMMARY_JSON.read_text(encoding="utf-8"))
    lc_df = pd.read_csv(LEARNING_CURVE_CSV)

    print_banner(
        "03_ShopML: Locked Test Showdown & Learning Curve Figures (Charts 11-12)",
        [
            f"Active Phase   : {PHASE_CONFIG['name']}",
            f"Test Champion  : {summary['champion_display_name']}",
        ],
    )

    saved = [
        _plot_11_test_showdown_and_ltr_drivers(summary, PHASE_VISUALIZATIONS_DIR, logger),
        _plot_12_learning_curve(lc_df, PHASE_VISUALIZATIONS_DIR, logger),
    ]

    table = make_table(
        f"Exported Locked Test Figures (Phase {ACTIVE_PHASE})",
        [("Chart File", "left", "bold white"), ("Size (KB)", "right", "green")],
    )
    for p in saved:
        table.add_row(str(p.relative_to(PROJECT_ROOT)), f"{p.stat().st_size / 1024.0:.1f}")
    console.print(table)
    console.print(f"[dim]Test & learning curve charts rendered in {time.perf_counter() - t0:.1f}s.[/dim]")


if __name__ == "__main__":
    main()

# ==============================================================================
# FILE: scripts/visualization/07_plot_phase_comparison.py
# PURPOSE: Cross-Phase E-Commerce Regime Benchmark comparing Phase 1 (Dense
#          Basket & Repeat Retail II) vs. Phase 2 (Sparse Amazon 2023 Catalog)
#          (Charts 17-18 in visualizations/cross_phase/ + Markdown summary report)
# ==============================================================================

from __future__ import annotations

import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    CROSS_PHASE_VISUALIZATIONS_DIR,
    GENERATED_REPORTS_DIR,
    LEADERBOARD_CSV,
    PHASE_SPECS,
    RECOMMENDER_DISCLAIMER,
    ensure_project_dirs,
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
    save_fig,
    style_bar_axes,
)


def _collect_test_summaries() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for p_key in sorted(PHASE_SPECS.keys()):
        p = GENERATED_REPORTS_DIR / f"test_finalists_summary_phase{p_key}.json"
        if p.exists():
            out.append(json.loads(p.read_text(encoding="utf-8")))
    return out


def _plot_17_cross_phase_val_models(lb_df: pd.DataFrame, out_dir: Path, logger: Any) -> Path:
    phases_present = sorted(lb_df["phase"].astype(str).unique().tolist())
    mean_series = pd.Series(lb_df.groupby("display_name")["val_ndcg_at_10"].mean())
    mean_order = [str(idx) for idx in mean_series.sort_values(ascending=True).index.tolist()]
    y_pos = np.arange(len(mean_order))
    phase_colors = {"1": NAVY_COLOR, "2": TEAL_COLOR, "3": AMBER_COLOR}

    fig_h = 7.6 if len(phases_present) >= 3 else 6.8
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, fig_h), sharey=True)
    fig.subplots_adjust(top=0.79, bottom=0.12, left=0.23, right=0.96, wspace=0.14)
    style_bar_axes(ax1, "horizontal")
    style_bar_axes(ax2, "horizontal")

    if len(phases_present) == 1:
        offsets = [0.0]
        bar_h = 0.56
    elif len(phases_present) == 2:
        offsets = [0.19, -0.19]
        bar_h = 0.35
    else:
        offsets = [0.25, 0.0, -0.25]
        bar_h = 0.23

    handles: list[Any] = []
    labels: list[str] = []
    max_ndcg = max(0.02, float(np.max(lb_df["val_ndcg_at_10"].to_numpy(dtype=float))))
    max_cov = max(5.0, float(np.max(lb_df["val_catalog_coverage_at_10"].to_numpy(dtype=float)) * 100.0))

    for idx, p_key in enumerate(phases_present):
        sub = lb_df.loc[lb_df["phase"].astype(str) == p_key].set_index("display_name")
        ndcg_vals = [float(sub.loc[m, "val_ndcg_at_10"]) if m in sub.index else 0.0 for m in mean_order]
        cov_vals = [
            float(sub.loc[m, "val_catalog_coverage_at_10"]) * 100.0 if m in sub.index else 0.0
            for m in mean_order
        ]
        p_lbl = str(PHASE_SPECS[p_key]["short_label"])
        col = phase_colors.get(p_key, AMBER_COLOR)

        b1 = ax1.barh(y_pos + offsets[idx], ndcg_vals, height=bar_h, color=col, edgecolor="white", label=p_lbl)
        b2 = ax2.barh(y_pos + offsets[idx], cov_vals, height=bar_h, color=col, edgecolor="white", label=p_lbl)
        handles.append(b1[0])
        labels.append(p_lbl)

        for rect, v in zip(b1, ndcg_vals):
            if v > 0:
                ax1.text(v + max_ndcg * 0.015, rect.get_y() + rect.get_height() / 2.0, f"{v:.4f}", va="center", fontsize=7.8, color=CHARCOAL)
        for rect, v in zip(b2, cov_vals):
            if v > 0:
                ax2.text(v + max_cov * 0.015, rect.get_y() + rect.get_height() / 2.0, f"{v:.1f}%", va="center", fontsize=7.8, color=CHARCOAL)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(mean_order, fontsize=9.1)
    ax1.set_xlim(0, max_ndcg * 1.25)
    ax1.set_xlabel("Validation New-Item Discovery NDCG@10")
    ax1.set_title("Validation Discovery NDCG@10 by Regime", pad=10)

    ax2.set_xlim(0, max_cov * 1.25)
    ax2.set_xlabel("Validation Catalog Coverage@10 (%)")
    ax2.set_title("Catalog Coverage@10 Across Regimes", pad=10)

    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.56, 0.885), ncol=len(labels), frameon=True)
    phase_list_txt = " | ".join(str(PHASE_SPECS[p]["short_label"]) for p in phases_present if p in PHASE_SPECS)
    add_header_and_footer(
        fig,
        "Cross-Phase Validation Benchmark: Dense Basket Retail vs. Sparse Marketplace Catalogs",
        f"Comparing all 13 models across active regimes: {phase_list_txt}",
        footer=f"Source: UCI ID 502 & UCSD Amazon 2023 | Gideon ML Lab: 03_ShopML Cross-Phase Summary | {RECOMMENDER_DISCLAIMER}",
    )
    return save_fig(fig, out_dir / "17_cross_phase_validation_families.png", logger=logger)


def _plot_18_cross_phase_test_finalists(summaries: list[dict[str, Any]], out_dir: Path, logger: Any) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.9))
    fig.subplots_adjust(top=0.79, bottom=0.14, left=0.08, right=0.96, wspace=0.22)
    style_bar_axes(ax1, "vertical")
    style_bar_axes(ax2, "vertical")

    x = np.arange(len(summaries))
    p_labels = [str(s["phase_short_label"]) for s in summaries]
    width = 0.24

    roles = [
        ("Global Popularity", lambda s: s["baseline_popularity_test"]["metrics"], CRIMSON_COLOR, -width),
        ("Best Pure Finalist", lambda s: s["best_pure_finalist"]["test_metrics"], NAVY_COLOR, 0.0),
        ("Best Hybrid Finalist", lambda s: s["best_hybrid_finalist"]["test_metrics"], TEAL_COLOR, width),
    ]

    max_ndcg = 0.02
    for lbl, getter, col, off in roles:
        vals = [float(getter(s)["ndcg_at_10"]) for s in summaries]
        max_ndcg = max(max_ndcg, max(vals) if vals else 0.0)
        bars = ax1.bar(x + off, vals, width=width, color=col, edgecolor="white", label=lbl)
        for rect in bars:
            v = float(rect.get_height())
            ax1.text(rect.get_x() + rect.get_width() / 2.0, v + max_ndcg * 0.018, f"{v:.4f}", ha="center", va="bottom", fontsize=8.0, color=CHARCOAL)

    ax1.set_xticks(x)
    ax1.set_xticklabels(p_labels)
    ax1.set_ylim(0, max_ndcg * 1.24)
    ax1.set_ylabel("Locked Test Discovery NDCG@10")
    ax1.set_title("Locked Test Finalist Showdown by Phase", pad=10)
    ax1.legend(loc="upper right")

    # Right panel: Relative Lift (%) over Global Popularity on Locked Test NDCG@10
    pure_lifts = []
    hyb_lifts = []
    for s in summaries:
        base_v = max(1e-6, float(s["baseline_popularity_test"]["metrics"]["ndcg_at_10"]))
        p_v = float(s["best_pure_finalist"]["test_metrics"]["ndcg_at_10"])
        h_v = float(s["best_hybrid_finalist"]["test_metrics"]["ndcg_at_10"])
        pure_lifts.append((p_v - base_v) / base_v * 100.0)
        hyb_lifts.append((h_v - base_v) / base_v * 100.0)

    max_lift = max(10.0, max(pure_lifts + hyb_lifts))
    min_lift = min(0.0, min(pure_lifts + hyb_lifts))
    b_p = ax2.bar(x - 0.16, pure_lifts, width=0.30, color=NAVY_COLOR, edgecolor="white", label="Best Pure Lift vs. Pop (%)")
    b_h = ax2.bar(x + 0.16, hyb_lifts, width=0.30, color=TEAL_COLOR, edgecolor="white", label="Best Hybrid Lift vs. Pop (%)")
    ax2.axhline(0.0, color=CHARCOAL, linewidth=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(p_labels)
    ax2.set_ylim(min_lift * 1.15, max_lift * 1.24)
    ax2.set_ylabel("Relative Test NDCG@10 Lift Over Popularity (%)")
    ax2.set_title("Personalization & Hybrid Lift Over Global Popularity", pad=10)
    ax2.legend(loc="upper left")

    for bars in (b_p, b_h):
        for rect in bars:
            v = float(rect.get_height())
            y_txt = v + max_lift * 0.02 if v >= 0 else v - max_lift * 0.06
            ax2.text(rect.get_x() + rect.get_width() / 2.0, y_txt, f"{v:+.1f}%", ha="center", va="bottom", fontsize=8.3, color=CHARCOAL)

    add_header_and_footer(
        fig,
        "Cross-Phase Locked Test Showdown and Personalization Gain",
        "Quantifying how collaborative filtering, content metadata, and two-stage hybrid re-ranking beat popularity across regimes",
        footer=f"Source: UCI ID 502 & UCSD Amazon 2023 | Gideon ML Lab: 03_ShopML Cross-Phase Summary | {RECOMMENDER_DISCLAIMER}",
    )
    return save_fig(fig, out_dir / "18_cross_phase_test_finalists_and_lift.png", logger=logger)


def _write_cross_phase_markdown(lb_df: pd.DataFrame, summaries: list[dict[str, Any]]) -> Path:
    report_path = GENERATED_REPORTS_DIR / "cross_phase_comparison_report.md"
    lines = [
        "# Cross-Phase E-Commerce Recommendation Benchmark Report",
        "",
        f"Generated UTC: {datetime.now(UTC).isoformat()}",
        "",
        "## 1. Locked Test Finalist Showdown Across E-Commerce Regimes",
        "",
        "| Phase | Champion Model | Role | Pop Baseline NDCG@10 | Best Pure NDCG@10 | Best Hybrid NDCG@10 | Champion Coverage@10 |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for s in summaries:
        pop_nd = float(s["baseline_popularity_test"]["metrics"]["ndcg_at_10"])
        pure_nd = float(s["best_pure_finalist"]["test_metrics"]["ndcg_at_10"])
        hyb_nd = float(s["best_hybrid_finalist"]["test_metrics"]["ndcg_at_10"])
        champ_cov = (
            float(s["best_hybrid_finalist"]["test_metrics"]["catalog_coverage_at_10"])
            if s["champion_role"] == "Best Hybrid Recommender"
            else float(s["best_pure_finalist"]["test_metrics"]["catalog_coverage_at_10"])
        ) * 100.0
        lines.append(
            f"| {s['phase_short_label']} | {s['champion_display_name']} | {s['champion_role']} | "
            f"{pop_nd:.4f} | {pure_nd:.4f} | {hyb_nd:.4f} | {champ_cov:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 2. Regime Takeaways",
            "",
            "- Phase 1 (UCI Online Retail II) captures dense repeat-customer giftware baskets where item-to-item collaborative overlap and basket co-occurrence provide strong collaborative signal, and repeat-inclusive metrics run substantially higher than strict new-item discovery.",
            "- Phase 2 (UCSD Amazon Reviews 2023 All_Beauty) tests high-sparsity marketplace discovery (>99.9% sparsity with rich product text, brand, category, and price attributes), where content representations and two-stage hybrid re-ranking expand catalog coverage and rescue cold/long-tail discovery.",
            "- Phase 3 (UCSD Amazon Reviews 2023 Appliances, 2019-2023 5-Year Window) scales up to ~2.13M raw reviews across ~94k appliance products and parts, testing modern multi-year catalog turnover and structured brand/model/part metadata matching at 2x to 3x volume.",
            f"- Scope Note: {RECOMMENDER_DISCLAIMER}",
            "",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def main() -> None:
    t0 = time.perf_counter()
    ensure_project_dirs()
    apply_pub_style()
    logger = get_file_logger("07_plot_phase_comparison", "07_plot_phase_comparison_cross_phase")

    if not LEADERBOARD_CSV.exists():
        raise FileNotFoundError(f"Missing {LEADERBOARD_CSV}. Train at least one phase first.")

    lb_df = pd.read_csv(LEADERBOARD_CSV, dtype={"phase": str})
    summaries = _collect_test_summaries()

    print_banner(
        "03_ShopML: Cross-Phase Regime Benchmark (Charts 17-18)",
        [
            f"Phases in Leaderboard : {sorted(lb_df['phase'].unique().tolist())}",
            f"Locked Test Summaries : {len(summaries)}",
            f"Output Dir            : {CROSS_PHASE_VISUALIZATIONS_DIR.relative_to(PROJECT_ROOT)}",
        ],
    )

    saved: list[Path] = [_plot_17_cross_phase_val_models(lb_df, CROSS_PHASE_VISUALIZATIONS_DIR, logger)]
    if summaries:
        saved.append(_plot_18_cross_phase_test_finalists(summaries, CROSS_PHASE_VISUALIZATIONS_DIR, logger))
        md_path = _write_cross_phase_markdown(lb_df, summaries)
        logger.info("Wrote cross-phase report to %s", md_path)

    table = make_table(
        "Exported Cross-Phase Benchmark Figures",
        [("Chart File", "left", "bold white"), ("Size (KB)", "right", "green")],
    )
    for p in saved:
        table.add_row(str(p.relative_to(PROJECT_ROOT)), f"{p.stat().st_size / 1024.0:.1f}")
    console.print(table)
    console.print(f"[dim]Cross-phase comparison completed in {time.perf_counter() - t0:.1f}s.[/dim]")


if __name__ == "__main__":
    main()

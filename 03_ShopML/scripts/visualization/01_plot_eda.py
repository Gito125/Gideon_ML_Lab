# ==============================================================================
# FILE: scripts/visualization/01_plot_eda.py
# PURPOSE: Exploratory Data Analysis figures (Charts 01-04 in visualizations/phase{N}/):
#          01 Monthly interaction timeline & split cutoffs
#          02 Item popularity Lorenz concentration & long-tail decay
#          03 Shopper activity tiers & cold-start cohort comparison
#          04 Catalog unit price & basket/rating distributions
# ==============================================================================

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    COLD_START_INTERACTIONS_PARQUET,
    ITEM_IDX_COL,
    PHASE_CONFIG,
    PHASE_VISUALIZATIONS_DIR,
    STAGING_INTERACTIONS_PARQUET,
    TIMESTAMP_COL,
    USER_IDX_COL,
    ensure_project_dirs,
    phase_log_stem,
)
from scripts.data_processing import __init__ as _dp_init  # noqa: F401
from scripts.evaluation.splits import load_temporal_split
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner
from scripts.visualization.viz_style import (
    AMBER_COLOR,
    CHARCOAL,
    CRIMSON_COLOR,
    MUTED_GRAY,
    NAVY_COLOR,
    PLUM_COLOR,
    TEAL_COLOR,
    add_header_and_footer,
    apply_pub_style,
    save_fig,
    style_bar_axes,
)


def _compute_gini(counts: np.ndarray) -> float:
    arr = np.sort(np.asarray(counts, dtype=np.float64))
    arr = arr[arr > 0]
    if arr.size <= 1:
        return 0.0
    n = arr.size
    cum = np.cumsum(arr)
    return float((n + 1.0 - 2.0 * np.sum(cum) / cum[-1]) / n)


def _plot_01_timeline(split: Any, out_dir: Path, logger: Any) -> Path:
    df = split.interactions_df.copy()
    df["month"] = df[TIMESTAMP_COL].dt.tz_localize(None).dt.to_period("M").dt.to_timestamp()
    monthly = (
        df.groupby("month", as_index=False)
        .agg(events=(ITEM_IDX_COL, "count"), active_users=(USER_IDX_COL, "nunique"))
        .sort_values("month")
    )

    # Trim extreme sparse early historical tail in Phase 2 for crisp visual legibility (>98% of volume)
    if len(monthly) > 48:
        cum_share = monthly["events"].cumsum() / max(1, monthly["events"].sum())
        monthly = monthly.loc[cum_share >= 0.01].copy()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.6, 6.8), sharex=True)
    fig.subplots_adjust(top=0.82, bottom=0.12, left=0.09, right=0.96, hspace=0.22)

    ax1.plot(monthly["month"], monthly["events"], color=NAVY_COLOR, linewidth=2.1, label="Monthly Interactions")
    ax1.fill_between(monthly["month"], monthly["events"], color=NAVY_COLOR, alpha=0.12)
    ax1.set_ylabel("Interaction Count")
    ax1.set_title("Monthly Clean Interaction Volume and Chronological Evaluation Cutoffs", loc="left")

    ax2.plot(monthly["month"], monthly["active_users"], color=TEAL_COLOR, linewidth=2.0, label="Active Unique Shoppers")
    ax2.fill_between(monthly["month"], monthly["active_users"], color=TEAL_COLOR, alpha=0.12)
    ax2.set_ylabel("Unique Shoppers")
    ax2.set_xlabel("Calendar Month")
    ax2.set_title("Monthly Active Shopper Participation", loc="left")

    t_cut = split.train_cutoff_utc.tz_localize(None)
    v_cut = split.val_cutoff_utc.tz_localize(None)
    for ax in (ax1, ax2):
        ax.axvline(t_cut, color=AMBER_COLOR, linestyle="--", linewidth=1.5, label="Train / Val Cutoff (70%)")
        ax.axvline(v_cut, color=CRIMSON_COLOR, linestyle="-.", linewidth=1.5, label="Val / Locked Test Cutoff (85%)")

    ax1.legend(loc="upper left", ncol=3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    add_header_and_footer(
        fig,
        f"Temporal Interaction Dynamics and Chronological Split Design | {PHASE_CONFIG['short_label']}",
        f"Strict forward-in-time cutoffs prevent future popularity leakage: Train ({len(split.train_df):,}) | "
        f"Validation ({len(split.val_df):,}) | Locked Test ({len(split.test_df):,})",
    )
    return save_fig(fig, out_dir / "01_monthly_interaction_timeline.png", logger=logger)


def _plot_02_lorenz_and_long_tail(split: Any, out_dir: Path, logger: Any) -> Path:
    item_counts = split.interactions_df[ITEM_IDX_COL].value_counts().to_numpy(dtype=np.float64)
    sorted_asc = np.sort(item_counts)
    sorted_desc = sorted_asc[::-1]
    gini = _compute_gini(sorted_asc)

    n = len(sorted_asc)
    x_pop = np.concatenate([[0.0], np.arange(1, n + 1) / float(n)]) * 100.0
    y_vol = np.concatenate([[0.0], np.cumsum(sorted_asc) / float(sorted_asc.sum())]) * 100.0

    top10_share = float(sorted_desc[: max(1, int(0.10 * n))].sum() / sorted_desc.sum() * 100.0)
    top20_share = float(sorted_desc[: max(1, int(0.20 * n))].sum() / sorted_desc.sum() * 100.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.8))
    fig.subplots_adjust(top=0.80, bottom=0.14, left=0.07, right=0.96, wspace=0.22)

    ax1.plot(x_pop, y_vol, color=NAVY_COLOR, linewidth=2.3, label=f"Catalog Lorenz Curve (Gini = {gini:.3f})")
    ax1.plot([0, 100], [0, 100], color=MUTED_GRAY, linestyle="--", linewidth=1.2, label="Uniform Exposure Line")
    ax1.fill_between(x_pop, y_vol, x_pop, color=NAVY_COLOR, alpha=0.10)
    ax1.set_xlim(0, 100)
    ax1.set_ylim(0, 100)
    ax1.set_xlabel("Cumulative Share of Active Products (%)")
    ax1.set_ylabel("Cumulative Share of Interactions (%)")
    ax1.set_title("Product Popularity Concentration (Lorenz Curve)")
    ax1.legend(loc="upper left")
    ax1.text(
        6.0,
        72.0,
        f"Top 10% products: {top10_share:.1f}% of volume\nTop 20% products: {top20_share:.1f}% of volume",
        fontsize=9.2,
        color=CHARCOAL,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )

    ranks = np.arange(1, len(sorted_desc) + 1)
    ax2.plot(ranks, sorted_desc, color=CRIMSON_COLOR, linewidth=2.0)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.axvline(max(1, int(0.10 * n)), color=AMBER_COLOR, linestyle="--", linewidth=1.4, label="Head (Top 10% Cutoff)")
    ax2.axvline(max(1, int(0.50 * n)), color=TEAL_COLOR, linestyle=":", linewidth=1.5, label="Long-Tail (Bottom 50% Cutoff)")
    ax2.set_xlabel("Product Popularity Rank (Log Scale)")
    ax2.set_ylabel("Interaction Count per Product (Log Scale)")
    ax2.set_title("Heavy-Tailed Rank-Frequency Decay")
    ax2.legend(loc="upper right")

    add_header_and_footer(
        fig,
        f"Heavy-Tailed Product Popularity and Long-Tail Sparsity | {PHASE_CONFIG['short_label']}",
        f"Active interacted catalog: {n:,} products plus {int(split.items_df['is_cold_catalog_item'].sum()):,} "
        "zero-history cold catalog items reserved for content discovery",
    )
    return save_fig(fig, out_dir / "02_item_popularity_lorenz_curve.png", logger=logger)


def _plot_03_shopper_activity_and_cohorts(split: Any, out_dir: Path, logger: Any) -> Path:
    u_counts = split.users_df["total_clean_events"].to_numpy(dtype=np.int32)
    cold_users = 0
    cold_events = 0
    if COLD_START_INTERACTIONS_PARQUET.exists():
        cdf = pd.read_parquet(COLD_START_INTERACTIONS_PARQUET)
        cold_users = int(cdf["raw_user_id"].nunique())
        cold_events = int(len(cdf))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.7))
    fig.subplots_adjust(top=0.80, bottom=0.14, left=0.08, right=0.96, wspace=0.24)

    clipped = np.clip(u_counts, 3, int(np.percentile(u_counts, 97)))
    ax1.hist(clipped, bins=28, color=NAVY_COLOR, edgecolor="white", alpha=0.90)
    med_ev = float(np.median(u_counts))
    p90_ev = float(np.percentile(u_counts, 90))
    ax1.axvline(med_ev, color=AMBER_COLOR, linestyle="--", linewidth=1.7, label=f"Median: {med_ev:.0f} events")
    ax1.axvline(p90_ev, color=CRIMSON_COLOR, linestyle="-.", linewidth=1.6, label=f"90th Pct: {p90_ev:.0f} events")
    ax1.set_xlabel("Clean Interactions per Active Shopper (Clipped at 97th Percentile)")
    ax1.set_ylabel("Number of Active Shoppers")
    ax1.set_title("Active Evaluation Core: Shopper Depth Distribution")
    ax1.legend(loc="upper right")
    style_bar_axes(ax1, "vertical")

    cohort_labels = ["Active Core\n(Users >= 3 Events)", "Cold-Start Holdout\n(Users 1-2 Events)"]
    user_totals = [len(split.users_df), cold_users]
    event_totals = [len(split.interactions_df), cold_events]

    x = np.arange(len(cohort_labels))
    width = 0.34
    b1 = ax2.bar(x - width / 2, user_totals, width=width, color=NAVY_COLOR, label="Unique Shoppers")
    b2 = ax2.bar(x + width / 2, event_totals, width=width, color=TEAL_COLOR, label="Total Events")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cohort_labels)
    ax2.set_ylabel("Count (Log Scale)")
    ax2.set_yscale("log")
    ax2.set_title("Active Core vs. Cold-Start Holdout Scale")
    ax2.legend(loc="upper right")
    style_bar_axes(ax2, "vertical")

    for bars in (b1, b2):
        for rect in bars:
            val = int(rect.get_height())
            if val > 0:
                ax2.text(
                    rect.get_x() + rect.get_width() / 2.0,
                    val * 1.12,
                    f"{val:,}",
                    ha="center",
                    va="bottom",
                    fontsize=8.3,
                    color=CHARCOAL,
                )

    add_header_and_footer(
        fig,
        f"Shopper Engagement Depth and Cold-Start Cohort Architecture | {PHASE_CONFIG['short_label']}",
        "Active core shoppers enable leak-free temporal personalization while 1-2 event shoppers remain preserved for cold-start auditing",
    )
    return save_fig(fig, out_dir / "03_shopper_activity_and_sparsity.png", logger=logger)


def _plot_04_price_and_signal_distributions(split: Any, out_dir: Path, logger: Any) -> Path:
    prices = pd.to_numeric(split.items_df["unit_price"], errors="coerce").dropna()
    prices = prices.loc[prices > 0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.7))
    fig.subplots_adjust(top=0.80, bottom=0.14, left=0.08, right=0.96, wspace=0.24)

    cur = PHASE_CONFIG["currency_label"]
    if not prices.empty:
        p_cap = float(np.percentile(prices, 96))
        p_sub = prices.loc[prices <= p_cap]
        ax1.hist(p_sub, bins=30, color=TEAL_COLOR, edgecolor="white", alpha=0.90)
        ax1.axvline(float(prices.median()), color=CRIMSON_COLOR, linestyle="--", linewidth=1.6, label=f"Median: {cur} {prices.median():.2f}")
    ax1.set_xlabel(f"Catalog Unit Price in {cur} (Up to 96th Percentile)")
    ax1.set_ylabel("Product Count")
    ax1.set_title("Catalog Product Unit Price Distribution")
    ax1.legend(loc="upper right")
    style_bar_axes(ax1, "vertical")

    if PHASE_CONFIG["interaction_kind"] == "implicit_purchase":
        basket_sizes = split.interactions_df.groupby("session_or_basket_id")[ITEM_IDX_COL].count()
        b_cap = int(np.percentile(basket_sizes, 96))
        ax2.hist(np.clip(basket_sizes, 1, b_cap), bins=28, color=PLUM_COLOR, edgecolor="white", alpha=0.90)
        ax2.axvline(float(basket_sizes.median()), color=AMBER_COLOR, linestyle="--", linewidth=1.6, label=f"Median Basket: {basket_sizes.median():.0f} items")
        ax2.set_xlabel("Distinct Products per Shopping Basket (Clipped at 96th Pct)")
        ax2.set_ylabel("Invoice Basket Count")
        ax2.set_title("Multi-Item Invoice Basket Size Distribution")
        ax2.legend(loc="upper right")
    else:
        # Show full raw rating distribution from staging (1..5 stars) to illustrate >=3 positive filter
        if STAGING_INTERACTIONS_PARQUET.exists():
            stg = pd.read_parquet(STAGING_INTERACTIONS_PARQUET, columns=["rating"])
            r_vc = stg["rating"].round().value_counts().reindex([1.0, 2.0, 3.0, 4.0, 5.0], fill_value=0)
        else:
            r_vc = split.interactions_df["rating"].round().value_counts().reindex([1.0, 2.0, 3.0, 4.0, 5.0], fill_value=0)
        labels = ["1 Star\n(Excluded)", "2 Stars\n(Excluded)", "3 Stars\n(Retained)", "4 Stars\n(Retained)", "5 Stars\n(Retained)"]
        colors = [CRIMSON_COLOR, CRIMSON_COLOR, AMBER_COLOR, TEAL_COLOR, NAVY_COLOR]
        bars = ax2.bar(labels, r_vc.to_numpy(), color=colors, edgecolor="white", width=0.60)
        ax2.set_ylabel("Raw Review Count")
        ax2.set_title("Explicit Star Rating Distribution & Positive Utility Filter")
        for rect in bars:
            h = int(rect.get_height())
            ax2.text(
                rect.get_x() + rect.get_width() / 2.0,
                h + max(1.0, r_vc.max() * 0.015),
                f"{h:,}",
                ha="center",
                va="bottom",
                fontsize=8.3,
                color=CHARCOAL,
            )
    style_bar_axes(ax2, "vertical")

    add_header_and_footer(
        fig,
        f"Catalog Pricing Structure and Domain Interaction Signals | {PHASE_CONFIG['short_label']}",
        "Unit price quantiles inform shopper price-affinity matching while domain interaction signals weight implicit confidence",
    )
    return save_fig(fig, out_dir / "04_price_and_value_distributions.png", logger=logger)


def main() -> None:
    t0 = time.perf_counter()
    ensure_project_dirs()
    apply_pub_style()
    logger = get_file_logger("01_plot_eda", phase_log_stem("01_plot_eda"))

    print_banner(
        "03_ShopML: Exploratory Data Analysis Figures (Charts 01-04)",
        [
            f"Active Phase : {PHASE_CONFIG['name']}",
            f"Output Dir   : {PHASE_VISUALIZATIONS_DIR.relative_to(PROJECT_ROOT)}",
        ],
    )

    split = load_temporal_split()
    saved = [
        _plot_01_timeline(split, PHASE_VISUALIZATIONS_DIR, logger),
        _plot_02_lorenz_and_long_tail(split, PHASE_VISUALIZATIONS_DIR, logger),
        _plot_03_shopper_activity_and_cohorts(split, PHASE_VISUALIZATIONS_DIR, logger),
        _plot_04_price_and_signal_distributions(split, PHASE_VISUALIZATIONS_DIR, logger),
    ]

    table = make_table(
        f"Exported EDA Figures (Phase {ACTIVE_PHASE})",
        [("Chart File", "left", "bold white"), ("Size (KB)", "right", "green")],
    )
    for p in saved:
        table.add_row(str(p.relative_to(PROJECT_ROOT)), f"{p.stat().st_size / 1024.0:.1f}")
    console.print(table)
    console.print(f"[dim]EDA charts rendered in {time.perf_counter() - t0:.1f}s.[/dim]")


if __name__ == "__main__":
    main()

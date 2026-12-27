# ==============================================================================
# FILE: scripts/visualization/02_plot_catalog_and_features.py
# PURPOSE: Catalog Metadata & Engineered Feature Visuals (Charts 05-07):
#          05 Top product categories by volume & median unit price
#          06 2D SVD semantic product space (Active vs. Cold Catalog items)
#          07 Shopper RFM behavioral landscape (Recency vs. Frequency & Repeat)
# ==============================================================================

from __future__ import annotations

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
    ITEM_FEATURES_PARQUET,
    ITEM_IDX_COL,
    PHASE_CONFIG,
    PHASE_VISUALIZATIONS_DIR,
    RANDOM_SEED,
    USER_FEATURES_PARQUET,
    ensure_project_dirs,
    phase_log_stem,
)
from scripts.evaluation.splits import load_temporal_split
from scripts.models.common import load_feature_bundle
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner
from scripts.visualization.viz_style import (
    AMBER_COLOR,
    CHARCOAL,
    CRIMSON_COLOR,
    MUTED_GRAY,
    NAVY_COLOR,
    PLUM_COLOR,
    SHOP_CMAP,
    TEAL_COLOR,
    add_header_and_footer,
    apply_pub_style,
    save_fig,
    style_bar_axes,
)


def _plot_05_categories_and_prices(
    split: Any,
    item_feat_df: pd.DataFrame,
    out_dir: Path,
    logger: Any,
) -> Path:
    merged = split.items_df.merge(
        item_feat_df[[ITEM_IDX_COL, "item_hist_events", "item_imputed_price"]],
        on=ITEM_IDX_COL,
        how="left",
    )
    cat_agg = (
        merged.groupby("category", as_index=False)
        .agg(
            train_events=("item_hist_events", "sum"),
            item_count=(ITEM_IDX_COL, "count"),
            median_price=("item_imputed_price", "median"),
        )
        .sort_values("train_events", ascending=False)
        .head(12)
        .sort_values("train_events", ascending=True)
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 6.2), sharey=True)
    fig.subplots_adjust(top=0.80, bottom=0.13, left=0.20, right=0.96, wspace=0.14)
    style_bar_axes(ax1, "horizontal")
    style_bar_axes(ax2, "horizontal")

    y_pos = np.arange(len(cat_agg))
    labels = [str(c)[:28] for c in cat_agg["category"].tolist()]

    b1 = ax1.barh(y_pos, cat_agg["train_events"], color=NAVY_COLOR, height=0.62, edgecolor="white")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels)
    ax1.set_xlabel("Train Window Interaction Count")
    ax1.set_title("Top Product Categories by Train Volume")
    max_ev = max(1.0, float(cat_agg["train_events"].max()))
    ax1.set_xlim(0, max_ev * 1.18)
    for rect in b1:
        w = int(rect.get_width())
        ax1.text(w + max_ev * 0.015, rect.get_y() + rect.get_height() / 2.0, f"{w:,}", va="center", fontsize=8.3, color=CHARCOAL)

    cur = PHASE_CONFIG["currency_label"]
    b2 = ax2.barh(y_pos, cat_agg["median_price"], color=TEAL_COLOR, height=0.62, edgecolor="white")
    ax2.set_xlabel(f"Median Unit Price ({cur})")
    ax2.set_title(f"Category Median Unit Price ({cur})")
    max_p = max(1.0, float(cat_agg["median_price"].max()))
    ax2.set_xlim(0, max_p * 1.22)
    for rect in b2:
        w = float(rect.get_width())
        ax2.text(w + max_p * 0.018, rect.get_y() + rect.get_height() / 2.0, f"{w:.2f}", va="center", fontsize=8.3, color=CHARCOAL)

    add_header_and_footer(
        fig,
        f"Catalog Category Structure and Price Positioning | {PHASE_CONFIG['short_label']}",
        "Train-window category demand and price tiers drive cold-start onboarding and price-compatibility re-ranking",
    )
    return save_fig(fig, out_dir / "05_catalog_categories_and_price_tiers.png", logger=logger)


def _plot_06_svd_semantic_map(
    split: Any,
    feature_bundle: dict[str, Any],
    out_dir: Path,
    logger: Any,
) -> Path:
    svd_emb: np.ndarray = feature_bundle["item_svd_embeddings"]
    items = split.items_df.sort_values(ITEM_IDX_COL).reset_index(drop=True).copy()
    items["svd_1"] = svd_emb[:, 0]
    items["svd_2"] = svd_emb[:, 1] if svd_emb.shape[1] > 1 else 0.0

    rng = np.random.default_rng(RANDOM_SEED)
    active_sub = items.loc[~items["is_cold_catalog_item"]]
    cold_sub = items.loc[items["is_cold_catalog_item"]]
    if len(active_sub) > 2200:
        active_sub = active_sub.iloc[rng.choice(len(active_sub), size=2200, replace=False)]
    if len(cold_sub) > 900:
        cold_sub = cold_sub.iloc[rng.choice(len(cold_sub), size=900, replace=False)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.8))
    fig.subplots_adjust(top=0.80, bottom=0.14, left=0.07, right=0.96, wspace=0.22)

    ax1.scatter(
        active_sub["svd_1"],
        active_sub["svd_2"],
        s=14,
        alpha=0.45,
        color=NAVY_COLOR,
        label=f"Active Interacted Products (n={len(items.loc[~items['is_cold_catalog_item']]):,})",
    )
    if not cold_sub.empty:
        ax1.scatter(
            cold_sub["svd_1"],
            cold_sub["svd_2"],
            s=18,
            alpha=0.65,
            color=AMBER_COLOR,
            marker="^",
            label=f"Zero-History Cold Products (n={len(items.loc[items['is_cold_catalog_item']]):,})",
        )
    ax1.set_xlabel("TF-IDF Semantic SVD Component 1")
    ax1.set_ylabel("TF-IDF Semantic SVD Component 2")
    ax1.set_title("Active vs. Zero-History Cold Items in Semantic Space")
    ax1.legend(loc="upper right")

    top_cats = items["category"].value_counts().head(4).index.tolist()
    cat_colors = [NAVY_COLOR, TEAL_COLOR, CRIMSON_COLOR, PLUM_COLOR]
    sample_all = pd.concat([active_sub, cold_sub], ignore_index=True)
    other_sub = sample_all.loc[~sample_all["category"].isin(top_cats)]
    if not other_sub.empty:
        ax2.scatter(other_sub["svd_1"], other_sub["svd_2"], s=10, alpha=0.20, color=MUTED_GRAY, label="Other Categories")
    for cat_name, col in zip(top_cats, cat_colors):
        c_df = sample_all.loc[sample_all["category"] == cat_name]
        ax2.scatter(c_df["svd_1"], c_df["svd_2"], s=16, alpha=0.62, color=col, label=str(cat_name)[:22])
    ax2.set_xlabel("TF-IDF Semantic SVD Component 1")
    ax2.set_ylabel("TF-IDF Semantic SVD Component 2")
    ax2.set_title("Semantic Clustering Across Top Product Categories")
    ax2.legend(loc="upper right")

    var_pct = float(feature_bundle.get("svd_explained_variance", 0.0)) * 100.0
    add_header_and_footer(
        fig,
        f"TF-IDF + TruncatedSVD Product Metadata Embedding Space | {PHASE_CONFIG['short_label']}",
        f"Cold catalog products embed directly alongside active items ({svd_emb.shape[1]} SVD dimensions capturing {var_pct:.1f}% TF-IDF variance)",
    )
    return save_fig(fig, out_dir / "06_semantic_catalog_svd_map.png", logger=logger)


def _plot_07_shopper_rfm(user_feat_df: pd.DataFrame, out_dir: Path, logger: Any) -> Path:
    active_u = user_feat_df.loc[user_feat_df["user_hist_events"] > 0].copy()
    rng = np.random.default_rng(RANDOM_SEED)
    if len(active_u) > 2500:
        sample_u = active_u.iloc[rng.choice(len(active_u), size=2500, replace=False)]
    else:
        sample_u = active_u

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.8))
    fig.subplots_adjust(top=0.80, bottom=0.14, left=0.08, right=0.95, wspace=0.24)

    sc = ax1.scatter(
        sample_u["user_recency_days"],
        sample_u["user_hist_events"],
        c=sample_u["user_repeat_ratio"] * 100.0,
        cmap=SHOP_CMAP,
        s=20,
        alpha=0.75,
        edgecolors="none",
    )
    ax1.set_yscale("log")
    ax1.set_xlabel("Days Since Most Recent Train Interaction (Recency)")
    ax1.set_ylabel("Historical Train Event Count (Log Scale)")
    ax1.set_title("Shopper Recency vs. Frequency Colored by Repeat Ratio")
    cbar = fig.colorbar(sc, ax=ax1, pad=0.02)
    cbar.set_label("Repeat-Item Share (%)")

    tier_order = ["Cold (0 Prior)", "Light (1-2 Prior)", "Warm (3-9 Prior)", "Heavy (10+ Prior)"]
    tier_vc = user_feat_df["user_activity_tier"].value_counts().reindex(tier_order, fill_value=0)
    t_colors = [CRIMSON_COLOR, AMBER_COLOR, TEAL_COLOR, NAVY_COLOR]
    bars = ax2.bar(
        [t.replace(" (", "\n(") for t in tier_order],
        tier_vc.to_numpy(),
        color=t_colors,
        width=0.58,
        edgecolor="white",
    )
    ax2.set_ylabel("Number of Shoppers at Train Cutoff")
    ax2.set_title("Shopper Stratification at Train Cutoff")
    style_bar_axes(ax2, "vertical")
    max_h = max(1, int(tier_vc.max()))
    ax2.set_ylim(0, max_h * 1.15)
    for rect in bars:
        v = int(rect.get_height())
        ax2.text(
            rect.get_x() + rect.get_width() / 2.0,
            v + max_h * 0.02,
            f"{v:,}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=CHARCOAL,
        )

    add_header_and_footer(
        fig,
        f"Shopper RFM Behavioral Landscape at Train Cutoff | {PHASE_CONFIG['short_label']}",
        "Strictly historical recency, frequency, repeat propensity, and price affinity feed Stage-2 XGBoost re-ranking",
    )
    return save_fig(fig, out_dir / "07_shopper_rfm_segments.png", logger=logger)


def main() -> None:
    t0 = time.perf_counter()
    ensure_project_dirs()
    apply_pub_style()
    logger = get_file_logger(
        "02_plot_catalog_and_features",
        phase_log_stem("02_plot_catalog_and_features"),
    )

    for p in (ITEM_FEATURES_PARQUET, USER_FEATURES_PARQUET):
        if not p.exists():
            raise FileNotFoundError(
                f"Missing {p}. Run scripts/feature_engineering/03_build_features.py first."
            )

    print_banner(
        "03_ShopML: Catalog & Feature Engineering Figures (Charts 05-07)",
        [
            f"Active Phase : {PHASE_CONFIG['name']}",
            f"Output Dir   : {PHASE_VISUALIZATIONS_DIR.relative_to(PROJECT_ROOT)}",
        ],
    )

    split = load_temporal_split()
    feature_bundle = load_feature_bundle()
    item_feat_df = pd.read_parquet(ITEM_FEATURES_PARQUET)
    user_feat_df = pd.read_parquet(USER_FEATURES_PARQUET)

    saved = [
        _plot_05_categories_and_prices(split, item_feat_df, PHASE_VISUALIZATIONS_DIR, logger),
        _plot_06_svd_semantic_map(split, feature_bundle, PHASE_VISUALIZATIONS_DIR, logger),
        _plot_07_shopper_rfm(user_feat_df, PHASE_VISUALIZATIONS_DIR, logger),
    ]

    table = make_table(
        f"Exported Catalog & Feature Figures (Phase {ACTIVE_PHASE})",
        [("Chart File", "left", "bold white"), ("Size (KB)", "right", "green")],
    )
    for p in saved:
        table.add_row(str(p.relative_to(PROJECT_ROOT)), f"{p.stat().st_size / 1024.0:.1f}")
    console.print(table)
    console.print(f"[dim]Catalog & feature charts rendered in {time.perf_counter() - t0:.1f}s.[/dim]")


if __name__ == "__main__":
    main()

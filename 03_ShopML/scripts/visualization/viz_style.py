# ==============================================================================
# FILE: scripts/visualization/viz_style.py
# PURPOSE: Shared publication editorial styling, bespoke colormaps, and
#          plain-English domain labels for 03_ShopML (no em dashes, no emojis,
#          no Unicode arrows, no raw snake_case variable labels)
# ==============================================================================

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from scripts.config import ACTIVE_PHASE, PHASE_CONFIG

# Shared Gideon ML Lab Editorial Palette (README.md Section 8)
NAVY_COLOR = "#1E3A5F"       # Deep Navy (Collaborative Filtering / Phase 1 / Primary)
CRIMSON_COLOR = "#B83A2D"    # Muted Crimson (Popularity Baseline / Concentration Contrast)
TEAL_COLOR = "#2A6F68"       # Slate Teal (Hybrid LTR Champion / Phase 2 / Discovery)
AMBER_COLOR = "#B7791F"      # Warm Ochre (Content-Based / Cold-Start / Secondary)
PLUM_COLOR = "#6D597A"       # Muted Plum (Segment / Auxiliary Slice)
CHARCOAL = "#1A202C"         # Editorial Ink
MUTED_GRAY = "#64748B"       # Stone Gray
LIGHT_GRAY = "#E2E8F0"       # Hairline Grid Rule

FAMILY_PALETTE: dict[str, str] = {
    "popularity": CRIMSON_COLOR,
    "content_based": AMBER_COLOR,
    "collaborative_filtering": NAVY_COLOR,
    "hybrid": TEAL_COLOR,
}

FAMILY_LABELS: dict[str, str] = {
    "popularity": "Popularity & Basket Baselines",
    "content_based": "Content-Based Metadata",
    "collaborative_filtering": "Collaborative Filtering",
    "hybrid": "Hybrid Fusion & LTR",
}

SHOP_CMAP = LinearSegmentedColormap.from_list(
    "shop_editorial_navy",
    ["#F8FAFC", "#CBD5E1", "#6482A6", "#1E3A5F"],
    N=256,
)

DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "shop_editorial_diverging",
    ["#1E3A5F", "#7A9BB8", "#F8FAFC", "#D98A80", "#B83A2D"],
    N=256,
)

FEATURE_LABELS: dict[str, str] = {
    "als_zscore": "Implicit ALS Affinity (Z-Score)",
    "bm25_cf_zscore": "BM25 Item-Item CF Score",
    "svd_cf_zscore": "TruncatedSVD Latent CF Score",
    "copurchase_zscore": "Basket & Session Co-Purchase",
    "content_svd_zscore": "SVD Product Content Similarity",
    "tfidf_knn_zscore": "TF-IDF Keyword Neighbor Similarity",
    "trending_zscore": "Recency-Weighted Trending Score",
    "stage1_blend_score": "Stage-1 Retriever Consensus Blend",
    "als_recip_rank": "Implicit ALS Reciprocal Rank",
    "bm25_recip_rank": "BM25 Item-CF Reciprocal Rank",
    "content_recip_rank": "Content Profile Reciprocal Rank",
    "multi_retriever_agreement": "Multi-Retriever Top Consensus Count",
    "item_log_popularity": "Historical Product Volume (Log)",
    "item_trending_ratio": "30-Day Velocity vs. Historical Base",
    "item_repeat_rate": "Product Repeat-Buyer Rate",
    "item_log_price": "Product Unit Price (Log)",
    "item_price_zscore": "Catalog Relative Price Tier (Z)",
    "is_cold_catalog_item": "Zero-History Cold Catalog Product",
    "user_log_events": "Shopper Historical Activity (Log)",
    "user_recency_days": "Days Since Last Shopper Activity",
    "user_repeat_ratio": "Shopper Repeat-Buying Propensity",
    "user_category_entropy": "Shopper Category Diversity Entropy",
    "abs_log_price_diff": "Shopper vs. Product Price Gap",
    "cold_item_x_content": "Cold Product x Content Match Boost",
}


def pretty_feature_name(col: str) -> str:
    """Return a clean plain-English editorial label for any internal feature name."""
    return FEATURE_LABELS.get(col, col.replace("_", " ").title())


def apply_pub_style() -> None:
    """Apply clean publication editorial rcParams across all figures."""
    sns.set_theme(style="white", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.85,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": LIGHT_GRAY,
            "grid.linestyle": "-",
            "grid.linewidth": 0.65,
            "grid.alpha": 0.85,
            "axes.axisbelow": True,
            "axes.titlesize": 11.8,
            "axes.titleweight": "bold",
            "axes.titlecolor": CHARCOAL,
            "axes.labelsize": 10.0,
            "axes.labelcolor": CHARCOAL,
            "xtick.labelsize": 9.1,
            "ytick.labelsize": 9.1,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CBD5E1",
            "legend.framealpha": 0.96,
            "legend.fontsize": 8.9,
        }
    )


def style_bar_axes(ax: Any, orientation: str = "vertical") -> None:
    """Show hairline gridlines only along the value axis of bar charts."""
    if orientation == "horizontal":
        ax.xaxis.grid(True, color=LIGHT_GRAY, linewidth=0.65)
        ax.yaxis.grid(False)
    else:
        ax.yaxis.grid(True, color=LIGHT_GRAY, linewidth=0.65)
        ax.xaxis.grid(False)


def add_header_and_footer(
    fig: Figure,
    title: str,
    subtitle: str,
    footer: str | None = None,
    title_y: float = 0.978,
    subtitle_y: float = 0.928,
) -> None:
    """Attach clean left-aligned editorial title, subtitle, and source footer (zero em dashes)."""
    resolved_footer = (
        footer
        if footer is not None
        else (
            f"Source: {PHASE_CONFIG['dataset_name']} | Gideon ML Lab: 03_ShopML "
            f"(Phase {ACTIVE_PHASE}) | Educational offline ranking benchmark."
        )
    )
    fig.suptitle(title, x=0.04, y=title_y, ha="left", fontsize=13.8, fontweight="bold", color=CHARCOAL)
    fig.text(0.04, subtitle_y, subtitle, ha="left", fontsize=9.6, color=MUTED_GRAY)
    fig.text(0.04, 0.012, resolved_footer, ha="left", fontsize=8.0, color=MUTED_GRAY)


def save_fig(fig: Figure, out_path: Path, logger: Any | None = None) -> Path:
    """Save figure at 300 DPI with tight bounding box and close cleanly."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    if logger is not None:
        logger.info("Saved chart to %s (%.1f KB)", out_path, out_path.stat().st_size / 1024.0)
    return out_path

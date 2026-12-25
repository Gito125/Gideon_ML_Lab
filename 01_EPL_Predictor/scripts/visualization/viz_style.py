# ==============================================================================
# FILE: scripts/visualization/viz_style.py
# PURPOSE: Shared publication-grade Matplotlib/Seaborn styling & export helpers
# ==============================================================================

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import seaborn as sns

from scripts.config import ACTIVE_PHASE, TRAIN_SEASONS

# Colorblind-safe Okabe-Ito semantic palette
HOME_COLOR = "#0072B2"      # Deep Blue
DRAW_COLOR = "#7F8C8D"      # Neutral Slate
AWAY_COLOR = "#D55E00"      # Vermilion / Coral
ACCENT_GREEN = "#009E73"    # Bluish Green
ACCENT_AMBER = "#E69F00"    # Amber
ACCENT_PURPLE = "#CC79A7"   # Reddish Purple
CHARCOAL = "#2C3E50"
MUTED_GRAY = "#6C7A89"
LIGHT_GRAY = "#DCDFE4"

OUTCOME_PALETTE = {"H": HOME_COLOR, "D": DRAW_COLOR, "A": AWAY_COLOR}
OUTCOME_LABELS = {"H": "Home Win", "D": "Draw", "A": "Away Win"}

TRAIN_SPLIT_LABEL = (
    f"Train ({TRAIN_SEASONS[0][:4]}-{TRAIN_SEASONS[-1][-2:]})"
    if TRAIN_SEASONS
    else "Train"
)

SPLIT_COLORS = {
    TRAIN_SPLIT_LABEL: "#0072B2",
    "Val (2024-25)": "#E69F00",
    "Test (2025-26)": "#009E73",
}


def apply_pub_style() -> None:
    """Configure clean, publication-grade rcParams across all visualization scripts."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#CCCCCC",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": "#E5E7EB",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "grid.alpha": 0.7,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.labelcolor": CHARCOAL,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "xtick.color": CHARCOAL,
        "ytick.color": CHARCOAL,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#E0E0E0",
        "legend.fontsize": 9.5,
    })


def add_header_and_footer(
    fig: Figure,
    title: str,
    subtitle: str,
    footer: str | None = None,
    title_y: float = 0.98,
    subtitle_y: float = 0.925,
) -> None:
    resolved_footer = (
        footer
        if footer is not None
        else f"Source: OpenFootball & Football-Data.co.uk | Gideon ML Lab — 01_EPL_Predictor (Phase {ACTIVE_PHASE})"
    )
    fig.suptitle(title, x=0.04, y=title_y, ha="left", fontsize=15, fontweight="bold", color=CHARCOAL)
    fig.text(0.04, subtitle_y, subtitle, ha="left", fontsize=10.5, color=MUTED_GRAY)
    fig.text(0.04, 0.012, resolved_footer, ha="left", fontsize=8.5, color="#8C96A0", style="italic")


def save_fig(fig: Figure, out_path: Path, logger=None) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    if logger is not None:
        logger.info("Saved chart -> %s (%.1f KB)", out_path, out_path.stat().st_size / 1024)
    return out_path

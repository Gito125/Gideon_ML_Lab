# ==============================================================================
# FILE: scripts/visualization/viz_style.py
# PURPOSE: Shared editorial publication-grade Matplotlib/Seaborn styling helpers
# ==============================================================================

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import seaborn as sns

from scripts.config import ACTIVE_PHASE, TRAIN_SEASONS

# Editorial colourblind-safe palette (restrained, high-contrast, non-generic)
HOME_COLOR = "#1E3A5F"      # Deep Navy
DRAW_COLOR = "#64748B"      # Stone Slate
AWAY_COLOR = "#B83A2D"      # Muted Crimson
ACCENT_GREEN = "#2A6F68"    # Slate Teal
ACCENT_AMBER = "#B7791F"    # Warm Ochre
ACCENT_PURPLE = "#6D597A"   # Muted Plum
CHARCOAL = "#1A202C"
MUTED_GRAY = "#64748B"
LIGHT_GRAY = "#E2E8F0"

OUTCOME_PALETTE = {"H": HOME_COLOR, "D": DRAW_COLOR, "A": AWAY_COLOR}
OUTCOME_LABELS = {"H": "Home Win", "D": "Draw", "A": "Away Win"}

TRAIN_SPLIT_LABEL = (
    f"Train ({TRAIN_SEASONS[0][:4]}-{TRAIN_SEASONS[-1][-2:]})"
    if TRAIN_SEASONS
    else "Train"
)

SPLIT_COLORS = {
    TRAIN_SPLIT_LABEL: HOME_COLOR,
    "Val (2024-25)": ACCENT_AMBER,
    "Test (2025-26)": ACCENT_GREEN,
}


def apply_pub_style() -> None:
    """Configure clean editorial rcParams across all visualization scripts."""
    sns.set_theme(style="white", context="notebook")
    plt.rcParams.update({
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
        "axes.titlesize": 12.2,
        "axes.titleweight": "bold",
        "axes.titlecolor": CHARCOAL,
        "axes.labelsize": 10.5,
        "axes.labelcolor": CHARCOAL,
        "xtick.labelsize": 9.4,
        "ytick.labelsize": 9.4,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CBD5E1",
        "legend.framealpha": 0.96,
        "legend.fontsize": 9.2,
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
        else f"Source: OpenFootball & Football-Data.co.uk | Gideon ML Lab: 01_EPL_Predictor (Phase {ACTIVE_PHASE})"
    )
    fig.suptitle(title, x=0.04, y=title_y, ha="left", fontsize=14.5, fontweight="bold", color=CHARCOAL)
    fig.text(0.04, subtitle_y, subtitle, ha="left", fontsize=10.0, color=MUTED_GRAY)
    fig.text(0.04, 0.012, resolved_footer, ha="left", fontsize=8.2, color="#64748B")


def save_fig(fig: Figure, out_path: Path, logger=None) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    if logger is not None:
        logger.info("Saved chart -> %s (%.1f KB)", out_path, out_path.stat().st_size / 1024)
    return out_path

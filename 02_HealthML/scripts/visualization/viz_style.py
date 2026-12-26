# ==============================================================================
# FILE: scripts/visualization/viz_style.py
# PURPOSE: Shared publication-grade 300-DPI Matplotlib/Seaborn styling helpers
#          for 02_HealthML (colorblind-safe clinical Okabe-Ito palette)
# ==============================================================================

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import seaborn as sns

from scripts.config import ACTIVE_PHASE, PHASE_CONFIG

# Colorblind-safe Okabe-Ito clinical palette
HEALTHY_COLOR = "#0072B2"    # Deep Blue (No CVD / Protective)
DISEASE_COLOR = "#D55E00"    # Vermilion (Cardiovascular Disease / Risk)
ACCENT_GREEN = "#009E73"     # Bluish Green (Optimal / Target met)
ACCENT_AMBER = "#E69F00"     # Amber (Moderate / Validation)
ACCENT_PURPLE = "#CC79A7"    # Reddish Purple (Secondary contrast)
CHARCOAL = "#2C3E50"
MUTED_GRAY = "#6C7A89"
LIGHT_GRAY = "#DCDFE4"

TARGET_PALETTE: dict[int, str] = {0: HEALTHY_COLOR, 1: DISEASE_COLOR}
TARGET_LABELS: dict[int, str] = {0: "No CVD (0)", 1: "CVD Present (1)"}
SEX_PALETTE: dict[str, str] = {"Female": "#CC79A7", "Male": "#0072B2"}


def apply_pub_style() -> None:
    """Apply clean, publication-grade rcParams across all visualization scripts."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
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
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.labelcolor": CHARCOAL,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "xtick.color": CHARCOAL,
            "ytick.color": CHARCOAL,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#E0E0E0",
            "legend.fontsize": 9.5,
        }
    )


def add_header_and_footer(
    fig: Figure,
    title: str,
    subtitle: str,
    footer: str | None = None,
    title_y: float = 0.98,
    subtitle_y: float = 0.925,
) -> None:
    """Attach consistent left-aligned title, subtitle, and educational footer."""
    resolved_footer = (
        footer
        if footer is not None
        else (
            f"Source: {PHASE_CONFIG['dataset_name']} | Gideon ML Lab — 02_HealthML "
            f"(Phase {ACTIVE_PHASE}) | Educational research only — not a medical diagnostic tool."
        )
    )
    fig.suptitle(title, x=0.04, y=title_y, ha="left", fontsize=14.5, fontweight="bold", color=CHARCOAL)
    fig.text(0.04, subtitle_y, subtitle, ha="left", fontsize=10.0, color=MUTED_GRAY)
    fig.text(0.04, 0.012, resolved_footer, ha="left", fontsize=8.0, color="#8C96A0", style="italic")


def save_fig(fig: Figure, out_path: Path, logger: Any | None = None) -> Path:
    """Save figure at 300 DPI with tight bounding box and close it cleanly."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    if logger is not None:
        logger.info("Saved chart -> %s (%.1f KB)", out_path, out_path.stat().st_size / 1024.0)
    return out_path

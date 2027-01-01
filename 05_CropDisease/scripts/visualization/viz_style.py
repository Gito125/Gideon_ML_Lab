# ==============================================================================
# FILE: scripts/visualization/viz_style.py
# PURPOSE: Publication-quality Matplotlib/Seaborn styling for 05_CropDisease.
# ==============================================================================

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

PALETTE = {
    "ink": "#18181B",
    "muted": "#52525B",
    "grid": "#E4E4E7",
    "accent": "#C2410C",
    "teal": "#0F766E",
    "blue": "#1D4ED8",
    "amber": "#B45309",
    "bg": "#FAFAF9",
}


def apply_style() -> None:
    sns.set_theme(style="whitegrid")
    plt.rcParams.update(
        {
            "figure.facecolor": PALETTE["bg"],
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": PALETTE["ink"],
            "axes.linewidth": 0.9,
            "axes.labelcolor": PALETTE["ink"],
            "xtick.color": PALETTE["muted"],
            "ytick.color": PALETTE["muted"],
            "grid.color": PALETTE["grid"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "savefig.dpi": 180,
            "savefig.bbox": "tight",
        }
    )


def save_figure(fig: plt.Figure, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path

# ==============================================================================
# FILE: scripts/visualization/01_plot_eda.py
# PURPOSE: Class imbalance bar chart & image brightness/sharpness distributions.
# ==============================================================================

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import ACTIVE_PHASE, PHASE_CONFIG, PHASE_VISUALIZATIONS_DIR, SHORT_CLASS_NAMES, splits_manifest_path
from scripts.utils.terminal_ui import console
from scripts.visualization.viz_style import PALETTE, apply_style, save_figure


def main() -> None:
    apply_style()
    df = pd.read_parquet(splits_manifest_path())
    df["short_class"] = df["label"].map(SHORT_CLASS_NAMES)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    counts = df["short_class"].value_counts()
    axes[0].barh(counts.index[::-1], counts.values[::-1], color=PALETTE["teal"])
    axes[0].set_title(f"Class Distribution: {PHASE_CONFIG['short_label']} (n={len(df):,})")
    axes[0].set_xlabel("Verified Images")

    for lbl, grp in df.groupby("short_class", sort=True):
        axes[1].scatter(
            grp["brightness"].sample(min(len(grp), 400), random_state=42),
            grp["sharpness"].sample(min(len(grp), 400), random_state=42),
            s=12,
            alpha=0.35,
            label=str(lbl),
        )
    axes[1].set_title("Smartphone Capture Conditions (Brightness vs Sharpness)")
    axes[1].set_xlabel("Mean Brightness (0..1)")
    axes[1].set_ylabel("Laplacian Focus Sharpness")
    axes[1].legend(frameon=False, fontsize=8.5)

    out = save_figure(fig, PHASE_VISUALIZATIONS_DIR / f"01_eda_classes_and_quality_phase{ACTIVE_PHASE}.png")
    console.print(f"[green]Saved figure:[/green] {out}")


if __name__ == "__main__":
    main()

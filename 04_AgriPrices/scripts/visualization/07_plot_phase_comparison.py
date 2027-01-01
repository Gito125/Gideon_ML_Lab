# ==============================================================================
# FILE: scripts/visualization/07_plot_phase_comparison.py
# PURPOSE: Cross-phase comparison figure: Phase 1 (Uganda Solo) vs Phase 2
#          (East Africa Pooled) evaluated on exact overlapping Uganda test rows.
# ==============================================================================

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import CROSS_PHASE_VISUALIZATIONS_DIR, GENERATED_REPORTS_DIR
from scripts.utils.terminal_ui import console
from scripts.visualization.viz_style import PALETTE, apply_style, save_figure


def main() -> None:
    apply_style()
    csv_path = GENERATED_REPORTS_DIR / "cross_phase_comparison.csv"
    if not csv_path.exists():
        console.print(f"[yellow]Cross-phase CSV not found ({csv_path}). Run scripts/forecasting/cross_phase_comparison.py after both phases finish.[/yellow]")
        return

    df = pd.read_csv(csv_path)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    x = np.arange(len(df))
    colors = [PALETTE["muted"], PALETTE["blue"], PALETTE["accent"]]

    axes[0].bar(x, df["mase"], color=colors, width=0.55)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df["model"], rotation=15, ha="right", fontsize=8.5)
    axes[0].set_ylabel("MASE (Lower is Better)")
    axes[0].set_title("Uganda Exact-Overlap Test MASE: Solo vs East Africa Pooled")

    axes[1].bar(x, df["smape"], color=colors, width=0.55)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df["model"], rotation=15, ha="right", fontsize=8.5)
    axes[1].set_ylabel("sMAPE (%) (Lower is Better)")
    axes[1].set_title("Uganda Exact-Overlap Test sMAPE (%)")

    fig.tight_layout()
    out = save_figure(fig, CROSS_PHASE_VISUALIZATIONS_DIR / "07_cross_phase_comparison.png")
    console.print(f"[green]Saved figure:[/green] {out}")


if __name__ == "__main__":
    main()

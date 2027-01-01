# ==============================================================================
# FILE: scripts/visualization/07_plot_phase_comparison.py
# PURPOSE: Cross-Organ Transfer figure: Scratch vs ImageNet-1K vs Phase 1
#          Cassava-Leaf weights fine-tuned on Phase 2 Root Necrosis.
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
        console.print(f"[yellow]Cross-phase CSV missing ({csv_path}). Run cross_organ_transfer.py in Phase 2 first.[/yellow]")
        return

    df = pd.read_csv(csv_path)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    x = np.arange(len(df))
    colors = [PALETTE["muted"], PALETTE["blue"], PALETTE["accent"]][: len(df)]

    axes[0].bar(x - 0.18, df["epoch2_val_macro_f1"], width=0.34, color=PALETTE["teal"], label="Warmup Epoch-2 Val Macro-F1")
    axes[0].bar(x + 0.18, df["test_macro_f1"], width=0.34, color=PALETTE["accent"], label="Final Test Macro-F1")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df["init_mode"], fontsize=9.5)
    axes[0].set_ylim(0.0, 1.0)
    axes[0].set_ylabel("Macro-F1")
    axes[0].set_title("Leaf -> Root Transfer Convergence & Final Test Macro-F1")
    axes[0].legend(frameon=False)

    axes[1].bar(x, df["test_ece"], color=colors, width=0.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df["init_mode"], fontsize=9.5)
    axes[1].set_ylabel("Test Expected Calibration Error (Lower is Better)")
    axes[1].set_title("Calibration Error by Initialization Source")

    fig.tight_layout()
    out = save_figure(fig, CROSS_PHASE_VISUALIZATIONS_DIR / "07_cross_organ_transfer_comparison.png")
    console.print(f"[green]Saved figure:[/green] {out}")


if __name__ == "__main__":
    main()

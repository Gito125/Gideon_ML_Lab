# ==============================================================================
# FILE: scripts/visualization/03_plot_model_comparison.py
# PURPOSE: Full multi-paradigm leaderboard (Classical CV vs Probes vs Fine-Tuned
#          CNNs/ViTs vs Ensembles) comparing Val & Test Macro-F1.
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

from scripts.config import ACTIVE_PHASE, LEADERBOARD_CSV, PHASE_CONFIG, PHASE_VISUALIZATIONS_DIR
from scripts.utils.terminal_ui import console
from scripts.visualization.viz_style import PALETTE, apply_style, save_figure


def main() -> None:
    apply_style()
    lb = pd.read_csv(LEADERBOARD_CSV)
    sub = lb[lb["phase"].astype(str) == str(ACTIVE_PHASE)].sort_values("val_macro_f1", ascending=False).head(18).iloc[::-1]

    fig, ax = plt.subplots(figsize=(11.5, max(5.5, 0.38 * len(sub))))
    y = np.arange(len(sub))
    h = 0.38
    ax.barh(y + h / 2, sub["val_macro_f1"], height=h, color=PALETTE["teal"], label="Validation Macro-F1")
    ax.barh(y - h / 2, sub["test_macro_f1"], height=h, color=PALETTE["accent"], alpha=0.88, label="Untouched Test Macro-F1")
    ax.set_yticks(y)
    ax.set_yticklabels(sub["display_name"], fontsize=9)
    ax.set_xlim(0.0, 1.02)
    ax.set_xlabel("Macro-F1 (Higher is Better)")
    ax.set_title(f"Vision Model Leaderboard: {PHASE_CONFIG['short_label']}")
    ax.legend(frameon=False, loc="lower right")

    out = save_figure(fig, PHASE_VISUALIZATIONS_DIR / f"03_model_comparison_phase{ACTIVE_PHASE}.png")
    console.print(f"[green]Saved figure:[/green] {out}")


if __name__ == "__main__":
    main()

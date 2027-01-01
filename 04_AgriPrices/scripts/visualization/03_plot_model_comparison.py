# ==============================================================================
# FILE: scripts/visualization/03_plot_model_comparison.py
# PURPOSE: Full multi-family model leaderboard comparison (Val vs Test MASE).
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

from scripts.config import ACTIVE_HORIZON, ACTIVE_PHASE, LEADERBOARD_CSV, PHASE_CONFIG, PHASE_VISUALIZATIONS_DIR
from scripts.utils.terminal_ui import console
from scripts.visualization.viz_style import PALETTE, apply_style, save_figure


def main() -> None:
    apply_style()
    lb = pd.read_csv(LEADERBOARD_CSV)
    sub = lb[(lb["phase"].astype(str) == str(ACTIVE_PHASE)) & (lb["horizon"].astype(int) == int(ACTIVE_HORIZON))]
    sub = sub.sort_values("val_mase", ascending=True).head(18).iloc[::-1]

    fig, ax = plt.subplots(figsize=(11, max(5.5, 0.38 * len(sub))))
    y = np.arange(len(sub))
    h = 0.38
    ax.barh(y + h / 2, sub["val_mase"], height=h, color=PALETTE["teal"], label="Validation MASE (2023–2024)")
    ax.barh(y - h / 2, sub["test_mase"], height=h, color=PALETTE["accent"], alpha=0.88, label="Test MASE (2025–2026)")
    ax.axvline(1.0, color=PALETTE["ink"], linewidth=0.9, linestyle="--", label="Seasonal Scale = 1.0")
    ax.set_yticks(y)
    ax.set_yticklabels(sub["display_name"], fontsize=9)
    ax.set_xlabel("MASE (Lower is Better)")
    ax.set_title(f"Model Leaderboard Across Families — {PHASE_CONFIG['short_label']} (h={ACTIVE_HORIZON}m)")
    ax.legend(frameon=False, loc="lower right")

    out = save_figure(fig, PHASE_VISUALIZATIONS_DIR / f"03_model_comparison_phase{ACTIVE_PHASE}_h{ACTIVE_HORIZON}.png")
    console.print(f"[green]Saved figure:[/green] {out}")


if __name__ == "__main__":
    main()

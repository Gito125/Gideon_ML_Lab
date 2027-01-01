# ==============================================================================
# FILE: scripts/visualization/05_plot_regime_and_error_audit.py
# PURPOSE: Subgroup & shock-regime error breakdown (Normal vs Shock months,
#          top commodities, and per-country MASE vs Seasonal Naive).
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

from scripts.config import ACTIVE_PHASE, PHASE_CONFIG, PHASE_VISUALIZATIONS_DIR, REGIME_AUDIT_CSV
from scripts.utils.terminal_ui import console
from scripts.visualization.viz_style import PALETTE, apply_style, save_figure


def main() -> None:
    apply_style()
    df = pd.read_csv(REGIME_AUDIT_CSV)
    sub = df[df["group"].isin(["Regime", "Country", "Commodity"])].copy()
    sub["label"] = sub["group"] + ": " + sub["slice"]
    sub = sub.iloc[::-1]

    fig, ax = plt.subplots(figsize=(11, max(5.2, 0.38 * len(sub))))
    y = np.arange(len(sub))
    h = 0.36
    ax.barh(y + h / 2, sub["snaive_mase"], height=h, color=PALETTE["muted"], alpha=0.65, label="Seasonal Naive MASE")
    ax.barh(y - h / 2, sub["mase"], height=h, color=PALETTE["teal"], label="Champion MASE")
    ax.set_yticks(y)
    ax.set_yticklabels(sub["label"], fontsize=9)
    ax.set_xlabel("MASE (Lower is Better)")
    ax.set_title(f"Subgroup & Shock-Regime Error Audit - {PHASE_CONFIG['short_label']}")
    ax.legend(frameon=False, loc="lower right")

    out = save_figure(fig, PHASE_VISUALIZATIONS_DIR / f"05_regime_and_error_audit_phase{ACTIVE_PHASE}.png")
    console.print(f"[green]Saved figure:[/green] {out}")


if __name__ == "__main__":
    main()

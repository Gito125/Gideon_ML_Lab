# ==============================================================================
# FILE: scripts/visualization/05_plot_robustness_audit.py
# PURPOSE: Natural lighting/blur quartiles & simulated field-degradation curves.
# ==============================================================================

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import ACTIVE_PHASE, PHASE_CONFIG, PHASE_VISUALIZATIONS_DIR, ROBUSTNESS_AUDIT_CSV, WHAT_IF_CSV
from scripts.utils.terminal_ui import console
from scripts.visualization.viz_style import PALETTE, apply_style, save_figure


def main() -> None:
    apply_style()
    rob = pd.read_csv(ROBUSTNESS_AUDIT_CSV)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))

    sub_rob = rob[rob["group"] != "Overall"].copy()
    sub_rob["lbl"] = sub_rob["group"] + ": " + sub_rob["slice"]
    axes[0].barh(sub_rob["lbl"][::-1], sub_rob["macro_f1"][::-1], color=PALETTE["teal"])
    axes[0].set_xlim(0.0, 1.0)
    axes[0].set_xlabel("Test Macro-F1")
    axes[0].set_title(f"Natural Field Lighting & Blur Slices: {PHASE_CONFIG['short_label']}")

    if WHAT_IF_CSV.exists():
        wi = pd.read_csv(WHAT_IF_CSV)
        axes[1].barh(wi["scenario"][::-1], wi["macro_f1"][::-1], color=PALETTE["accent"])
        axes[1].set_xlim(0.0, 1.0)
        axes[1].set_xlabel("Test Macro-F1")
        axes[1].set_title("Simulated Smartphone Stress Test (Glare, Blur, 2G JPEG)")

    fig.tight_layout()
    out = save_figure(fig, PHASE_VISUALIZATIONS_DIR / f"05_robustness_and_stress_phase{ACTIVE_PHASE}.png")
    console.print(f"[green]Saved figure:[/green] {out}")


if __name__ == "__main__":
    main()

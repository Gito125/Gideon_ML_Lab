# ==============================================================================
# FILE: scripts/visualization/04_plot_test_and_learning_curve.py
# PURPOSE: Learning curve (training history fraction -> Val & Test MASE) and
#          conformal interval calibration check on untouched Test set.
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

from scripts.config import (
    ACTIVE_HORIZON,
    ACTIVE_PHASE,
    LEARNING_CURVE_CSV,
    PHASE_CONFIG,
    PHASE_VISUALIZATIONS_DIR,
    TARGET_PRICE_COL,
    oof_predictions_path,
)
from scripts.utils.terminal_ui import console
from scripts.visualization.viz_style import PALETTE, apply_style, save_figure


def main() -> None:
    apply_style()
    lc = pd.read_csv(LEARNING_CURVE_CSV)
    preds = pd.read_parquet(oof_predictions_path("champion", horizon=ACTIVE_HORIZON, phase=ACTIVE_PHASE))
    test = preds[preds["split"] == "test"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    axes[0].plot(lc["train_fraction"] * 100.0, lc["val_mase"], marker="o", color=PALETTE["teal"], linewidth=2, label="Validation MASE")
    axes[0].plot(lc["train_fraction"] * 100.0, lc["test_mase"], marker="s", color=PALETTE["accent"], linewidth=2, label="Test MASE")
    axes[0].set_title(f"Training History Learning Curve - {PHASE_CONFIG['short_label']}")
    axes[0].set_xlabel("Most-Recent Training History Used (%)")
    axes[0].set_ylabel("MASE (Lower is Better)")
    axes[0].legend(frameon=False)

    # Empirical vs nominal conformal coverage
    yt = test[TARGET_PRICE_COL].to_numpy()
    cov80 = float(np.mean((yt >= test["lower_80"].to_numpy()) & (yt <= test["upper_80"].to_numpy())) * 100.0)
    cov90 = float(np.mean((yt >= test["lower_90"].to_numpy()) & (yt <= test["upper_90"].to_numpy())) * 100.0)
    x = np.arange(2)
    axes[1].bar(x - 0.18, [80.0, 90.0], width=0.35, color=PALETTE["muted"], alpha=0.6, label="Nominal Target")
    axes[1].bar(x + 0.18, [cov80, cov90], width=0.35, color=PALETTE["teal"], label="Observed Test Coverage")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["80% Conformal Band", "90% Conformal Band"])
    axes[1].set_ylim(0, 105)
    axes[1].set_ylabel("Empirical Coverage (%)")
    axes[1].set_title("Conformal Interval Reliability on Untouched Test")
    axes[1].legend(frameon=False)

    out = save_figure(fig, PHASE_VISUALIZATIONS_DIR / f"04_learning_curve_and_intervals_phase{ACTIVE_PHASE}.png")
    console.print(f"[green]Saved figure:[/green] {out}")


if __name__ == "__main__":
    main()

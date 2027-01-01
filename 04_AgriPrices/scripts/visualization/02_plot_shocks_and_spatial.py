# ==============================================================================
# FILE: scripts/visualization/02_plot_shocks_and_spatial.py
# PURPOSE: Spatial price dispersion & monthly shock frequency over time.
# ==============================================================================

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import ACTIVE_HORIZON, ACTIVE_PHASE, PHASE_CONFIG, PHASE_VISUALIZATIONS_DIR, TARGET_DATE_COL, features_path
from scripts.utils.terminal_ui import console
from scripts.visualization.viz_style import PALETTE, apply_style, save_figure


def main() -> None:
    apply_style()
    df = pd.read_parquet(features_path(horizon=ACTIVE_HORIZON, phase=ACTIVE_PHASE))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    # Left: monthly shock incidence rate over time
    df["year"] = pd.to_datetime(df[TARGET_DATE_COL]).dt.year
    shock_yr = df.groupby("year")["is_shock_target"].mean() * 100.0
    axes[0].bar(shock_yr.index, shock_yr.values, color=PALETTE["accent"], alpha=0.85)
    axes[0].set_title(f"Annual Price-Shock Incidence (>=10% Jump) — {PHASE_CONFIG['short_label']}")
    axes[0].set_ylabel("Shock Observations (%)")
    axes[0].set_xlabel("Year")

    # Right: distribution of national spread vs regional USD return
    sample = df.sample(min(len(df), 5000), random_state=42)
    axes[1].scatter(
        sample["spread_vs_national_med"],
        sample["target_log_return"],
        s=10,
        alpha=0.25,
        color=PALETTE["teal"],
    )
    axes[1].axhline(0.0, color=PALETTE["ink"], linewidth=0.8, linestyle=":")
    axes[1].axvline(0.0, color=PALETTE["ink"], linewidth=0.8, linestyle=":")
    axes[1].set_title("Spatial Mean-Reversion: Spread vs National Median -> Next Return")
    axes[1].set_xlabel("Log-Price Spread vs National Median at t")
    axes[1].set_ylabel(f"Realized Log-Return (h={ACTIVE_HORIZON}m)")

    out = save_figure(fig, PHASE_VISUALIZATIONS_DIR / f"02_shocks_and_spatial_phase{ACTIVE_PHASE}.png")
    console.print(f"[green]Saved figure:[/green] {out}")


if __name__ == "__main__":
    main()

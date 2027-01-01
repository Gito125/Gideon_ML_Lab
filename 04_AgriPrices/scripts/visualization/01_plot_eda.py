# ==============================================================================
# FILE: scripts/visualization/01_plot_eda.py
# PURPOSE: EDA figures - top staple price trajectories & monthly seasonality.
# ==============================================================================

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import ACTIVE_PHASE, CLEAN_PANEL_PARQUET, DATE_COL, PHASE_CONFIG, PHASE_VISUALIZATIONS_DIR, USD_PRICE_COL
from scripts.utils.terminal_ui import console
from scripts.visualization.viz_style import PALETTE, apply_style, save_figure


def main() -> None:
    apply_style()
    df = pd.read_parquet(CLEAN_PANEL_PARQUET)
    top_comms = df["commodity"].value_counts().head(6).index.tolist()
    sub = df[df["commodity"].isin(top_comms)].copy()
    sub["month"] = sub[DATE_COL].dt.month

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    # Left: median USD/kg trajectory
    med_ts = sub.groupby([DATE_COL, "commodity"])[USD_PRICE_COL].median().unstack()
    for col in med_ts.columns:
        axes[0].plot(med_ts.index, med_ts[col], linewidth=1.6, label=col)
    axes[0].set_title(f"Top Staple Median Prices (USD/kg) - {PHASE_CONFIG['short_label']}")
    axes[0].set_ylabel("Median Price (USD / std unit)")
    axes[0].legend(frameon=False, fontsize=8)

    # Right: normalized seasonal month profile
    sub["rel_to_yr"] = sub[USD_PRICE_COL] / sub.groupby(["commodity", sub[DATE_COL].dt.year])[USD_PRICE_COL].transform("mean")
    seas = sub.groupby(["month", "commodity"])["rel_to_yr"].median().unstack()
    for col in seas.columns:
        axes[1].plot(seas.index, (seas[col] - 1.0) * 100.0, marker="o", linewidth=1.5, label=col)
    axes[1].axhline(0.0, color=PALETTE["ink"], linewidth=0.9, linestyle=":")
    axes[1].set_title("Within-Year Seasonal Price Cycle (% vs Annual Mean)")
    axes[1].set_xlabel("Calendar Month")
    axes[1].set_ylabel("Deviation from Annual Mean (%)")
    axes[1].set_xticks(range(1, 13))

    out = save_figure(fig, PHASE_VISUALIZATIONS_DIR / f"01_eda_staples_and_seasonality_phase{ACTIVE_PHASE}.png")
    console.print(f"[green]Saved figure:[/green] {out}")


if __name__ == "__main__":
    main()

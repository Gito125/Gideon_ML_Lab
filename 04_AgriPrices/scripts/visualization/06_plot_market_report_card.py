# ==============================================================================
# FILE: scripts/visualization/06_plot_market_report_card.py
# PURPOSE: Concrete market forecast report cards showing actual prices,
#          champion forecasts, 80% conformal bands, and seasonal naive floor.
# ==============================================================================

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_HORIZON,
    ACTIVE_PHASE,
    PHASE_CONFIG,
    PHASE_VISUALIZATIONS_DIR,
    SERIES_ID_COL,
    TARGET_DATE_COL,
    TARGET_PRICE_COL,
    oof_predictions_path,
)
from scripts.utils.terminal_ui import console
from scripts.visualization.viz_style import PALETTE, apply_style, save_figure


def main() -> None:
    apply_style()
    preds = pd.read_parquet(oof_predictions_path("champion", horizon=ACTIVE_HORIZON, phase=ACTIVE_PHASE))
    test = preds[preds["split"] == "test"].copy()
    test[TARGET_DATE_COL] = pd.to_datetime(test[TARGET_DATE_COL])

    # Pick 4 well-populated representative series (prefer Uganda staples)
    counts = test.groupby(SERIES_ID_COL).size().sort_values(ascending=False)
    top_sids = counts.head(4).index.tolist()

    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5))
    axes_flat = axes.ravel()
    for ax, sid in zip(axes_flat, top_sids):
        sub = test[test[SERIES_ID_COL] == sid].sort_values(TARGET_DATE_COL)
        ax.fill_between(sub[TARGET_DATE_COL], sub["lower_80"], sub["upper_80"], color=PALETTE["teal"], alpha=0.18, label="80% Conformal Band")
        ax.plot(sub[TARGET_DATE_COL], sub[TARGET_PRICE_COL], color=PALETTE["ink"], linewidth=2.0, marker="o", markersize=3, label="Actual Price")
        ax.plot(sub[TARGET_DATE_COL], sub["pred_price"], color=PALETTE["accent"], linewidth=1.8, linestyle="-", label="Champion Forecast")
        ax.plot(sub[TARGET_DATE_COL], sub["seasonal_naive_price"], color=PALETTE["muted"], linewidth=1.1, linestyle="--", label="Seasonal Naive")
        r0 = sub.iloc[0]
        ax.set_title(f"{r0['market']} ({r0['country_iso']}) — {r0['commodity']} [{r0['currency']}/{r0['std_unit']}]", fontsize=10)
        ax.tick_params(axis="x", rotation=25)
        ax.legend(frameon=False, fontsize=7.5)

    fig.suptitle(f"Market Forecast Report Cards — {PHASE_CONFIG['short_label']} (Untouched Test, h={ACTIVE_HORIZON}m)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out = save_figure(fig, PHASE_VISUALIZATIONS_DIR / f"06_market_report_card_phase{ACTIVE_PHASE}_h{ACTIVE_HORIZON}.png")
    console.print(f"[green]Saved figure:[/green] {out}")


if __name__ == "__main__":
    main()

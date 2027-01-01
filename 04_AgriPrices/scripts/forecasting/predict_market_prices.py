# ==============================================================================
# FILE: scripts/forecasting/predict_market_prices.py
# PURPOSE: Interactive/CLI market price forecaster using the Phase champion,
#          printing point forecasts + calibrated 80% & 90% price intervals.
# ==============================================================================

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_HORIZON,
    ACTIVE_PHASE,
    DATE_COL,
    PHASE_CONFIG,
    PRICE_COL,
    PROJECT_NAME,
    SERIES_ID_COL,
    features_path,
    phase_log_stem,
)
from scripts.forecasting.common import load_champion, predict_with_champion
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner


def main() -> None:
    parser = argparse.ArgumentParser(description="Forecast next-month or 3-month staple prices for African markets.")
    parser.add_argument("--horizon", type=int, default=ACTIVE_HORIZON, help="Forecast horizon in months (1, 3, 6).")
    parser.add_argument("--market", type=str, default="", help="Optional market filter (case-insensitive substring).")
    parser.add_argument("--commodity", type=str, default="", help="Optional commodity filter (case-insensitive substring).")
    parser.add_argument("--top", type=int, default=12, help="Number of latest market-commodity series to display.")
    args = parser.parse_args()

    logger = get_file_logger(__name__, phase_log_stem("predict_market_prices"))
    champ = load_champion(horizon=args.horizon, phase=ACTIVE_PHASE)
    feat_df = pd.read_parquet(features_path(horizon=args.horizon, phase=ACTIVE_PHASE))

    # Take the most recent observation per series
    latest = feat_df.sort_values([SERIES_ID_COL, DATE_COL]).groupby(SERIES_ID_COL, as_index=False).tail(1).copy()
    if args.market:
        latest = latest[latest["market"].str.contains(args.market, case=False, na=False)]
    if args.commodity:
        latest = latest[latest["commodity"].str.contains(args.commodity, case=False, na=False)]

    if latest.empty:
        console.print("[red]No series matched the requested filters.[/red]")
        return

    latest = latest.sort_values(["country_iso", "market", "commodity"]).head(args.top).reset_index(drop=True)
    preds = predict_with_champion(champ, latest)

    print_banner(
        f"{PROJECT_NAME} — Market Price Forecast CLI (h={args.horizon}m)",
        [
            f"Active Phase : [bold cyan]{PHASE_CONFIG['name']}[/bold cyan]",
            f"Champion     : [bold green]{champ['display_name']}[/bold green]",
        ],
    )

    table = make_table(
        f"Latest {len(latest)} Market Forecasts (h=+{args.horizon}m)",
        [
            ("Country", "center", "dim"),
            ("Market", "left", "bold cyan"),
            ("Commodity", "left", "white"),
            ("As Of", "center", "dim"),
            ("Current", "right", "white"),
            ("Forecast", "right", "bold green"),
            ("80% Band", "right", "yellow"),
            ("Chg %", "right", "magenta"),
        ],
    )

    for i, row in latest.iterrows():
        curr = float(row[PRICE_COL])
        pred = float(preds["pred_price"][i])
        lo80 = float(preds["lower_80"][i])
        hi80 = float(preds["upper_80"][i])
        chg = (pred / max(curr, 1e-6) - 1.0) * 100.0
        ccy = str(row.get("currency", ""))
        table.add_row(
            str(row["country_iso"]),
            str(row["market"]),
            f"{row['commodity']} ({row['std_unit']})",
            str(pd.Timestamp(row[DATE_COL]).date()),
            f"{curr:,.0f} {ccy}",
            f"{pred:,.0f} {ccy}",
            f"[{lo80:,.0f} .. {hi80:,.0f}]",
            f"{chg:+.1f}%",
        )

    logger.info("predicted_series=%d | horizon=%d", len(latest), args.horizon)
    console.print(table)


if __name__ == "__main__":
    main()

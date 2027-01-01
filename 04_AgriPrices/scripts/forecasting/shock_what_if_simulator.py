# ==============================================================================
# FILE: scripts/forecasting/shock_what_if_simulator.py
# PURPOSE: What-if shock stress simulator: perturb recent price momentum,
#          national dispersion, or regional cross-border returns and measure
#          how the champion's forecast & 80%/90% conformal bands respond.
# ==============================================================================

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_HORIZON,
    ACTIVE_PHASE,
    DATE_COL,
    GENERATED_REPORTS_DIR,
    PHASE_CONFIG,
    PRICE_COL,
    PROJECT_NAME,
    SERIES_ID_COL,
    WHAT_IF_CSV,
    WHAT_IF_JSON,
    features_path,
    phase_log_stem,
)
from scripts.forecasting.common import load_champion, predict_with_champion
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner


def run_shock_what_if(horizon: int = ACTIVE_HORIZON, phase: str = ACTIVE_PHASE) -> pd.DataFrame:
    logger = get_file_logger(__name__, phase_log_stem("shock_what_if_simulator", phase))
    GENERATED_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    champ = load_champion(horizon=horizon, phase=phase)
    feat_df = pd.read_parquet(features_path(horizon=horizon, phase=phase))

    # Select a representative Uganda staple (Kampala Maize/Beans if present, else highest-history series)
    latest = feat_df.sort_values([SERIES_ID_COL, DATE_COL]).groupby(SERIES_ID_COL, as_index=False).tail(1)
    pref = latest[
        (latest["country_iso"] == "UGA")
        & latest["commodity"].str.contains("Maize|Beans", case=False, na=False)
    ]
    anchor_row = (pref.iloc[[0]] if not pref.empty else latest.iloc[[0]]).copy().reset_index(drop=True)

    scenarios: list[tuple[str, dict[str, float]]] = [
        ("Baseline (Observed State)", {}),
        ("Local +15% Monthly Supply Spike", {"log_ret_1m": 0.15, "log_price_vs_ma_3m": 0.10}),
        ("Regional East Africa +15% Border Shock", {"regional_med_usd_ret_1m": 0.15, "national_med_ret_1m": 0.10}),
        ("Local -15% Bumper Harvest Drop", {"log_ret_1m": -0.15, "log_price_vs_ma_3m": -0.10}),
        ("FX Depreciation Pressure (+10% Implied FX)", {"implied_fx_ret_1m": 0.10, "national_med_ret_1m": 0.06}),
        ("Combined Local + Regional Crisis (+15% each)", {"log_ret_1m": 0.15, "regional_med_usd_ret_1m": 0.15, "national_med_ret_1m": 0.12}),
    ]

    rows: list[dict[str, Any]] = []
    base_pred: float | None = None
    for label, deltas in scenarios:
        mod = anchor_row.copy()
        for col, delta in deltas.items():
            if col in mod.columns:
                mod[col] = mod[col].astype(float) + float(delta)
        out = predict_with_champion(champ, mod)
        pred_p = float(out["pred_price"][0])
        if base_pred is None:
            base_pred = pred_p
        rows.append(
            {
                "scenario": label,
                "series_id": str(anchor_row[SERIES_ID_COL].iloc[0]),
                "market": str(anchor_row["market"].iloc[0]),
                "commodity": str(anchor_row["commodity"].iloc[0]),
                "currency": str(anchor_row["currency"].iloc[0]),
                "origin_price": round(float(anchor_row[PRICE_COL].iloc[0]), 2),
                "pred_price": round(pred_p, 2),
                "delta_vs_baseline_pct": round((pred_p / max(base_pred, 1e-6) - 1.0) * 100.0, 2),
                "lower_80": round(float(out["lower_80"][0]), 2),
                "upper_80": round(float(out["upper_80"][0]), 2),
            }
        )

    res_df = pd.DataFrame(rows)
    res_df.to_csv(WHAT_IF_CSV, index=False)
    WHAT_IF_JSON.write_text(json.dumps({"phase": phase, "horizon": horizon, "scenarios": rows}, indent=2), encoding="utf-8")

    print_banner(
        f"{PROJECT_NAME} - Shock What-If Simulator (Phase {phase}, h={horizon}m)",
        [
            f"Anchor Series : {rows[0]['market']} - {rows[0]['commodity']} ({rows[0]['currency']})",
            f"Champion      : {champ['display_name']}",
        ],
    )
    table = make_table(
        "What-If Shock Propagation (Model Output Response)",
        [
            ("Scenario", "left", "bold cyan"),
            ("Forecast", "right", "bold green"),
            ("vs Base", "right", "magenta"),
            ("80% Band", "right", "yellow"),
        ],
    )
    for r in rows:
        table.add_row(
            r["scenario"],
            f"{r['pred_price']:,.1f} {r['currency']}",
            f"{r['delta_vs_baseline_pct']:+.2f}%",
            f"[{r['lower_80']:,.0f} .. {r['upper_80']:,.0f}]",
        )
    console.print(table)
    logger.info("what_if_scenarios=%d | saved=%s", len(rows), WHAT_IF_JSON)
    return res_df


if __name__ == "__main__":
    run_shock_what_if()

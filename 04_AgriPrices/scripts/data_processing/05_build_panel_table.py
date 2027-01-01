# ==============================================================================
# FILE: scripts/data_processing/05_build_panel_table.py
# PURPOSE: End-to-end data processing entry point: load raw CSVs, write
#          validation report, clean & standardize prices, compute leakage-free
#          per-series seasonal scales (train-only), and save panel Parquet/CSV.
# ==============================================================================

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    CLEAN_PANEL_CSV,
    CLEAN_PANEL_PARQUET,
    DATE_COL,
    PHASE_CONFIG,
    PRICE_COL,
    PROCESSED_DATA_DIR,
    PROJECT_NAME,
    SEASONAL_SCALE_COL,
    SERIES_ID_COL,
    TRAIN_END_DATE,
    phase_log_stem,
)
from scripts.utils.logging_setup import log_dataframe_summary
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner

load_raw_phase_dataframe = importlib.import_module("scripts.data_processing.02_load_and_harmonize").load_raw_phase_dataframe
_mod_val = importlib.import_module("scripts.data_processing.03_validate_data")
audit_raw_dataframe = _mod_val.audit_raw_dataframe
write_validation_report = _mod_val.write_validation_report
clean_and_normalize_prices = importlib.import_module("scripts.data_processing.04_clean_and_normalize").clean_and_normalize_prices


def compute_train_seasonal_scales(panel_df: pd.DataFrame, train_end: str = TRAIN_END_DATE) -> pd.Series:
    """Compute per-series seasonal-naive MAE scale strictly on train dates (<= train_end)."""
    train_cutoff = pd.Timestamp(train_end)
    train_sub = panel_df[panel_df[DATE_COL] <= train_cutoff].sort_values([SERIES_ID_COL, DATE_COL])

    scales: dict[str, float] = {}
    for sid, grp in train_sub.groupby(SERIES_ID_COL, sort=False):
        s = grp.set_index(DATE_COL)[PRICE_COL]
        # Prefer 12-month seasonal differences; fall back to 1-month differences if sparse
        diff12 = (s - s.shift(12, freq="MS")).dropna().abs()
        if len(diff12) >= 3 and float(diff12.mean()) > 1e-6:
            scales[str(sid)] = float(diff12.mean())
        else:
            diff1 = s.diff().dropna().abs()
            val = float(diff1.mean()) if len(diff1) >= 1 and float(diff1.mean()) > 1e-6 else float(s.mean() * 0.05)
            scales[str(sid)] = max(val, 1e-4)

    # Fallback for any series starting after train_end (won't be in train)
    global_fallback = float(np.median(list(scales.values()))) if scales else 1.0
    return panel_df[SERIES_ID_COL].map(scales).fillna(global_fallback).astype(float)


def build_clean_panel() -> pd.DataFrame:
    logger = get_file_logger(__name__, phase_log_stem("05_build_panel_table"))
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    print_banner(
        f"{PROJECT_NAME} - Step 05: Build Clean Monthly Panel Table",
        [
            f"Active Phase : [bold cyan]{PHASE_CONFIG['name']}[/bold cyan]",
            f"Output       : {CLEAN_PANEL_PARQUET.name}",
        ],
    )

    raw_df = load_raw_phase_dataframe()
    audit = audit_raw_dataframe(raw_df)
    write_validation_report(audit)

    panel_df = clean_and_normalize_prices(raw_df, logger=logger)
    panel_df[SEASONAL_SCALE_COL] = compute_train_seasonal_scales(panel_df)
    log_dataframe_summary(logger, panel_df, f"clean_panel_phase{ACTIVE_PHASE}")

    panel_df.to_parquet(CLEAN_PANEL_PARQUET, index=False)
    panel_df.to_csv(CLEAN_PANEL_CSV, index=False)

    table = make_table(
        f"Clean Monthly Food Price Panel (Phase {ACTIVE_PHASE})",
        [
            ("Country", "left", "bold cyan"),
            ("Rows", "right", "white"),
            ("Series", "right", "yellow"),
            ("Markets", "right", "yellow"),
            ("Commodities", "right", "yellow"),
            ("Actual %", "right", "green"),
        ],
    )
    for iso, grp in panel_df.groupby("country_iso", sort=True):
        table.add_row(
            str(iso),
            f"{len(grp):,}",
            f"{grp[SERIES_ID_COL].nunique():,}",
            f"{grp['market'].nunique():,}",
            f"{grp['commodity'].nunique():,}",
            f"{grp['is_actual'].mean() * 100:.1f}%",
        )
    console.print(table)
    console.print(f"[green]Saved clean panel:[/green] {CLEAN_PANEL_PARQUET}")
    return panel_df


if __name__ == "__main__":
    build_clean_panel()

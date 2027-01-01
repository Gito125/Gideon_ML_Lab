# ==============================================================================
# FILE: scripts/data_processing/02_load_and_harmonize.py
# PURPOSE: Load raw WFP HDX country CSVs for the active phase into a unified
#          DataFrame with canonical types and country ISO identifiers.
# ==============================================================================

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    PHASE_CONFIG,
    PROJECT_NAME,
    RAW_PHASE_DIR,
    REQUIRED_RAW_COLS,
    WFP_COUNTRY_SPECS,
    phase_log_stem,
)
from scripts.utils.logging_setup import log_dataframe_summary
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner


def load_country_csv(iso: str, raw_dir: Path = RAW_PHASE_DIR) -> pd.DataFrame:
    """Load a single WFP country CSV, stripping optional HXL tag row if present."""
    csv_path = raw_dir / f"wfp_food_prices_{iso.lower()}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Raw file not found: {csv_path}. Run scripts/data_processing/01_download_data.py first."
        )
    df = pd.read_csv(csv_path, low_memory=False)
    if not df.empty and str(df.iloc[0, 0]).startswith("#"):
        df = df.iloc[1:].reset_index(drop=True)

    missing = [c for c in REQUIRED_RAW_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"{csv_path.name} missing required columns: {missing}")

    df = df.copy()
    df["country_iso"] = iso.upper()
    df["country_name"] = WFP_COUNTRY_SPECS[iso.upper()]["name"]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for col in ("latitude", "longitude", "price", "usdprice"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ("admin1", "admin2", "market", "category", "commodity", "unit", "priceflag", "pricetype", "currency"):
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip()
    return df


def load_raw_phase_dataframe(countries: list[str] | None = None, raw_dir: Path = RAW_PHASE_DIR) -> pd.DataFrame:
    """Load and concatenate all country CSVs for the active phase."""
    target_countries = list(PHASE_CONFIG["countries"]) if countries is None else list(countries)
    frames = [load_country_csv(iso, raw_dir=raw_dir) for iso in target_countries]
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    logger = get_file_logger(__name__, phase_log_stem("02_load_and_harmonize"))
    print_banner(
        f"{PROJECT_NAME} — Step 02: Load & Harmonize Raw CSVs",
        [f"Active Phase : [bold cyan]{PHASE_CONFIG['name']}[/bold cyan]"],
    )
    df = load_raw_phase_dataframe()
    log_dataframe_summary(logger, df, f"raw_phase{ACTIVE_PHASE}")

    table = make_table(
        f"Loaded Raw Country Coverage (Phase {ACTIVE_PHASE})",
        [
            ("Country", "left", "bold cyan"),
            ("Rows", "right", "white"),
            ("Date Min", "center", "green"),
            ("Date Max", "center", "green"),
            ("Markets", "right", "yellow"),
            ("Commodities", "right", "yellow"),
        ],
    )
    for iso, grp in df.groupby("country_iso", sort=True):
        table.add_row(
            str(iso),
            f"{len(grp):,}",
            str(grp["date"].min().date()),
            str(grp["date"].max().date()),
            f"{grp['market'].nunique():,}",
            f"{grp['commodity'].nunique():,}",
        )
    console.print(table)


if __name__ == "__main__":
    main()

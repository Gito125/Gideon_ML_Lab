# ==============================================================================
# FILE: scripts/data_processing/03_validate_data.py
# PURPOSE: Audit raw food-price records for missingness, non-food leakage,
#          unit diversity, priceflag composition, and negative/zero anomalies.
# ==============================================================================

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    EXCLUDED_CATEGORIES,
    EXCLUDED_COMMODITY_KEYWORDS,
    GENERATED_REPORTS_DIR,
    PHASE_CONFIG,
    PROJECT_NAME,
    UNIT_CONVERSION_MAP,
    VALIDATION_REPORT_MD,
    phase_log_stem,
)
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner

load_raw_phase_dataframe = importlib.import_module("scripts.data_processing.02_load_and_harmonize").load_raw_phase_dataframe


def audit_raw_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """Compute structured data quality checks on the raw harmonized DataFrame."""
    cat_lower = df["category"].fillna("").str.lower()
    comm_lower = df["commodity"].fillna("").str.lower()
    unit_upper = df["unit"].fillna("").str.upper().str.strip()

    kw_mask = pd.Series(False, index=df.index)
    for kw in EXCLUDED_COMMODITY_KEYWORDS:
        kw_mask = kw_mask | comm_lower.str.contains(kw, regex=False)

    non_food_mask = cat_lower.isin(EXCLUDED_CATEGORIES) | kw_mask
    unmapped_unit_mask = ~unit_upper.isin(UNIT_CONVERSION_MAP.keys())
    invalid_price_mask = df["price"].isna() | (df["price"] <= 0)
    missing_date_mask = df["date"].isna()
    actual_mask = df["priceflag"].fillna("").str.lower() == "actual"

    return {
        "n_rows": int(len(df)),
        "n_countries": int(df["country_iso"].nunique()),
        "n_markets": int(df["market"].nunique()),
        "n_commodities": int(df["commodity"].nunique()),
        "date_min": str(df["date"].min().date()) if df["date"].notna().any() else "N/A",
        "date_max": str(df["date"].max().date()) if df["date"].notna().any() else "N/A",
        "missing_date_rows": int(missing_date_mask.sum()),
        "invalid_price_rows": int(invalid_price_mask.sum()),
        "non_food_rows": int(non_food_mask.sum()),
        "unmapped_unit_rows": int(unmapped_unit_mask.sum()),
        "actual_rows": int(actual_mask.sum()),
        "actual_pct": round(float(actual_mask.mean() * 100.0), 2) if len(df) else 0.0,
        "usdprice_pct": round(float(df["usdprice"].notna().mean() * 100.0), 2) if len(df) else 0.0,
        "pricetypes": {str(k): int(v) for k, v in df["pricetype"].value_counts(dropna=False).items()},
        "priceflags": {str(k): int(v) for k, v in df["priceflag"].value_counts(dropna=False).items()},
        "top_unmapped_units": {
            str(k): int(v)
            for k, v in unit_upper[unmapped_unit_mask & (~non_food_mask)].value_counts().head(10).items()
        },
    }


def write_validation_report(audit: dict[str, Any], out_path: Path = VALIDATION_REPORT_MD) -> Path:
    GENERATED_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# Data Validation Report - {PHASE_CONFIG['name']}",
        "",
        f"- **Rows audited:** {audit['n_rows']:,}",
        f"- **Countries / Markets / Commodities:** {audit['n_countries']} / {audit['n_markets']:,} / {audit['n_commodities']:,}",
        f"- **Date span:** `{audit['date_min']}` to `{audit['date_max']}`",
        f"- **Direct `actual` observations:** {audit['actual_rows']:,} ({audit['actual_pct']:.2f}%)",
        f"- **`usdprice` populated:** {audit['usdprice_pct']:.2f}%",
        "",
        "## Quality & Filtering Checks",
        "",
        "| Check | Count | Action in Step 04 |",
        "|---|---:|---|",
        f"| Missing / invalid dates | {audit['missing_date_rows']:,} | Dropped |",
        f"| Missing or `<= 0` prices | {audit['invalid_price_rows']:,} | Dropped |",
        f"| Non-food / wage / fuel / livestock rows | {audit['non_food_rows']:,} | Excluded |",
        f"| Non-standard units (not mass/volume) | {audit['unmapped_unit_rows']:,} | Excluded from standardized per-KG/L panel |",
        "",
        "## Price Types & Flags",
        "",
        f"- **Price types:** `{audit['pricetypes']}`",
        f"- **Price flags:** `{audit['priceflags']}`",
        f"- **Top unmapped food units:** `{audit['top_unmapped_units']}`",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def main() -> None:
    logger = get_file_logger(__name__, phase_log_stem("03_validate_data"))
    print_banner(
        f"{PROJECT_NAME} - Step 03: Data Quality & Integrity Audit",
        [f"Active Phase : [bold cyan]{PHASE_CONFIG['name']}[/bold cyan]"],
    )
    df = load_raw_phase_dataframe()
    audit = audit_raw_dataframe(df)
    report_path = write_validation_report(audit)
    logger.info("validation_audit=%s", audit)

    table = make_table(
        f"Validation Checks (Phase {ACTIVE_PHASE})",
        [("Metric", "left", "cyan"), ("Value", "right", "white")],
    )
    for label, key in [
        ("Raw rows", "n_rows"),
        ("Date span", None),
        ("Direct `actual` rows (%)", "actual_pct"),
        ("Invalid / <=0 prices", "invalid_price_rows"),
        ("Excluded non-food rows", "non_food_rows"),
        ("Unmapped unit rows", "unmapped_unit_rows"),
    ]:
        val = f"{audit['date_min']} .. {audit['date_max']}" if key is None else f"{audit[key]:,}"
        table.add_row(label, str(val))
    console.print(table)
    console.print(f"[green]Validation report saved:[/green] {report_path}")


if __name__ == "__main__":
    main()

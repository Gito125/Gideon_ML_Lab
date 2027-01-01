# ==============================================================================
# FILE: scripts/feature_engineering/03_build_features.py
# PURPOSE: Build horizon-aligned, strictly leakage-free supervised feature
#          tables (h=1, 3, 6 months) and write feature_schema_phase{1,2}.json.
# ==============================================================================

from __future__ import annotations

import argparse
import importlib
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
    ACTIVE_PHASE,
    ALL_HORIZONS,
    CLEAN_PANEL_PARQUET,
    DATE_COL,
    FEATURE_COLUMNS,
    GENERATED_REPORTS_DIR,
    PHASE_CONFIG,
    PRICE_COL,
    PROJECT_NAME,
    SEASONAL_SCALE_COL,
    SERIES_ID_COL,
    SHOCK_MOM_THRESHOLD,
    TARGET_DATE_COL,
    TARGET_LOG_RETURN_COL,
    TARGET_PRICE_COL,
    features_path,
    phase_log_stem,
    phase_report_path,
)
from scripts.utils.logging_setup import log_dataframe_summary
from scripts.utils.terminal_ui import console, get_file_logger, make_progress, make_table, print_banner

add_temporal_lag_features = importlib.import_module("scripts.feature_engineering.01_temporal_lags_and_rolling").add_temporal_lag_features
add_seasonality_and_spatial_features = importlib.import_module("scripts.feature_engineering.02_seasonality_and_spatial").add_seasonality_and_spatial_features


def build_horizon_supervised_frame(enriched_df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Align features at origin date t with exact calendar target at t + horizon months."""
    base = enriched_df.copy()
    base[TARGET_DATE_COL] = base[DATE_COL] + pd.DateOffset(months=horizon)

    # Exact calendar lookup of future price at (series_id, target_date) - handles missing months safely!
    future_lookup = enriched_df[[SERIES_ID_COL, DATE_COL, PRICE_COL, "is_actual"]].rename(
        columns={
            DATE_COL: TARGET_DATE_COL,
            PRICE_COL: TARGET_PRICE_COL,
            "is_actual": "target_is_actual",
        }
    )

    # Also attach exact seasonal-naive anchor P(target_date - 12m) strictly available at origin t (when h <= 12)
    snaive_lookup = enriched_df[[SERIES_ID_COL, DATE_COL, PRICE_COL]].rename(
        columns={
            DATE_COL: "snaive_anchor_date",
            PRICE_COL: "seasonal_naive_price",
        }
    )
    base["snaive_anchor_date"] = base[TARGET_DATE_COL] - pd.DateOffset(months=12)

    merged = base.merge(future_lookup, on=[SERIES_ID_COL, TARGET_DATE_COL], how="inner")
    merged = merged.merge(snaive_lookup, on=[SERIES_ID_COL, "snaive_anchor_date"], how="left")
    merged = merged.drop(columns=["snaive_anchor_date"])

    # Fallback seasonal naive to current price P_t if exact t+h-12m observation was missing
    merged["seasonal_naive_price"] = merged["seasonal_naive_price"].fillna(merged[PRICE_COL])
    merged["naive_price"] = merged[PRICE_COL]

    # Target: horizon log-return log(P_{t+h} / P_t) - enables trees to extrapolate inflation cleanly!
    merged[TARGET_LOG_RETURN_COL] = np.log(merged[TARGET_PRICE_COL] / merged[PRICE_COL].clip(lower=1e-6))
    merged["horizon_months"] = int(horizon)
    merged["is_shock_target"] = (merged[TARGET_LOG_RETURN_COL].abs() >= SHOCK_MOM_THRESHOLD * np.sqrt(horizon)).astype(int)

    # Require at least lag_1 and lag_3 or fill sparse lags cleanly with neutral values after checking
    merged = merged.dropna(subset=["log_price_lag_1", TARGET_LOG_RETURN_COL, SEASONAL_SCALE_COL]).copy()
    for col in FEATURE_COLUMNS:
        if merged[col].isna().any():
            if "lag_" in col:
                merged[col] = merged[col].fillna(merged["log_price"])
            elif "ret_" in col or "accel" in col:
                merged[col] = merged[col].fillna(0.0)
            else:
                merged[col] = merged[col].fillna(0.0)

    return merged.sort_values([TARGET_DATE_COL, SERIES_ID_COL]).reset_index(drop=True)


def build_all_horizon_features(horizons: tuple[int, ...] = ALL_HORIZONS) -> dict[int, pd.DataFrame]:
    logger = get_file_logger(__name__, phase_log_stem("03_build_features"))
    GENERATED_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print_banner(
        f"{PROJECT_NAME} - Feature Engineering (Horizons: {', '.join(f'h={h}m' for h in horizons)})",
        [
            f"Active Phase : [bold cyan]{PHASE_CONFIG['name']}[/bold cyan]",
            f"Input Panel  : {CLEAN_PANEL_PARQUET.name}",
            f"Features     : {len(FEATURE_COLUMNS)} causal temporal, seasonal & spatial features",
        ],
    )

    if not CLEAN_PANEL_PARQUET.exists():
        raise FileNotFoundError(
            f"Clean panel not found: {CLEAN_PANEL_PARQUET}. Run scripts/data_processing/05_build_panel_table.py first."
        )

    panel_df = pd.read_parquet(CLEAN_PANEL_PARQUET)
    enriched = add_temporal_lag_features(panel_df)
    enriched = add_seasonality_and_spatial_features(enriched)

    outputs: dict[int, pd.DataFrame] = {}
    schema_payload: dict[str, Any] = {
        "project": PROJECT_NAME,
        "phase": ACTIVE_PHASE,
        "phase_name": PHASE_CONFIG["name"],
        "n_features": len(FEATURE_COLUMNS),
        "feature_columns": FEATURE_COLUMNS,
        "target_col": TARGET_LOG_RETURN_COL,
        "target_price_col": TARGET_PRICE_COL,
        "horizons": {},
    }

    table = make_table(
        f"Engineered Feature Tables (Phase {ACTIVE_PHASE})",
        [
            ("Horizon", "center", "bold cyan"),
            ("Rows", "right", "white"),
            ("Series", "right", "yellow"),
            ("Target Dates", "center", "green"),
            ("Shock %", "right", "magenta"),
            ("Output File", "left", "dim"),
        ],
    )

    with make_progress() as progress:
        task = progress.add_task("Building horizon feature tables", total=len(horizons))
        for h in horizons:
            feat_df = build_horizon_supervised_frame(enriched, horizon=h)
            out_parquet = features_path(horizon=h, ext="parquet")
            feat_df.to_parquet(out_parquet, index=False)
            log_dataframe_summary(logger, feat_df, f"features_phase{ACTIVE_PHASE}_h{h}")

            shock_pct = float(feat_df["is_shock_target"].mean() * 100.0) if len(feat_df) else 0.0
            dmin = str(feat_df[TARGET_DATE_COL].min().date()) if len(feat_df) else "N/A"
            dmax = str(feat_df[TARGET_DATE_COL].max().date()) if len(feat_df) else "N/A"

            schema_payload["horizons"][str(h)] = {
                "rows": int(len(feat_df)),
                "n_series": int(feat_df[SERIES_ID_COL].nunique()),
                "target_date_min": dmin,
                "target_date_max": dmax,
                "shock_pct": round(shock_pct, 2),
                "parquet": out_parquet.name,
            }
            table.add_row(
                f"h={h}m",
                f"{len(feat_df):,}",
                f"{feat_df[SERIES_ID_COL].nunique():,}",
                f"{dmin} .. {dmax}",
                f"{shock_pct:.1f}%",
                out_parquet.name,
            )
            outputs[h] = feat_df
            progress.advance(task)

    schema_path = phase_report_path("feature_schema", ext="json")
    schema_path.write_text(json.dumps(schema_payload, indent=2), encoding="utf-8")
    console.print(table)
    console.print(f"[green]Feature schema saved:[/green] {schema_path}")
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Build causal multi-horizon feature tables for 04_AgriPrices.")
    parser.add_argument("--horizons", type=int, nargs="+", default=list(ALL_HORIZONS), help="Horizons in months (1 3 6).")
    args = parser.parse_args()
    build_all_horizon_features(tuple(args.horizons))


if __name__ == "__main__":
    main()

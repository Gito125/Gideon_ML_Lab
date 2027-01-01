# ==============================================================================
# FILE: scripts/models/baselines/train.py
# PURPOSE: Mandatory forecasting floor baselines: Last-Value Naive, Seasonal
#          Naive (t-12), Linear Drift, and 3-Month Rolling Mean.
# ==============================================================================

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_HORIZON,
    ACTIVE_PHASE,
    PHASE_CONFIG,
    PRICE_COL,
    PROJECT_NAME,
    SEASONAL_SCALE_COL,
    TARGET_LOG_RETURN_COL,
    TARGET_PRICE_COL,
    oof_predictions_path,
    phase_log_stem,
)
from scripts.evaluation.conformal_intervals import ConformalCalibrator
from scripts.evaluation.metrics import compute_forecast_metrics
from scripts.models.common import build_prediction_frame, load_horizon_splits, reconstruct_price, upsert_leaderboard
from scripts.utils.logging_setup import log_experiment_metrics
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner


def _predict_baseline(df: pd.DataFrame, kind: str, horizon: int) -> np.ndarray:
    p0 = df[PRICE_COL].to_numpy(dtype=float)
    if kind == "naive":
        return p0.copy()
    if kind == "seasonal_naive":
        return df["seasonal_naive_price"].to_numpy(dtype=float)
    if kind == "drift_12m":
        # damped 12-month annualized drift projected h months forward
        ret12 = df["log_ret_12m"].fillna(0.0).to_numpy(dtype=float)
        return reconstruct_price(p0, (ret12 / 12.0) * horizon * 0.5)
    if kind == "rolling_3m":
        # mean-reversion toward 3-month log-price average
        diff = df["log_price_vs_ma_3m"].fillna(0.0).to_numpy(dtype=float)
        return reconstruct_price(p0, -0.5 * diff)
    raise ValueError(f"Unknown baseline kind: {kind}")


def run_baselines(horizon: int = ACTIVE_HORIZON, phase: str = ACTIVE_PHASE) -> list[dict[str, Any]]:
    logger = get_file_logger(__name__, phase_log_stem("train_baselines", phase))
    print_banner(
        f"{PROJECT_NAME} — Baselines (Phase {phase}, h={horizon}m)",
        [f"Active Phase : [bold cyan]{PHASE_CONFIG['name']}[/bold cyan]"],
    )

    splits = load_horizon_splits(horizon=horizon, phase=phase)
    specs = [
        ("baseline_naive", "Baseline: Last-Value Naive", "naive"),
        ("baseline_seasonal_naive", "Baseline: Seasonal Naive (t-12)", "seasonal_naive"),
        ("baseline_drift", "Baseline: Damped Drift (12m)", "drift_12m"),
        ("baseline_rolling3m", "Baseline: 3M Mean-Reversion", "rolling_3m"),
    ]

    table = make_table(
        f"Baseline Floors (Phase {phase}, h={horizon}m)",
        [
            ("Baseline", "left", "bold cyan"),
            ("Val MASE", "right", "bold green"),
            ("Val sMAPE%", "right", "white"),
            ("Test MASE", "right", "yellow"),
            ("Test sMAPE%", "right", "white"),
            ("Test Dir%", "right", "white"),
        ],
    )

    rows: list[dict[str, Any]] = []
    for slug, display_name, kind in specs:
        t0 = time.perf_counter()
        val_p = _predict_baseline(splits.val, kind, horizon)
        test_p = _predict_baseline(splits.test, kind, horizon)

        p0_va = splits.val[PRICE_COL].to_numpy(dtype=float)
        p0_te = splits.test[PRICE_COL].to_numpy(dtype=float)
        val_ret = np.log(np.clip(val_p, 1e-6, None) / np.clip(p0_va, 1e-6, None))
        test_ret = np.log(np.clip(test_p, 1e-6, None) / np.clip(p0_te, 1e-6, None))

        cal = ConformalCalibrator.fit(splits.val[TARGET_LOG_RETURN_COL].to_numpy(), val_ret)
        vb = cal.predict_price_bands(p0_va, val_ret)
        tb = cal.predict_price_bands(p0_te, test_ret)

        val_m = compute_forecast_metrics(
            splits.val[TARGET_PRICE_COL].to_numpy(), val_p, p0_va, splits.val[SEASONAL_SCALE_COL].to_numpy(),
            vb["lower_80"], vb["upper_80"], vb["lower_90"], vb["upper_90"],
        )
        test_m = compute_forecast_metrics(
            splits.test[TARGET_PRICE_COL].to_numpy(), test_p, p0_te, splits.test[SEASONAL_SCALE_COL].to_numpy(),
            tb["lower_80"], tb["upper_80"], tb["lower_90"], tb["upper_90"],
        )

        pred_df = build_prediction_frame(splits, val_p, test_p, cal, val_ret, test_ret)
        pred_df.to_parquet(oof_predictions_path(slug, horizon=horizon, phase=phase), index=False)

        lb_row = {
            "phase": phase,
            "phase_name": PHASE_CONFIG["short_label"],
            "horizon": horizon,
            "family": "Baselines",
            "slug": slug,
            "display_name": display_name,
            "wf_cv_mase": val_m["mase"],
            "val_mase": val_m["mase"],
            "val_rmsse": val_m["rmsse"],
            "val_smape": val_m["smape"],
            "val_dir_acc_pct": val_m["directional_acc_pct"],
            "test_mase": test_m["mase"],
            "test_rmsse": test_m["rmsse"],
            "test_smape": test_m["smape"],
            "test_dir_acc_pct": test_m["directional_acc_pct"],
            "test_cov80_pct": test_m.get("coverage_80_pct"),
            "test_cov90_pct": test_m.get("coverage_90_pct"),
            "fit_seconds": round(time.perf_counter() - t0, 3),
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        upsert_leaderboard(lb_row)
        log_experiment_metrics(logger, slug, "val", val_m, {"kind": kind})
        log_experiment_metrics(logger, slug, "test", test_m, {"kind": kind})
        table.add_row(
            display_name,
            f"{val_m['mase']:.4f}",
            f"{val_m['smape']:.2f}%",
            f"{test_m['mase']:.4f}",
            f"{test_m['smape']:.2f}%",
            f"{test_m['directional_acc_pct']:.1f}%",
        )
        rows.append(lb_row)

    console.print(table)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate baseline floors for 04_AgriPrices.")
    parser.add_argument("--horizon", type=int, default=ACTIVE_HORIZON)
    args = parser.parse_args()
    run_baselines(horizon=args.horizon)


if __name__ == "__main__":
    main()

# ==============================================================================
# FILE: scripts/models/statistical_ts/train.py
# PURPOSE: Classical per-series statistical time-series models (statsmodels):
#          - Per-Series Simple / Holt Damped Exponential Smoothing (ETS)
#          - Per-Series Theta Forecaster
#          - Per-Series AR(1) / ARIMA(1,1,0) on log-prices
# ==============================================================================

from __future__ import annotations

import argparse
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.forecasting.theta import ThetaModel
from statsmodels.tsa.holtwinters import ExponentialSmoothing

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_HORIZON,
    ACTIVE_PHASE,
    CLEAN_PANEL_PARQUET,
    DATE_COL,
    PHASE_CONFIG,
    PRICE_COL,
    PROJECT_NAME,
    SEASONAL_SCALE_COL,
    SERIES_ID_COL,
    TARGET_LOG_RETURN_COL,
    TARGET_PRICE_COL,
    oof_predictions_path,
    phase_log_stem,
)
from scripts.evaluation.conformal_intervals import ConformalCalibrator
from scripts.evaluation.metrics import compute_forecast_metrics
from scripts.models.common import build_prediction_frame, load_horizon_splits, upsert_leaderboard
from scripts.utils.logging_setup import log_experiment_metrics
from scripts.utils.terminal_ui import console, get_file_logger, make_progress, make_table, print_banner


def _forecast_series_stat(history_log_p: np.ndarray, horizon: int, method: str) -> float:
    """Forecast log(P_{t+h}) from strictly causal history <= t using classical TS."""
    last_val = float(history_log_p[-1])
    if len(history_log_p) < 8:
        return last_val
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            if method == "ets":
                seasonal = "add" if len(history_log_p) >= 28 else None
                fit = ExponentialSmoothing(
                    history_log_p,
                    trend="add",
                    damped_trend=True,
                    seasonal=seasonal,
                    seasonal_periods=12 if seasonal else None,
                    initialization_method="estimated",
                ).fit(optimized=True)
                pred = float(fit.forecast(horizon)[-1])
            elif method == "theta":
                tm = ThetaModel(history_log_p, period=12 if len(history_log_p) >= 24 else 1)
                pred = float(tm.fit().forecast(horizon).iloc[-1])
            elif method == "ar_diff":
                diffs = np.diff(history_log_p)
                if len(diffs) < 6 or float(np.std(diffs)) < 1e-6:
                    return last_val
                ar = AutoReg(diffs, lags=min(3, len(diffs) // 3), old_names=False).fit()
                pred_diffs = ar.forecast(steps=horizon)
                pred = last_val + float(np.sum(pred_diffs))
            else:
                pred = last_val
            if not np.isfinite(pred):
                return last_val
            # Guard against unstable statistical explosions (> +-1.5 log-units)
            return float(np.clip(pred, last_val - 1.5, last_val + 1.5))
        except Exception:
            return last_val


def _predict_split_per_series(
    split_df: pd.DataFrame,
    panel_by_series: dict[str, tuple[np.ndarray, np.ndarray]],
    horizon: int,
    method: str,
) -> np.ndarray:
    preds = np.empty(len(split_df), dtype=float)
    sids = split_df[SERIES_ID_COL].to_numpy()
    dates = split_df[DATE_COL].to_numpy(dtype="datetime64[ns]")
    p0s = split_df[PRICE_COL].to_numpy(dtype=float)

    for i in range(len(split_df)):
        sid = str(sids[i])
        entry = panel_by_series.get(sid)
        if entry is None:
            preds[i] = p0s[i]
            continue
        s_dates, s_logp = entry
        idx = int(np.searchsorted(s_dates, dates[i], side="right"))
        if idx < 8:
            preds[i] = p0s[i]
            continue
        # Cap local window at 72 most recent months for crisp CPU speed & regime relevance
        hist = s_logp[max(0, idx - 72) : idx]
        pred_logp = _forecast_series_stat(hist, horizon=horizon, method=method)
        preds[i] = float(np.exp(pred_logp))
    return preds


def run_statistical_ts(horizon: int = ACTIVE_HORIZON, phase: str = ACTIVE_PHASE) -> list[dict[str, Any]]:
    logger = get_file_logger(__name__, phase_log_stem("train_statistical_ts", phase))
    print_banner(
        f"{PROJECT_NAME} — Classical Statistical Time-Series (Phase {phase}, h={horizon}m)",
        [
            f"Active Phase : [bold cyan]{PHASE_CONFIG['name']}[/bold cyan]",
            "Models       : Per-Series Damped ETS, Theta Forecaster, AR(3)-Diff (ARIMA family)",
        ],
    )

    splits = load_horizon_splits(horizon=horizon, phase=phase)
    panel = pd.read_parquet(CLEAN_PANEL_PARQUET).sort_values([SERIES_ID_COL, DATE_COL])
    panel_by_series: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for sid, grp in panel.groupby(SERIES_ID_COL, sort=False):
        panel_by_series[str(sid)] = (
            grp[DATE_COL].to_numpy(dtype="datetime64[ns]"),
            np.log(grp[PRICE_COL].to_numpy(dtype=float).clip(min=1e-6)),
        )

    methods = [
        ("stat_ets_damped", "Statistical: Per-Series Damped ETS", "ets"),
        ("stat_theta", "Statistical: Per-Series Theta", "theta"),
        ("stat_ar3_diff", "Statistical: Per-Series ARIMA/AR(3)-Diff", "ar_diff"),
    ]

    table = make_table(
        f"Classical Per-Series Statistical Forecasters (Phase {phase}, h={horizon}m)",
        [
            ("Model", "left", "bold cyan"),
            ("Val MASE", "right", "bold green"),
            ("Val sMAPE%", "right", "white"),
            ("Test MASE", "right", "yellow"),
            ("Test sMAPE%", "right", "white"),
            ("Fit (s)", "right", "dim"),
        ],
    )

    rows: list[dict[str, Any]] = []
    with make_progress() as progress:
        task = progress.add_task("Running per-series statistical models", total=len(methods))
        for slug, display_name, method in methods:
            t0 = time.perf_counter()
            val_p = _predict_split_per_series(splits.val, panel_by_series, horizon, method)
            test_p = _predict_split_per_series(splits.test, panel_by_series, horizon, method)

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
            fit_sec = round(time.perf_counter() - t0, 2)

            pred_df = build_prediction_frame(splits, val_p, test_p, cal, val_ret, test_ret)
            pred_df.to_parquet(oof_predictions_path(slug, horizon=horizon, phase=phase), index=False)

            lb_row = {
                "phase": phase,
                "phase_name": PHASE_CONFIG["short_label"],
                "horizon": horizon,
                "family": "Statistical TS",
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
                "fit_seconds": fit_sec,
                "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            upsert_leaderboard(lb_row)
            log_experiment_metrics(logger, slug, "val", val_m, {"method": method})
            log_experiment_metrics(logger, slug, "test", test_m, {"method": method})
            table.add_row(
                display_name,
                f"{val_m['mase']:.4f}",
                f"{val_m['smape']:.2f}%",
                f"{test_m['mase']:.4f}",
                f"{test_m['smape']:.2f}%",
                f"{fit_sec:.1f}",
            )
            rows.append(lb_row)
            progress.advance(task)

    console.print(table)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run classical per-series statistical TS forecasters.")
    parser.add_argument("--horizon", type=int, default=ACTIVE_HORIZON)
    args = parser.parse_args()
    run_statistical_ts(horizon=args.horizon)


if __name__ == "__main__":
    main()

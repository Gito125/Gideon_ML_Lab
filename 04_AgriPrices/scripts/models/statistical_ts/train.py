# ==============================================================================
# FILE: scripts/models/statistical_ts/train.py
# PURPOSE: Fast, strictly causal classical per-series statistical time-series
#          models (statsmodels):
#          - Per-Series Damped ETS (Holt-Winters Exponential Smoothing)
#          - Per-Series Theta Forecaster
#          - Per-Series AR(3)-Diff (ARIMA family)
#
#          Speed & Leakage Design:
#          Each series's smoothing/AR parameters are fitted ONCE strictly on
#          history <= split cutoff (Train for Val; Train+Val for Test), then
#          applied recursively forward causally to produce h-step forecasts.
#          Parallelized across CPU cores with a live Rich progress bar.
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
from joblib import Parallel, delayed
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
    TRAIN_END_DATE,
    VAL_END_DATE,
    oof_predictions_path,
    phase_log_stem,
)
from scripts.evaluation.conformal_intervals import ConformalCalibrator
from scripts.evaluation.metrics import compute_forecast_metrics
from scripts.models.common import build_prediction_frame, load_horizon_splits, upsert_leaderboard
from scripts.utils.logging_setup import log_experiment_metrics
from scripts.utils.terminal_ui import console, get_file_logger, make_progress, make_table, print_banner


def _fit_ets_params(hist: np.ndarray) -> tuple[float, float, float]:
    """Fit damped Holt linear ETS parameters (alpha, beta, phi) on strictly causal history."""
    if len(hist) < 10:
        return (0.35, 0.05, 0.85)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            fit = ExponentialSmoothing(
                hist[-72:],
                trend="add",
                damped_trend=True,
                seasonal=None,
                initialization_method="estimated",
            ).fit(optimized=True, use_brute=False)
            alpha = float(np.clip(fit.params.get("smoothing_level", 0.35), 0.05, 0.95))
            beta = float(np.clip(fit.params.get("smoothing_trend", 0.05), 0.0, 0.5))
            phi = float(np.clip(fit.params.get("damping_trend", 0.85), 0.5, 0.98))
            return (alpha, beta, phi)
        except Exception:
            return (0.35, 0.05, 0.85)


def _fit_theta_params(hist: np.ndarray) -> tuple[float, float]:
    """Fit Theta model SES alpha & linear drift strictly on causal history."""
    if len(hist) < 10:
        return (0.3, 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            y = hist[-72:]
            tm = ThetaModel(y, period=12 if len(y) >= 24 else 1, deseasonalize=False).fit()
            alpha = float(np.clip(tm.params.get("alpha", 0.3), 0.05, 0.95))
            drift = float(np.clip(tm.params.get("b0", 0.0), -0.05, 0.05))
            return (alpha, drift)
        except Exception:
            return (0.3, 0.0)


def _fit_ar3_params(hist: np.ndarray) -> np.ndarray:
    """Fast closed-form OLS AR(3) on first-differenced log-prices (strictly causal)."""
    diffs = np.diff(hist[-96:])
    if len(diffs) < 10 or float(np.std(diffs)) < 1e-6:
        return np.zeros(4, dtype=float)
    X = np.column_stack([np.ones(len(diffs) - 3), diffs[2:-1], diffs[1:-2], diffs[:-3]])
    y = diffs[3:]
    # Ridge-stabilized OLS so coefficients never explode on short/noisy markets
    reg = np.diag([0.0, 0.5, 0.5, 0.5])
    try:
        coef = np.linalg.solve(X.T @ X + reg, X.T @ y)
        return np.clip(coef, -0.8, 0.8)
    except Exception:
        return np.zeros(4, dtype=float)


def _roll_ets(series_logp: np.ndarray, alpha: float, beta: float, phi: float, horizon: int) -> np.ndarray:
    """Causal recursive Holt damped smoothing + h-step forecast at every index t."""
    n = len(series_logp)
    out = np.empty(n, dtype=float)
    level = float(series_logp[0])
    trend = float(series_logp[1] - series_logp[0]) if n > 1 else 0.0
    phi_sum = sum(phi ** k for k in range(1, horizon + 1))
    for i in range(n):
        y = float(series_logp[i])
        if i > 0:
            prev_level = level
            level = alpha * y + (1.0 - alpha) * (level + phi * trend)
            trend = beta * (level - prev_level) + (1.0 - beta) * phi * trend
        pred = level + phi_sum * trend
        out[i] = float(np.clip(pred, y - 1.2, y + 1.2))
    return out


def _roll_theta(series_logp: np.ndarray, alpha: float, drift: float, horizon: int) -> np.ndarray:
    """Causal recursive Theta forecast (SES level + damped linear drift) at every index t."""
    n = len(series_logp)
    out = np.empty(n, dtype=float)
    level = float(series_logp[0])
    for i in range(n):
        y = float(series_logp[i])
        if i > 0:
            level = alpha * y + (1.0 - alpha) * level
        # Standard Theta combination: SES + 0.5 * drift * (horizon - 1 + 1/alpha)
        pred = level + 0.5 * drift * (horizon + (1.0 / max(alpha, 0.05) - 1.0) * 0.25)
        out[i] = float(np.clip(pred, y - 1.2, y + 1.2))
    return out


def _roll_ar3(series_logp: np.ndarray, coef: np.ndarray, horizon: int) -> np.ndarray:
    """Causal recursive multi-step AR(3)-Diff forecast at every index t."""
    n = len(series_logp)
    out = series_logp.copy()
    c0, c1, c2, c3 = float(coef[0]), float(coef[1]), float(coef[2]), float(coef[3])
    for i in range(3, n):
        d1 = float(series_logp[i] - series_logp[i - 1])
        d2 = float(series_logp[i - 1] - series_logp[i - 2])
        d3 = float(series_logp[i - 2] - series_logp[i - 3])
        acc = 0.0
        for _ in range(horizon):
            d_next = float(np.clip(c0 + c1 * d1 + c2 * d2 + c3 * d3, -0.35, 0.35))
            acc += d_next
            d3, d2, d1 = d2, d1, d_next
        out[i] = float(np.clip(series_logp[i] + acc, series_logp[i] - 1.2, series_logp[i] + 1.2))
    return out


def _forecast_series_stat(history_log_p: np.ndarray, horizon: int, method: str) -> float:
    """Single-series causal helper (kept for unit/smoke tests & interactive calls)."""
    arr = np.asarray(history_log_p, dtype=float)
    if len(arr) < 8:
        return float(arr[-1])
    if method == "ets":
        a, b, p = _fit_ets_params(arr)
        return float(_roll_ets(arr, a, b, p, horizon)[-1])
    if method == "theta":
        a, d = _fit_theta_params(arr)
        return float(_roll_theta(arr, a, d, horizon)[-1])
    if method == "ar_diff":
        c = _fit_ar3_params(arr)
        return float(_roll_ar3(arr, c, horizon)[-1])
    return float(arr[-1])


def _process_one_series(
    sid: str,
    s_dates: np.ndarray,
    s_logp: np.ndarray,
    val_cutoff: np.datetime64,
    test_cutoff: np.datetime64,
    horizon: int,
    method: str,
) -> tuple[str, dict[np.datetime64, float], dict[np.datetime64, float]]:
    """Fit parameters strictly before val_cutoff (for Val) and before test_cutoff (for Test)."""
    tr_mask = s_dates <= val_cutoff
    tr_va_mask = s_dates <= test_cutoff

    def _fit_and_roll(fit_hist: np.ndarray) -> np.ndarray:
        if method == "ets":
            a, b, p = _fit_ets_params(fit_hist)
            return _roll_ets(s_logp, a, b, p, horizon)
        if method == "theta":
            a, d = _fit_theta_params(fit_hist)
            return _roll_theta(s_logp, a, d, horizon)
        c = _fit_ar3_params(fit_hist)
        return _roll_ar3(s_logp, c, horizon)

    val_roll = _fit_and_roll(s_logp[tr_mask] if tr_mask.sum() >= 6 else s_logp[:6])
    test_roll = _fit_and_roll(s_logp[tr_va_mask] if tr_va_mask.sum() >= 6 else s_logp[:6])

    val_map = {s_dates[i]: float(np.exp(val_roll[i])) for i in range(len(s_dates))}
    test_map = {s_dates[i]: float(np.exp(test_roll[i])) for i in range(len(s_dates))}
    return sid, val_map, test_map


def run_statistical_ts(horizon: int = ACTIVE_HORIZON, phase: str = ACTIVE_PHASE) -> list[dict[str, Any]]:
    logger = get_file_logger(__name__, phase_log_stem("train_statistical_ts", phase))
    print_banner(
        f"{PROJECT_NAME} - Classical Statistical Time-Series (Phase {phase}, h={horizon}m)",
        [
            f"Active Phase : [bold cyan]{PHASE_CONFIG['name']}[/bold cyan]",
            "Models       : Per-Series Damped ETS, Theta Forecaster, AR(3)-Diff (4-core parallel)",
        ],
    )

    splits = load_horizon_splits(horizon=horizon, phase=phase)
    panel = pd.read_parquet(CLEAN_PANEL_PARQUET).sort_values([SERIES_ID_COL, DATE_COL])

    # Only fit series that appear in val or test
    needed_sids = set(splits.val[SERIES_ID_COL].unique()) | set(splits.test[SERIES_ID_COL].unique())
    series_items: list[tuple[str, np.ndarray, np.ndarray]] = []
    for sid, grp in panel.groupby(SERIES_ID_COL, sort=False):
        sid_str = str(sid)
        if sid_str in needed_sids:
            series_items.append(
                (
                    sid_str,
                    grp[DATE_COL].to_numpy(dtype="datetime64[ns]"),
                    np.log(grp[PRICE_COL].to_numpy(dtype=float).clip(min=1e-6)),
                )
            )

    val_cutoff = np.datetime64(pd.Timestamp(TRAIN_END_DATE))
    test_cutoff = np.datetime64(pd.Timestamp(VAL_END_DATE))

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
        task = progress.add_task(f"Fitting {len(series_items)} series x 3 stat models", total=len(methods))
        for slug, display_name, method in methods:
            t0 = time.perf_counter()
            fitted = Parallel(n_jobs=4, prefer="processes")(
                delayed(_process_one_series)(sid, dts, lp, val_cutoff, test_cutoff, horizon, method)
                for sid, dts, lp in series_items
            )
            val_lookup = {sid: vmap for sid, vmap, _ in fitted}
            test_lookup = {sid: tmap for sid, _, tmap in fitted}

            def _lookup(df: pd.DataFrame, lkp: dict[str, dict[np.datetime64, float]]) -> np.ndarray:
                sids = df[SERIES_ID_COL].to_numpy()
                dts = df[DATE_COL].to_numpy(dtype="datetime64[ns]")
                p0s = df[PRICE_COL].to_numpy(dtype=float)
                return np.array(
                    [lkp.get(str(sids[i]), {}).get(dts[i], p0s[i]) for i in range(len(df))],
                    dtype=float,
                )

            val_p = _lookup(splits.val, val_lookup)
            test_p = _lookup(splits.test, test_lookup)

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
            log_experiment_metrics(logger, slug, "val", val_m, {"method": method, "n_series": len(series_items)})
            log_experiment_metrics(logger, slug, "test", test_m, {"method": method, "n_series": len(series_items)})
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
    parser = argparse.ArgumentParser(description="Run fast parallel classical per-series statistical TS forecasters.")
    parser.add_argument("--horizon", type=int, default=ACTIVE_HORIZON)
    args = parser.parse_args()
    run_statistical_ts(horizon=args.horizon)


if __name__ == "__main__":
    main()

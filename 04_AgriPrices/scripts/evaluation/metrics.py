# ==============================================================================
# FILE: scripts/evaluation/metrics.py
# PURPOSE: Scale-free & currency-agnostic forecasting metrics (MASE, RMSSE,
#          sMAPE, MAE, RMSE, Directional Accuracy, and Conformal Interval scores).
# ==============================================================================

from __future__ import annotations

import numpy as np
from sklearn.metrics import r2_score


def compute_forecast_metrics(
    y_true_price: np.ndarray,
    y_pred_price: np.ndarray,
    origin_price: np.ndarray,
    seasonal_scale: np.ndarray,
    lower_80: np.ndarray | None = None,
    upper_80: np.ndarray | None = None,
    lower_90: np.ndarray | None = None,
    upper_90: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute comprehensive point & interval forecasting metrics."""
    yt = np.asarray(y_true_price, dtype=float)
    yp = np.clip(np.asarray(y_pred_price, dtype=float), 1e-6, None)
    p0 = np.clip(np.asarray(origin_price, dtype=float), 1e-6, None)
    sc = np.clip(np.asarray(seasonal_scale, dtype=float), 1e-6, None)

    abs_err = np.abs(yt - yp)
    scaled_err = abs_err / sc
    mase = float(np.mean(scaled_err))
    rmsse = float(np.sqrt(np.mean(scaled_err ** 2)))
    smape = float(100.0 * np.mean(2.0 * abs_err / (np.abs(yt) + np.abs(yp) + 1e-8)))
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    medae = float(np.median(abs_err))

    true_ret = np.log(np.clip(yt, 1e-6, None) / p0)
    pred_ret = np.log(yp / p0)
    log_ret_rmse = float(np.sqrt(np.mean((true_ret - pred_ret) ** 2)))
    r2_ret = float(r2_score(true_ret, pred_ret)) if len(yt) >= 2 else 0.0

    # Directional accuracy: does sign of predicted price move match actual sign?
    dir_acc = float(np.mean(np.sign(true_ret) == np.sign(pred_ret)) * 100.0)

    metrics: dict[str, float] = {
        "mase": round(mase, 5),
        "rmsse": round(rmsse, 5),
        "smape": round(smape, 4),
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "medae": round(medae, 4),
        "log_ret_rmse": round(log_ret_rmse, 5),
        "r2_returns": round(r2_ret, 5),
        "directional_acc_pct": round(dir_acc, 2),
        "n_obs": float(len(yt)),
    }

    if lower_80 is not None and upper_80 is not None:
        lo = np.asarray(lower_80, dtype=float)
        hi = np.asarray(upper_80, dtype=float)
        cov80 = float(np.mean((yt >= lo) & (yt <= hi)) * 100.0)
        alpha = 0.20
        wink80 = (hi - lo) + (2.0 / alpha) * np.maximum(lo - yt, 0.0) + (2.0 / alpha) * np.maximum(yt - hi, 0.0)
        metrics["coverage_80_pct"] = round(cov80, 2)
        metrics["winkler_80_scaled"] = round(float(np.mean(wink80 / sc)), 5)

    if lower_90 is not None and upper_90 is not None:
        lo = np.asarray(lower_90, dtype=float)
        hi = np.asarray(upper_90, dtype=float)
        cov90 = float(np.mean((yt >= lo) & (yt <= hi)) * 100.0)
        alpha = 0.10
        wink90 = (hi - lo) + (2.0 / alpha) * np.maximum(lo - yt, 0.0) + (2.0 / alpha) * np.maximum(yt - hi, 0.0)
        metrics["coverage_90_pct"] = round(cov90, 2)
        metrics["winkler_90_scaled"] = round(float(np.mean(wink90 / sc)), 5)

    return metrics

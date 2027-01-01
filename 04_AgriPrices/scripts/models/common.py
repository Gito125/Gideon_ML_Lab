# ==============================================================================
# FILE: scripts/models/common.py
# PURPOSE: Shared training, walk-forward CV, leaderboard persistence, conformal
#          calibration, and artifact I/O across all 11 model families.
# ==============================================================================

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd

from scripts.config import (
    ACTIVE_HORIZON,
    ACTIVE_PHASE,
    DATE_COL,
    FEATURE_COLUMNS,
    GENERATED_REPORTS_DIR,
    LEADERBOARD_CSV,
    MODELS_DIR,
    PHASE_CONFIG,
    PRICE_COL,
    PROCESSED_DATA_DIR,
    SEASONAL_SCALE_COL,
    SERIES_ID_COL,
    TARGET_DATE_COL,
    TARGET_LOG_RETURN_COL,
    TARGET_PRICE_COL,
    features_path,
    model_artifact_path,
    oof_predictions_path,
)
from scripts.evaluation.conformal_intervals import ConformalCalibrator
from scripts.evaluation.metrics import compute_forecast_metrics
from scripts.evaluation.splits import TemporalSplits, iter_walk_forward_folds, make_temporal_splits
from scripts.utils.logging_setup import log_experiment_metrics
from scripts.utils.terminal_ui import console, make_table


def load_horizon_splits(horizon: int = ACTIVE_HORIZON, phase: str = ACTIVE_PHASE) -> TemporalSplits:
    """Load engineered horizon parquet and return chronological Train/Val/Test splits."""
    path = features_path(horizon=horizon, phase=phase, ext="parquet")
    if not path.exists():
        raise FileNotFoundError(
            f"Engineered features not found: {path}. Run scripts/feature_engineering/03_build_features.py first."
        )
    df = pd.read_parquet(path)
    return make_temporal_splits(df)


def reconstruct_price(origin_price: np.ndarray, pred_log_ret: np.ndarray) -> np.ndarray:
    """Convert predicted horizon log-returns back to strictly positive local prices."""
    clipped = np.clip(np.asarray(pred_log_ret, dtype=float), -2.5, 2.5)
    return np.clip(np.asarray(origin_price, dtype=float), 1e-6, None) * np.exp(clipped)


def upsert_leaderboard(row: dict[str, Any]) -> pd.DataFrame:
    """Upsert a model result row into reports/generated/model_leaderboard_all_phases.csv."""
    GENERATED_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame([row])
    if LEADERBOARD_CSV.exists():
        existing = pd.read_csv(LEADERBOARD_CSV)
        mask = (
            (existing["phase"].astype(str) == str(row["phase"]))
            & (existing["horizon"].astype(int) == int(row["horizon"]))
            & (existing["slug"].astype(str) == str(row["slug"]))
        )
        combined = pd.concat([existing[~mask], new_df], ignore_index=True)
    else:
        combined = new_df
    combined = combined.sort_values(["phase", "horizon", "val_mase"], ascending=[True, True, True]).reset_index(drop=True)
    combined.to_csv(LEADERBOARD_CSV, index=False)
    return combined


def build_prediction_frame(
    splits: TemporalSplits,
    val_pred_price: np.ndarray,
    test_pred_price: np.ndarray,
    calibrator: ConformalCalibrator,
    val_pred_ret: np.ndarray,
    test_pred_ret: np.ndarray,
) -> pd.DataFrame:
    """Assemble standardized val + test prediction DataFrame with conformal bands."""
    keep_cols = [
        c for c in (
            SERIES_ID_COL,
            "country_iso",
            "market",
            "commodity",
            "pricetype",
            "std_unit",
            "currency",
            DATE_COL,
            TARGET_DATE_COL,
            PRICE_COL,
            TARGET_PRICE_COL,
            TARGET_LOG_RETURN_COL,
            SEASONAL_SCALE_COL,
            "seasonal_naive_price",
            "is_shock_target",
            "target_is_actual",
        )
        if c in splits.val.columns
    ]

    val_out = splits.val[keep_cols].copy()
    val_out["split"] = "val"
    val_out["pred_log_return"] = val_pred_ret
    val_out["pred_price"] = val_pred_price
    vb = calibrator.predict_price_bands(splits.val[PRICE_COL].to_numpy(), val_pred_ret)
    for k, v in vb.items():
        val_out[k] = v

    test_out = splits.test[keep_cols].copy()
    test_out["split"] = "test"
    test_out["pred_log_return"] = test_pred_ret
    test_out["pred_price"] = test_pred_price
    tb = calibrator.predict_price_bands(splits.test[PRICE_COL].to_numpy(), test_pred_ret)
    for k, v in tb.items():
        test_out[k] = v

    return pd.concat([val_out, test_out], ignore_index=True)


def train_and_evaluate_regressor_candidates(
    family: str,
    candidates: list[tuple[str, str, Callable[[], Any], dict[str, Any]]],
    horizon: int = ACTIVE_HORIZON,
    phase: str = ACTIVE_PHASE,
    logger: logging.Logger | None = None,
    feature_cols: list[str] = FEATURE_COLUMNS,
) -> list[dict[str, Any]]:
    """Train, walk-forward validate, calibrate, and persist a family of regression models."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    splits = load_horizon_splits(horizon=horizon, phase=phase)
    wf_folds = iter_walk_forward_folds(splits.train)

    X_tr = splits.train[feature_cols].to_numpy(dtype=np.float32)
    y_tr = splits.train[TARGET_LOG_RETURN_COL].to_numpy(dtype=np.float32)
    X_va = splits.val[feature_cols].to_numpy(dtype=np.float32)
    y_va = splits.val[TARGET_LOG_RETURN_COL].to_numpy(dtype=np.float32)
    X_te = splits.test[feature_cols].to_numpy(dtype=np.float32)

    p0_va = splits.val[PRICE_COL].to_numpy(dtype=float)
    yt_va = splits.val[TARGET_PRICE_COL].to_numpy(dtype=float)
    sc_va = splits.val[SEASONAL_SCALE_COL].to_numpy(dtype=float)

    p0_te = splits.test[PRICE_COL].to_numpy(dtype=float)
    yt_te = splits.test[TARGET_PRICE_COL].to_numpy(dtype=float)
    sc_te = splits.test[SEASONAL_SCALE_COL].to_numpy(dtype=float)

    # Full train+val for final refit (used strictly for test prediction after val selection)
    X_tr_va = np.vstack([X_tr, X_va])
    y_tr_va = np.concatenate([y_tr, y_va])

    table = make_table(
        f"{family} Models (Phase {phase}, h={horizon}m)",
        [
            ("Model", "left", "bold cyan"),
            ("WF-CV MASE", "right", "yellow"),
            ("Val MASE", "right", "bold green"),
            ("Val sMAPE%", "right", "white"),
            ("Val Dir%", "right", "white"),
            ("Fit (s)", "right", "dim"),
        ],
    )

    results: list[dict[str, Any]] = []
    for slug, display_name, factory, params in candidates:
        t0 = time.perf_counter()

        # 1. Walk-forward CV inside Train
        wf_mases: list[float] = []
        for _, f_tr, f_va in wf_folds:
            m_cv = factory()
            m_cv.fit(f_tr[feature_cols].to_numpy(dtype=np.float32), f_tr[TARGET_LOG_RETURN_COL].to_numpy(dtype=np.float32))
            f_pred_ret = np.asarray(m_cv.predict(f_va[feature_cols].to_numpy(dtype=np.float32)), dtype=float)
            f_pred_p = reconstruct_price(f_va[PRICE_COL].to_numpy(), f_pred_ret)
            fm = compute_forecast_metrics(
                f_va[TARGET_PRICE_COL].to_numpy(),
                f_pred_p,
                f_va[PRICE_COL].to_numpy(),
                f_va[SEASONAL_SCALE_COL].to_numpy(),
            )
            wf_mases.append(fm["mase"])
        wf_cv_mase = float(np.mean(wf_mases)) if wf_mases else float("nan")

        # 2. Fit on Train -> evaluate & calibrate conformal bands on Val
        model_val = factory()
        model_val.fit(X_tr, y_tr)
        val_pred_ret = np.asarray(model_val.predict(X_va), dtype=float)
        val_pred_price = reconstruct_price(p0_va, val_pred_ret)
        calibrator = ConformalCalibrator.fit(y_va, val_pred_ret)
        val_bands = calibrator.predict_price_bands(p0_va, val_pred_ret)
        val_metrics = compute_forecast_metrics(
            yt_va,
            val_pred_price,
            p0_va,
            sc_va,
            lower_80=val_bands["lower_80"],
            upper_80=val_bands["upper_80"],
            lower_90=val_bands["lower_90"],
            upper_90=val_bands["upper_90"],
        )

        # 3. Refit on Train+Val for untouched Test predictions (using val-fitted calibrator)
        model_final = factory()
        model_final.fit(X_tr_va, y_tr_va)
        test_pred_ret = np.asarray(model_final.predict(X_te), dtype=float)
        test_pred_price = reconstruct_price(p0_te, test_pred_ret)
        test_bands = calibrator.predict_price_bands(p0_te, test_pred_ret)
        test_metrics = compute_forecast_metrics(
            yt_te,
            test_pred_price,
            p0_te,
            sc_te,
            lower_80=test_bands["lower_80"],
            upper_80=test_bands["upper_80"],
            lower_90=test_bands["lower_90"],
            upper_90=test_bands["upper_90"],
        )
        fit_sec = round(time.perf_counter() - t0, 2)

        # Save prediction parquet (for ensemble stacking & audits) and model bundle
        pred_df = build_prediction_frame(splits, val_pred_price, test_pred_price, calibrator, val_pred_ret, test_pred_ret)
        pred_df.to_parquet(oof_predictions_path(slug, horizon=horizon, phase=phase), index=False)

        artifact = {
            "slug": slug,
            "display_name": display_name,
            "family": family,
            "phase": phase,
            "horizon": horizon,
            "feature_columns": list(feature_cols),
            "model_val": model_val,
            "model": model_final,
            "calibrator": calibrator,
            "params": params,
            "wf_cv_mase": round(wf_cv_mase, 5),
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        joblib.dump(artifact, model_artifact_path(slug, horizon=horizon, phase=phase))

        lb_row = {
            "phase": phase,
            "phase_name": PHASE_CONFIG["short_label"],
            "horizon": horizon,
            "family": family,
            "slug": slug,
            "display_name": display_name,
            "wf_cv_mase": round(wf_cv_mase, 5),
            "val_mase": val_metrics["mase"],
            "val_rmsse": val_metrics["rmsse"],
            "val_smape": val_metrics["smape"],
            "val_dir_acc_pct": val_metrics["directional_acc_pct"],
            "test_mase": test_metrics["mase"],
            "test_rmsse": test_metrics["rmsse"],
            "test_smape": test_metrics["smape"],
            "test_dir_acc_pct": test_metrics["directional_acc_pct"],
            "test_cov80_pct": test_metrics.get("coverage_80_pct"),
            "test_cov90_pct": test_metrics.get("coverage_90_pct"),
            "fit_seconds": fit_sec,
            "trained_at_utc": artifact["trained_at_utc"],
        }
        upsert_leaderboard(lb_row)
        if logger:
            log_experiment_metrics(logger, slug, "val", val_metrics, params)
            log_experiment_metrics(logger, slug, "test", test_metrics, params)

        table.add_row(
            display_name,
            f"{wf_cv_mase:.4f}",
            f"{val_metrics['mase']:.4f}",
            f"{val_metrics['smape']:.2f}%",
            f"{val_metrics['directional_acc_pct']:.1f}%",
            f"{fit_sec:.1f}",
        )
        results.append(lb_row)

    console.print(table)
    return results

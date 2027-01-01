# ==============================================================================
# FILE: scripts/models/ensemble/train.py
# PURPOSE: Combine diverse forecasting families strictly using Validation
#          (Equal Blend, Optimal Non-Negative Weighted Blend, Huber Meta-Stacker),
#          select Champion by Validation MASE, run untouched Test evaluation,
#          and emit test_finalists_summary_phase{1,2}.json + learning_curve CSV.
# ==============================================================================

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.optimize import minimize
from sklearn.linear_model import HuberRegressor, Ridge

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_HORIZON,
    ACTIVE_PHASE,
    FEATURE_COLUMNS,
    GENERATED_REPORTS_DIR,
    LEADERBOARD_CSV,
    LEARNING_CURVE_CSV,
    MODELS_DIR,
    PHASE_CONFIG,
    PRICE_COL,
    PROBLEM_STATEMENT,
    PROJECT_NAME,
    PROJECT_SLUG,
    RANDOM_SEED,
    RESEARCH_QUESTION,
    SEASONAL_SCALE_COL,
    TARGET_LOG_RETURN_COL,
    TARGET_PRICE_COL,
    TEST_FINALISTS_SUMMARY_JSON,
    model_artifact_path,
    oof_predictions_path,
    phase_log_stem,
)
from scripts.evaluation.conformal_intervals import ConformalCalibrator
from scripts.evaluation.metrics import compute_forecast_metrics
from scripts.models.common import build_prediction_frame, load_horizon_splits, reconstruct_price, upsert_leaderboard
from scripts.utils.logging_setup import log_experiment_metrics
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner


def _load_member_predictions(slug: str, horizon: int, phase: str) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_parquet(oof_predictions_path(slug, horizon=horizon, phase=phase))
    val_ret = df[df["split"] == "val"]["pred_log_return"].to_numpy(dtype=float)
    test_ret = df[df["split"] == "test"]["pred_log_return"].to_numpy(dtype=float)
    return val_ret, test_ret


def _optimize_nonneg_weights(val_mat: np.ndarray, y_val_price: np.ndarray, p0_val: np.ndarray, sc_val: np.ndarray) -> np.ndarray:
    k = val_mat.shape[1]
    w0 = np.full(k, 1.0 / k, dtype=float)

    def obj(w: np.ndarray) -> float:
        pred_ret = val_mat @ w
        pred_p = reconstruct_price(p0_val, pred_ret)
        return float(np.mean(np.abs(y_val_price - pred_p) / np.clip(sc_val, 1e-6, None)))

    res = minimize(
        obj,
        w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
    )
    w = np.clip(res.x, 0.0, 1.0)
    return w / max(float(np.sum(w)), 1e-8)


def _compute_learning_curve(splits: Any, phase: str, horizon: int) -> pd.DataFrame:
    """Measure how validation & test MASE improve as training history grows (20%..100%)."""
    X_tr = splits.train[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_tr = splits.train[TARGET_LOG_RETURN_COL].to_numpy(dtype=np.float32)
    X_va = splits.val[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    X_te = splits.test[FEATURE_COLUMNS].to_numpy(dtype=np.float32)

    rows = []
    for frac in (0.2, 0.4, 0.6, 0.8, 1.0):
        # Chronological suffix (most recent frac of train history)
        n_use = max(int(len(X_tr) * frac), 50)
        start_idx = len(X_tr) - n_use
        m = LGBMRegressor(
            objective="huber", alpha=0.10, n_estimators=400, learning_rate=0.03,
            num_leaves=31, min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
            n_jobs=4, random_state=RANDOM_SEED, verbose=-1,
        )
        m.fit(X_tr[start_idx:], y_tr[start_idx:])
        vp = reconstruct_price(splits.val[PRICE_COL].to_numpy(), m.predict(X_va))
        tp = reconstruct_price(splits.test[PRICE_COL].to_numpy(), m.predict(X_te))
        vm = compute_forecast_metrics(splits.val[TARGET_PRICE_COL].to_numpy(), vp, splits.val[PRICE_COL].to_numpy(), splits.val[SEASONAL_SCALE_COL].to_numpy())
        tm = compute_forecast_metrics(splits.test[TARGET_PRICE_COL].to_numpy(), tp, splits.test[PRICE_COL].to_numpy(), splits.test[SEASONAL_SCALE_COL].to_numpy())
        rows.append({
            "phase": phase,
            "horizon": horizon,
            "train_fraction": frac,
            "n_train_rows": n_use,
            "val_mase": vm["mase"],
            "test_mase": tm["mase"],
            "val_smape": vm["smape"],
            "test_smape": tm["smape"],
        })
    lc_df = pd.DataFrame(rows)
    if horizon == ACTIVE_HORIZON:
        lc_df.to_csv(LEARNING_CURVE_CSV, index=False)
    return lc_df


def run_ensemble_and_finalists(horizon: int = ACTIVE_HORIZON, phase: str = ACTIVE_PHASE) -> dict[str, Any]:
    logger = get_file_logger(__name__, phase_log_stem("train_ensemble", phase))
    GENERATED_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print_banner(
        f"{PROJECT_NAME} — Multi-Family Ensembling & Champion Selection (Phase {phase}, h={horizon}m)",
        [f"Active Phase : [bold cyan]{PHASE_CONFIG['name']}[/bold cyan]"],
    )

    if not LEADERBOARD_CSV.exists():
        raise FileNotFoundError(f"Leaderboard not found: {LEADERBOARD_CSV}. Train individual model families first.")

    lb = pd.read_csv(LEADERBOARD_CSV)
    sub = lb[(lb["phase"].astype(str) == str(phase)) & (lb["horizon"].astype(int) == int(horizon))].copy()
    singles = sub[~sub["family"].isin(["Baselines", "Ensemble"])].sort_values("val_mase", ascending=True)
    if singles.empty:
        raise ValueError(f"No trained non-baseline models found in leaderboard for phase={phase}, horizon={horizon}.")

    # Pick the best model per family (up to 6 diverse families) for ensembling
    top_diverse = singles.drop_duplicates(subset=["family"], keep="first").head(6)
    member_slugs = [str(s) for s in top_diverse["slug"].tolist() if oof_predictions_path(str(s), horizon, phase).exists()]
    if len(member_slugs) < 2:
        member_slugs = [str(s) for s in singles["slug"].head(3).tolist() if oof_predictions_path(str(s), horizon, phase).exists()]

    splits = load_horizon_splits(horizon=horizon, phase=phase)
    p0_va = splits.val[PRICE_COL].to_numpy(dtype=float)
    yt_va = splits.val[TARGET_PRICE_COL].to_numpy(dtype=float)
    yret_va = splits.val[TARGET_LOG_RETURN_COL].to_numpy(dtype=float)
    sc_va = splits.val[SEASONAL_SCALE_COL].to_numpy(dtype=float)

    p0_te = splits.test[PRICE_COL].to_numpy(dtype=float)
    yt_te = splits.test[TARGET_PRICE_COL].to_numpy(dtype=float)
    sc_te = splits.test[SEASONAL_SCALE_COL].to_numpy(dtype=float)

    val_cols, test_cols = [], []
    for slug in member_slugs:
        vr, tr = _load_member_predictions(slug, horizon, phase)
        val_cols.append(vr)
        test_cols.append(tr)

    val_mat = np.column_stack(val_cols)
    test_mat = np.column_stack(test_cols)

    # 1. Equal-weight blend
    w_eq = np.full(len(member_slugs), 1.0 / len(member_slugs))
    eq_va_ret, eq_te_ret = val_mat @ w_eq, test_mat @ w_eq

    # 2. Optimal non-negative weighted blend (strictly fitted on Val)
    w_opt = _optimize_nonneg_weights(val_mat, yt_va, p0_va, sc_va)
    opt_va_ret, opt_te_ret = val_mat @ w_opt, test_mat @ w_opt

    # 3. Ridge & Huber Meta-Stackers (fitted strictly on Val predictions)
    ridge_meta = Ridge(alpha=5.0).fit(val_mat, yret_va)
    ridge_va_ret, ridge_te_ret = ridge_meta.predict(val_mat), ridge_meta.predict(test_mat)

    huber_meta = HuberRegressor(alpha=5.0, max_iter=2000).fit(val_mat, yret_va)
    huber_va_ret, huber_te_ret = huber_meta.predict(val_mat), huber_meta.predict(test_mat)

    ensemble_specs = [
        ("ensemble_equal_blend", "Ensemble: Equal-Weight Diverse Blend", eq_va_ret, eq_te_ret, {"weights": dict(zip(member_slugs, np.round(w_eq, 4).tolist()))}),
        ("ensemble_optimal_weighted", "Ensemble: Optimal Non-Negative Weighted", opt_va_ret, opt_te_ret, {"weights": dict(zip(member_slugs, np.round(w_opt, 4).tolist()))}),
        ("ensemble_stacking_ridge", "Ensemble: Stacking (Ridge Meta)", ridge_va_ret, ridge_te_ret, {"members": member_slugs}),
        ("ensemble_stacking_huber", "Ensemble: Stacking (Huber Meta)", huber_va_ret, huber_te_ret, {"members": member_slugs}),
    ]

    ens_records: list[dict[str, Any]] = []
    for slug, display_name, v_ret, t_ret, meta_info in ensemble_specs:
        cal = ConformalCalibrator.fit(yret_va, v_ret)
        vp = reconstruct_price(p0_va, v_ret)
        tp = reconstruct_price(p0_te, t_ret)
        vb = cal.predict_price_bands(p0_va, v_ret)
        tb = cal.predict_price_bands(p0_te, t_ret)
        vm = compute_forecast_metrics(yt_va, vp, p0_va, sc_va, vb["lower_80"], vb["upper_80"], vb["lower_90"], vb["upper_90"])
        tm = compute_forecast_metrics(yt_te, tp, p0_te, sc_te, tb["lower_80"], tb["upper_80"], tb["lower_90"], tb["upper_90"])

        pred_df = build_prediction_frame(splits, vp, tp, cal, v_ret, t_ret)
        pred_df.to_parquet(oof_predictions_path(slug, horizon=horizon, phase=phase), index=False)

        lb_row = {
            "phase": phase,
            "phase_name": PHASE_CONFIG["short_label"],
            "horizon": horizon,
            "family": "Ensemble",
            "slug": slug,
            "display_name": display_name,
            "wf_cv_mase": vm["mase"],
            "val_mase": vm["mase"],
            "val_rmsse": vm["rmsse"],
            "val_smape": vm["smape"],
            "val_dir_acc_pct": vm["directional_acc_pct"],
            "test_mase": tm["mase"],
            "test_rmsse": tm["rmsse"],
            "test_smape": tm["smape"],
            "test_dir_acc_pct": tm["directional_acc_pct"],
            "test_cov80_pct": tm.get("coverage_80_pct"),
            "test_cov90_pct": tm.get("coverage_90_pct"),
            "fit_seconds": 0.1,
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        upsert_leaderboard(lb_row)
        log_experiment_metrics(logger, slug, "val", vm, meta_info)
        log_experiment_metrics(logger, slug, "test", tm, meta_info)
        ens_records.append({
            "slug": slug,
            "display_name": display_name,
            "family": "Ensemble",
            "val_metrics": vm,
            "test_metrics": tm,
            "pred_df": pred_df,
            "calibrator": cal,
            "meta_info": meta_info,
            "weights": w_opt if slug == "ensemble_optimal_weighted" else (w_eq if slug == "ensemble_equal_blend" else None),
            "meta_model": ridge_meta if slug == "ensemble_stacking_ridge" else (huber_meta if slug == "ensemble_stacking_huber" else None),
        })

    # Select overall champion STRICTLY by lowest Validation MASE (best single vs best ensemble)
    best_single_row = singles.iloc[0]
    best_ens = min(ens_records, key=lambda r: r["val_metrics"]["mase"])

    best_single_slug = str(best_single_row["slug"])
    best_single_path = model_artifact_path(best_single_slug, horizon=horizon, phase=phase)
    # Best ML regressor with a .joblib artifact (used for feature-based what-if/live inference if winner is per-series stat TS)
    ml_joblib_candidates = [
        str(s) for s in singles["slug"].tolist()
        if model_artifact_path(str(s), horizon=horizon, phase=phase).exists()
    ]
    fallback_ml_artifact = (
        str(model_artifact_path(ml_joblib_candidates[0], horizon=horizon, phase=phase).name)
        if ml_joblib_candidates
        else None
    )

    if best_ens["val_metrics"]["mase"] <= float(best_single_row["val_mase"]):
        champ_slug = str(best_ens["slug"])
        champ_name = str(best_ens["display_name"])
        champ_role = "Best Ensemble"
        champ_pred_df = best_ens["pred_df"]
        live_members = [
            (s, str(model_artifact_path(s, horizon=horizon, phase=phase).name))
            for s in member_slugs
            if model_artifact_path(s, horizon=horizon, phase=phase).exists()
        ]
        champ_bundle = {
            "is_ensemble": True,
            "slug": champ_slug,
            "display_name": champ_name,
            "phase": phase,
            "horizon": horizon,
            "member_slugs": member_slugs,
            "member_artifacts": [fname for _, fname in live_members],
            "live_member_indices": [member_slugs.index(s) for s, _ in live_members],
            "fallback_ml_artifact": fallback_ml_artifact,
            "weights": best_ens["weights"],
            "meta_model": best_ens["meta_model"],
            "calibrator": best_ens["calibrator"],
            "feature_columns": FEATURE_COLUMNS,
            "val_metrics": best_ens["val_metrics"],
            "test_metrics": best_ens["test_metrics"],
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    else:
        champ_slug = best_single_slug
        champ_name = str(best_single_row["display_name"])
        champ_role = "Best Single Model"
        champ_pred_df = pd.read_parquet(oof_predictions_path(best_single_slug, horizon=horizon, phase=phase))
        if best_single_path.exists():
            best_single_art = joblib.load(best_single_path)
            champ_bundle = {
                "is_ensemble": False,
                **best_single_art,
            }
        else:
            # Per-series statistical TS winner (no tabular .joblib model; attach best ML regressor for what-if inference)
            val_sub = champ_pred_df[champ_pred_df["split"] == "val"]
            cal = ConformalCalibrator.fit(
                val_sub[TARGET_LOG_RETURN_COL].to_numpy(dtype=float),
                val_sub["pred_log_return"].to_numpy(dtype=float),
            )
            champ_bundle = {
                "is_ensemble": False,
                "artifact_type": "statistical_ts",
                "slug": champ_slug,
                "display_name": champ_name,
                "phase": phase,
                "horizon": horizon,
                "fallback_ml_artifact": fallback_ml_artifact,
                "calibrator": cal,
                "feature_columns": FEATURE_COLUMNS,
                "val_metrics": {"mase": float(best_single_row["val_mase"]), "smape": float(best_single_row["val_smape"])},
                "test_metrics": {"mase": float(best_single_row["test_mase"]), "smape": float(best_single_row["test_smape"])},
                "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            }

    joblib.dump(champ_bundle, model_artifact_path("champion", horizon=horizon, phase=phase))
    champ_pred_df.to_parquet(oof_predictions_path("champion", horizon=horizon, phase=phase), index=False)

    # Learning curve (for primary horizon)
    _compute_learning_curve(splits, phase=phase, horizon=horizon)

    # Build standardized test_finalists_summary_phase{1,2}.json
    finalists_list = []
    # 1) Baseline Floor (Seasonal Naive)
    snaive_rows = sub[sub["slug"] == "baseline_seasonal_naive"]
    if not snaive_rows.empty:
        r = snaive_rows.iloc[0]
        finalists_list.append({
            "role": "Baseline Floor",
            "slug": "baseline_seasonal_naive",
            "display_name": str(r["display_name"]),
            "family": "Baselines",
            "val_metrics": {"mase": float(r["val_mase"]), "smape": float(r["val_smape"])},
            "test_metrics": {"mase": float(r["test_mase"]), "smape": float(r["test_smape"]), "directional_acc_pct": float(r["test_dir_acc_pct"])},
        })

    # 2) Best per major non-baseline family
    for fam_role, fam_name in [
        ("Best Statistical TS", "Statistical TS"),
        ("Best Linear Regression", "Linear"),
        ("Best Single ML Model", None),
    ]:
        f_sub = singles if fam_name is None else singles[singles["family"] == fam_name]
        if not f_sub.empty:
            r = f_sub.iloc[0]
            finalists_list.append({
                "role": fam_role,
                "slug": str(r["slug"]),
                "display_name": str(r["display_name"]),
                "family": str(r["family"]),
                "val_metrics": {"mase": float(r["val_mase"]), "smape": float(r["val_smape"]), "directional_acc_pct": float(r["val_dir_acc_pct"])},
                "test_metrics": {
                    "mase": float(r["test_mase"]),
                    "rmsse": float(r["test_rmsse"]),
                    "smape": float(r["test_smape"]),
                    "directional_acc_pct": float(r["test_dir_acc_pct"]),
                    "coverage_80_pct": float(r["test_cov80_pct"]) if pd.notna(r["test_cov80_pct"]) else None,
                    "coverage_90_pct": float(r["test_cov90_pct"]) if pd.notna(r["test_cov90_pct"]) else None,
                },
            })

    # 3) Best Ensemble
    finalists_list.append({
        "role": "Best Ensemble",
        "slug": str(best_ens["slug"]),
        "display_name": str(best_ens["display_name"]),
        "family": "Ensemble",
        "val_metrics": best_ens["val_metrics"],
        "test_metrics": best_ens["test_metrics"],
        "members": member_slugs,
    })

    summary = {
        "project_slug": PROJECT_SLUG,
        "phase": str(phase),
        "phase_name": PHASE_CONFIG["name"],
        "short_label": PHASE_CONFIG["short_label"],
        "horizon_months": int(horizon),
        "problem_statement": PROBLEM_STATEMENT,
        "research_question": RESEARCH_QUESTION,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": RANDOM_SEED,
        "split_summary": {
            "n_train": int(len(splits.train)),
            "n_val": int(len(splits.val)),
            "n_test": int(len(splits.test)),
            "split_method": "Strict chronological expanding-window walk-forward CV + untouched 2025-2026 test window",
        },
        "primary_metric": "mase",
        "champion_slug": champ_slug,
        "champion_display_name": champ_name,
        "champion_role": champ_role,
        "finalists": finalists_list,
    }

    if horizon == ACTIVE_HORIZON:
        TEST_FINALISTS_SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Render Finalist Table
    table = make_table(
        f"Finalists & Champion (Phase {phase}, h={horizon}m — Selected by Val MASE)",
        [
            ("Role", "left", "dim"),
            ("Model", "left", "bold cyan"),
            ("Val MASE", "right", "bold green"),
            ("Test MASE", "right", "bold yellow"),
            ("Test sMAPE%", "right", "white"),
            ("Test Dir%", "right", "white"),
        ],
    )
    for f in finalists_list:
        mark = " ★" if f["slug"] == champ_slug else ""
        table.add_row(
            str(f["role"]),
            f"{f['display_name']}{mark}",
            f"{f['val_metrics']['mase']:.4f}",
            f"{f['test_metrics']['mase']:.4f}",
            f"{f['test_metrics']['smape']:.2f}%",
            f"{f['test_metrics'].get('directional_acc_pct', 0.0):.1f}%",
        )
    console.print(table)
    console.print(f"[bold green]Champion saved:[/bold green] {model_artifact_path('champion', horizon, phase)}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build multi-family ensembles and select champion.")
    parser.add_argument("--horizon", type=int, default=ACTIVE_HORIZON)
    args = parser.parse_args()
    run_ensemble_and_finalists(horizon=args.horizon)


if __name__ == "__main__":
    main()

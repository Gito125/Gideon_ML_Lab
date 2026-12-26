# ==============================================================================
# FILE: scripts/models/ensemble/train.py
# PURPOSE: Pruned & Diversity-Regularized OOF Ensembles (Soft-Vote, Weighted,
#          Logit-Stacking) + Locked Test Finalist Showdown (--evaluate-test) +
#          Automated 20% -> 100% Data-Efficiency Learning Curve Benchmark
# ==============================================================================

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    LEARNING_CURVE_CSV,
    LEARNING_CURVE_FRACTIONS,
    PHASE_CONFIG,
    RANDOM_SEED,
    SUBGROUP_FAIRNESS_CSV,
    TARGET_SCREENING_SENSITIVITY,
    TEST_FINALISTS_SUMMARY_JSON,
    ensure_project_dirs,
    model_artifact_path,
    phase_log_stem,
)
from scripts.evaluation.calibration import fit_best_calibrator
from scripts.evaluation.fairness import audit_subgroup_fairness
from scripts.evaluation.metrics import clip_probs, compute_binary_metrics, tune_screening_threshold
from scripts.evaluation.splits import ClinicalSplit, get_cv_splitter, get_learning_curve_indices
from scripts.models.common import (
    _logit_features,
    load_active_split,
    predict_calibrated_from_artifact,
    upsert_leaderboard_row,
)
from scripts.utils.terminal_ui import console, get_file_logger, make_progress, make_table, print_banner

SINGLE_MODEL_SLUGS: tuple[str, ...] = (
    "logistic_regression",
    "knn",
    "svm",
    "decision_tree",
    "random_forest",
    "gradient_boosting",
    "xgboost",
)

ENSEMBLE_SLUGS: tuple[str, ...] = (
    "ensemble_soft_vote",
    "ensemble_weighted",
    "ensemble_stacking",
)


def _load_single_models() -> list[dict[str, Any]]:
    loaded: list[dict[str, Any]] = []
    for slug in SINGLE_MODEL_SLUGS:
        path = model_artifact_path(slug)
        if path.exists():
            loaded.append(joblib.load(path))
    if len(loaded) < 2:
        raise RuntimeError(
            f"Found only {len(loaded)} trained Phase {ACTIVE_PHASE} single models. "
            "Train at least 2 single models before running ensemble/train.py."
        )
    return loaded


def _prune_members(models: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], float]:
    """Keep models within 0.035 OOF PR-AUC of the top single model (minimum top 3)."""
    ranked = sorted(
        models,
        key=lambda m: (float(m["oof_metrics"]["pr_auc"]), -float(m["oof_metrics"]["brier_score"])),
        reverse=True,
    )
    best_pr = float(ranked[0]["oof_metrics"]["pr_auc"])
    cutoff = best_pr - 0.035
    kept = [m for m in ranked if float(m["oof_metrics"]["pr_auc"]) >= cutoff]
    if len(kept) < min(3, len(ranked)):
        kept = ranked[: min(3, len(ranked))]
    return kept, cutoff


def _optimize_oof_weights(oof_matrix: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    """Solve for simplex weights minimizing OOF Log-Loss + Brier + L2 diversity penalty."""
    k = oof_matrix.shape[1]
    y = y_train.astype(np.float64)
    w0 = np.full(k, 1.0 / k, dtype=np.float64)

    def objective(w: np.ndarray) -> float:
        p = clip_probs(oof_matrix @ w)
        logloss = -float(np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
        brier = float(np.mean(np.square(y - p)))
        l2_div = 0.015 * float(np.sum(np.square(w - 1.0 / k)))
        return logloss + 0.5 * brier + l2_div

    res = minimize(
        objective,
        w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w)) - 1.0},
        options={"maxiter": 300, "ftol": 1e-8},
    )
    w = np.clip(np.asarray(res.x, dtype=np.float64), 0.0, 1.0)
    return w / float(np.sum(w))


def _fit_stacking_oof(oof_matrix: np.ndarray, y_train: np.ndarray) -> tuple[LogisticRegression, np.ndarray]:
    """Fit L2 Logistic Regression meta-learner on OOF log-odds with nested 5-fold OOF predictions."""
    X_meta = _logit_features(oof_matrix)
    skf = get_cv_splitter(n_splits=5, random_state=RANDOM_SEED)
    meta_oof = np.zeros(len(y_train), dtype=np.float64)

    for tr_idx, va_idx in skf.split(X_meta, y_train):
        m = LogisticRegression(alpha=1.0, max_iter=1000, random_state=RANDOM_SEED)
        m.fit(X_meta[tr_idx], y_train[tr_idx])
        meta_oof[va_idx] = clip_probs(m.predict_proba(X_meta[va_idx])[:, 1])

    meta_full = LogisticRegression(alpha=1.0, max_iter=1000, random_state=RANDOM_SEED)
    meta_full.fit(X_meta, y_train)
    return meta_full, meta_oof


def _strip_member_for_bundle(m: dict[str, Any]) -> dict[str, Any]:
    """Keep only inference-required fields inside bundled ensemble members."""
    return {
        "slug": m["slug"],
        "display_name": m["display_name"],
        "family": m["family"],
        "feature_cols": m["feature_cols"],
        "estimator": m["estimator"],
        "calibrator": m["calibrator"],
    }


def _evaluate_locked_test_and_learning_curve(split: ClinicalSplit, logger: Any) -> None:
    """
    Principled One-Time Locked Test Showdown:
      1. Compare Best Validation Single Model vs. Best Validation Ensemble on Locked Test
      2. Crown Phase Champion -> save models/champion_phase{1|2}.joblib + JSON summary
      3. Run Subgroup Fairness Audit on Locked Test -> save subgroup_fairness_phase{1|2}.csv
      4. Run 20% -> 100% Data-Efficiency Learning Curve -> save learning_curve_phase{1|2}.csv
    """
    singles = [joblib.load(model_artifact_path(s)) for s in SINGLE_MODEL_SLUGS if model_artifact_path(s).exists()]
    ensembles = [joblib.load(model_artifact_path(s)) for s in ENSEMBLE_SLUGS if model_artifact_path(s).exists()]

    best_single = max(
        singles,
        key=lambda a: (float(a["val_metrics_050"]["pr_auc"]), -float(a["val_metrics_050"]["brier_score"])),
    )
    best_ens = max(
        ensembles,
        key=lambda a: (float(a["val_metrics_050"]["pr_auc"]), -float(a["val_metrics_050"]["brier_score"])),
    )

    finalists: list[tuple[str, dict[str, Any]]] = [
        ("Best Single Model", best_single),
        ("Best Ensemble", best_ens),
    ]

    test_records: list[dict[str, Any]] = []
    for role, art in finalists:
        p_test = predict_calibrated_from_artifact(art, split.X_test)
        thr_scr = float(art["thresholds"]["screening_threshold"])
        m_050 = compute_binary_metrics(split.y_test, p_test, threshold=0.50)
        m_scr = compute_binary_metrics(split.y_test, p_test, threshold=thr_scr)
        test_records.append(
            {
                "role": role,
                "slug": art["slug"],
                "display_name": art["display_name"],
                "family": art["family"],
                "artifact": art,
                "test_probs": p_test,
                "val_pr_auc": art["val_metrics_050"]["pr_auc"],
                "val_brier": art["val_metrics_050"]["brier_score"],
                "test_metrics_050": m_050,
                "test_metrics_screen": m_scr,
            }
        )

    # Crown Champion on Locked Test PR-AUC (tie-break lower Brier Score)
    champion_rec = max(
        test_records,
        key=lambda r: (
            float(r["test_metrics_050"]["pr_auc"]),
            -float(r["test_metrics_050"]["brier_score"]),
        ),
    )
    champ_art = champion_rec["artifact"]
    champ_path = model_artifact_path("champion")
    joblib.dump(champ_art, champ_path)

    # Subgroup Fairness Audit on Locked Test using the Phase Champion's screening threshold
    fair_df = audit_subgroup_fairness(
        df_eval=split.test_df,
        y_true=split.y_test,
        y_prob=champion_rec["test_probs"],
        threshold=float(champ_art["thresholds"]["screening_threshold"]),
    )
    fair_df.to_csv(SUBGROUP_FAIRNESS_CSV, index=False)

    showdown_table = make_table(
        f"Phase {ACTIVE_PHASE} Locked Test Finalist Showdown (n = {len(split.y_test):,} patients)",
        [
            ("Finalist Role", "left", "cyan"),
            ("Model", "left", "bold white"),
            ("Test PR-AUC", "right", "bold green"),
            ("Test ROC-AUC", "right", "green"),
            ("Test Brier", "right", "yellow"),
            ("Test ECE", "right", "yellow"),
            ("Screen Thr", "right", "white"),
            ("Test Sens", "right", "bold white"),
            ("Test Spec", "right", "white"),
            ("Winner", "center", "bold green"),
        ],
    )
    for rec in test_records:
        m0 = rec["test_metrics_050"]
        ms = rec["test_metrics_screen"]
        is_champ = rec["slug"] == champion_rec["slug"]
        showdown_table.add_row(
            rec["role"],
            rec["display_name"],
            f"{m0['pr_auc']:.4f}",
            f"{m0['roc_auc']:.4f}",
            f"{m0['brier_score']:.4f}",
            f"{m0['ece']:.4f}",
            f"{ms['threshold']:.3f}",
            f"{ms['sensitivity'] * 100:.1f}%",
            f"{ms['specificity'] * 100:.1f}%",
            "🏆 CHAMPION" if is_champ else "",
        )
    console.print()
    console.print(showdown_table)
    console.print(
        f"[bold green]🏆 Phase {ACTIVE_PHASE} Champion saved ->[/bold green] {champ_path.relative_to(PROJECT_ROOT)} "
        f"({champ_art['display_name']})"
    )

    # Automated 20% -> 100% Data-Size Learning Curve Benchmark
    lc_slugs = [s for s in ("logistic_regression", "random_forest", "xgboost") if model_artifact_path(s).exists()]
    lc_indices = get_learning_curve_indices(split.y_train, fractions=LEARNING_CURVE_FRACTIONS, random_state=RANDOM_SEED)
    lc_rows: list[dict[str, Any]] = []

    with make_progress() as progress:
        task = progress.add_task(
            f"[cyan]Running 20%→100% Learning Curve ({len(lc_slugs)} models × {len(lc_indices)} sizes)",
            total=len(lc_slugs) * len(lc_indices),
        )
        for slug in lc_slugs:
            base_art = joblib.load(model_artifact_path(slug))
            for frac, sub_idx in lc_indices.items():
                est: Any = clone(base_art["estimator"])
                X_sub = split.X_train.iloc[sub_idx]
                y_sub = split.y_train[sub_idx]
                est.fit(X_sub, y_sub)

                p_val_sub = clip_probs(est.predict_proba(split.X_val)[:, 1])
                thr_sub = tune_screening_threshold(
                    split.y_val,
                    p_val_sub,
                    target_sensitivity=TARGET_SCREENING_SENSITIVITY,
                )["screening_threshold"]

                p_test_sub = clip_probs(est.predict_proba(split.X_test)[:, 1])
                m_test = compute_binary_metrics(split.y_test, p_test_sub, threshold=thr_sub)
                lc_rows.append(
                    {
                        "phase": ACTIVE_PHASE,
                        "slug": slug,
                        "display_name": base_art["display_name"],
                        "train_fraction": frac,
                        "n_train_patients": len(sub_idx),
                        "test_pr_auc": m_test["pr_auc"],
                        "test_roc_auc": m_test["roc_auc"],
                        "test_brier": m_test["brier_score"],
                        "test_ece": m_test["ece"],
                        "screen_threshold": thr_sub,
                        "test_sensitivity": m_test["sensitivity"],
                        "test_specificity": m_test["specificity"],
                    }
                )
                progress.advance(task)

    lc_df = pd.DataFrame(lc_rows)
    lc_df.to_csv(LEARNING_CURVE_CSV, index=False)

    summary_payload = {
        "phase": ACTIVE_PHASE,
        "phase_name": PHASE_CONFIG["name"],
        "short_label": PHASE_CONFIG["short_label"],
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_train": len(split.y_train),
        "n_val": len(split.y_val),
        "n_test": len(split.y_test),
        "test_prevalence": round(float(np.mean(split.y_test)), 5),
        "champion_slug": champion_rec["slug"],
        "champion_display_name": champion_rec["display_name"],
        "champion_role": champion_rec["role"],
        "champion_screening_threshold": float(champ_art["thresholds"]["screening_threshold"]),
        "finalists": [
            {
                "role": r["role"],
                "slug": r["slug"],
                "display_name": r["display_name"],
                "family": r["family"],
                "val_pr_auc": r["val_pr_auc"],
                "val_brier": r["val_brier"],
                "test_metrics_050": r["test_metrics_050"],
                "test_metrics_screen": r["test_metrics_screen"],
            }
            for r in test_records
        ],
    }
    TEST_FINALISTS_SUMMARY_JSON.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    logger.info("Saved Test showdown=%s | fairness=%s | learning_curve=%s", TEST_FINALISTS_SUMMARY_JSON, SUBGROUP_FAIRNESS_CSV, LEARNING_CURVE_CSV)

    console.print(f"[dim]Test summary JSON -> {TEST_FINALISTS_SUMMARY_JSON.relative_to(PROJECT_ROOT)}[/dim]")
    console.print(f"[dim]Subgroup fairness -> {SUBGROUP_FAIRNESS_CSV.relative_to(PROJECT_ROOT)}[/dim]")
    console.print(f"[dim]Learning curve    -> {LEARNING_CURVE_CSV.relative_to(PROJECT_ROOT)}[/dim]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train OOF ensembles and optionally run Locked Test showdown.")
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Run one-time Locked Test showdown (Best Single vs Best Ensemble), Fairness Audit & 20%->100% Learning Curve.",
    )
    args = parser.parse_args()

    ensure_project_dirs()
    log_name = phase_log_stem("train_ensemble")
    logger = get_file_logger("train_ensemble", log_name)
    t_start = time.perf_counter()

    print_banner(
        f"ensemble/train.py — Pruned OOF Ensembles & Finalist Showdown ({PHASE_CONFIG['short_label']})",
        [
            "[cyan]Ensembles:[/cyan] Soft-Vote (Top-K) | Optimal Weighted (OOF SLSQP) | Stacking (Logit-OOF)",
            f"[cyan]Locked Test Evaluation:[/cyan] {'ENABLED (--evaluate-test)' if args.evaluate_test else 'DISABLED (Validation only)'}",
        ],
        border_style="bright_cyan",
    )

    split = load_active_split()
    single_models = _load_single_models()
    kept_models, cutoff = _prune_members(single_models)
    kept_names = [m["display_name"] for m in kept_models]
    console.print(
        f"  [cyan]• OOF Pruning (cutoff PR-AUC >= {cutoff:.4f}):[/cyan] kept {len(kept_models)}/{len(single_models)} "
        f"models -> {', '.join(kept_names)}"
    )

    oof_mat = np.column_stack([np.asarray(m["oof_probs"], dtype=np.float64) for m in kept_models])
    val_mat = np.column_stack([np.asarray(m["val_probs"], dtype=np.float64) for m in kept_models])
    bundled_members = [_strip_member_for_bundle(m) for m in kept_models]

    k = len(kept_models)
    eq_w = np.full(k, 1.0 / k, dtype=np.float64)
    opt_w = _optimize_oof_weights(oof_mat, split.y_train)
    meta_clf, stack_oof_raw = _fit_stacking_oof(oof_mat, split.y_train)
    stack_val_raw = clip_probs(meta_clf.predict_proba(_logit_features(val_mat))[:, 1])

    ens_specs: list[tuple[str, str, str, np.ndarray, np.ndarray, dict[str, Any]]] = [
        (
            "ensemble_soft_vote",
            "Ensemble: Soft-Vote (Top-K)",
            "soft_vote",
            clip_probs(oof_mat @ eq_w),
            clip_probs(val_mat @ eq_w),
            {"weights": eq_w.round(4).tolist(), "members": [m["slug"] for m in kept_models]},
        ),
        (
            "ensemble_weighted",
            "Ensemble: Optimal Weighted (OOF)",
            "weighted",
            clip_probs(oof_mat @ opt_w),
            clip_probs(val_mat @ opt_w),
            {"weights": opt_w.round(4).tolist(), "members": [m["slug"] for m in kept_models]},
        ),
        (
            "ensemble_stacking",
            "Ensemble: Stacking (Logit-OOF)",
            "stacking",
            stack_oof_raw,
            stack_val_raw,
            {"meta": "LogisticRegression(alpha=1.0)", "members": [m["slug"] for m in kept_models]},
        ),
    ]

    summary_rows: list[tuple[str, str, dict[str, float], dict[str, float]]] = []
    for slug, display_name, ens_type, oof_raw, val_raw, params_info in ens_specs:
        t0 = time.perf_counter()
        cal, cal_audit = fit_best_calibrator(split.y_train, oof_raw, split.y_val, val_raw)
        oof_cal = cal.transform(oof_raw)
        val_cal = cal.transform(val_raw)

        thr = tune_screening_threshold(split.y_val, val_cal, target_sensitivity=TARGET_SCREENING_SENSITIVITY)
        m_050 = compute_binary_metrics(split.y_val, val_cal, threshold=0.50)
        m_scr = compute_binary_metrics(split.y_val, val_cal, threshold=thr["screening_threshold"])
        m_oof = compute_binary_metrics(split.y_train, oof_cal, threshold=0.50)
        elapsed = time.perf_counter() - t0

        artifact: dict[str, Any] = {
            "slug": slug,
            "display_name": display_name,
            "family": "ensemble",
            "ensemble_type": ens_type,
            "phase": ACTIVE_PHASE,
            "phase_name": PHASE_CONFIG["name"],
            "feature_cols": split.feature_cols,
            "member_artifacts": bundled_members,
            "weights": eq_w if ens_type == "soft_vote" else (opt_w if ens_type == "weighted" else None),
            "meta_learner": meta_clf if ens_type == "stacking" else None,
            "calibrator": cal,
            "calibration_audit": cal_audit,
            "thresholds": thr,
            "best_params": params_info,
            "oof_probs": oof_cal,
            "val_probs": val_cal,
            "oof_metrics": m_oof,
            "val_metrics_050": m_050,
            "val_metrics_screen": m_scr,
            "elapsed_seconds": round(elapsed, 2),
        }
        joblib.dump(artifact, model_artifact_path(slug))

        upsert_leaderboard_row(
            {
                "phase": ACTIVE_PHASE,
                "phase_label": PHASE_CONFIG["short_label"],
                "slug": slug,
                "display_name": display_name,
                "family": "ensemble",
                "calibration": cal.method,
                "oof_pr_auc": m_oof["pr_auc"],
                "oof_brier": m_oof["brier_score"],
                "val_pr_auc": m_050["pr_auc"],
                "val_roc_auc": m_050["roc_auc"],
                "val_brier": m_050["brier_score"],
                "val_log_loss": m_050["log_loss"],
                "val_ece": m_050["ece"],
                "screen_threshold": thr["screening_threshold"],
                "val_screen_sensitivity": m_scr["sensitivity"],
                "val_screen_specificity": m_scr["specificity"],
                "val_screen_ppv": m_scr["ppv"],
                "val_screen_f2": m_scr["f2"],
                "elapsed_s": round(elapsed, 2),
                "best_params": str(params_info),
            }
        )
        summary_rows.append((display_name, cal.method, m_050, m_scr))

    total_elapsed = time.perf_counter() - t_start
    table = make_table(
        f"Phase {ACTIVE_PHASE} OOF Ensemble Validation Results ({total_elapsed:.2f}s)",
        [
            ("Ensemble Model", "left", "bold cyan"),
            ("Calib", "center", "dim"),
            ("Val PR-AUC", "right", "bold green"),
            ("Val ROC-AUC", "right", "green"),
            ("Val Brier", "right", "yellow"),
            ("Val ECE", "right", "yellow"),
            ("Screen Thr", "right", "white"),
            ("Screen Sens", "right", "bold white"),
            ("Screen Spec", "right", "white"),
        ],
    )
    for name, cal_m, m0, ms in summary_rows:
        table.add_row(
            name,
            cal_m,
            f"{m0['pr_auc']:.4f}",
            f"{m0['roc_auc']:.4f}",
            f"{m0['brier_score']:.4f}",
            f"{m0['ece']:.4f}",
            f"{ms['threshold']:.3f}",
            f"{ms['sensitivity'] * 100:.1f}%",
            f"{ms['specificity'] * 100:.1f}%",
        )
    console.print()
    console.print(table)

    weight_pairs = ", ".join(f"{m['slug']}={w:.3f}" for m, w in zip(kept_models, opt_w))
    console.print(f"[dim]Optimal OOF weights: {weight_pairs}[/dim]")

    if args.evaluate_test:
        _evaluate_locked_test_and_learning_curve(split, logger)


if __name__ == "__main__":
    main()

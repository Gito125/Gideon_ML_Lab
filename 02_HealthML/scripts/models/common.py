# ==============================================================================
# FILE: scripts/models/common.py
# PURPOSE: Shared zero-leakage CV training, OOF calibration, threshold tuning,
#          phase-scoped artifact persistence, and leaderboard management
# ==============================================================================

from __future__ import annotations

import time
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from scripts.config import (
    ACTIVE_PHASE,
    FEATURES_PARQUET,
    LEADERBOARD_CSV,
    MODELS_DIR,
    PHASE_CONFIG,
    PROJECT_ROOT,
    RANDOM_SEED,
    TARGET_SCREENING_SENSITIVITY,
    ensure_project_dirs,
    model_artifact_path,
)
from scripts.evaluation.calibration import ProbabilityCalibrator, fit_best_calibrator
from scripts.evaluation.metrics import clip_probs, compute_binary_metrics, tune_screening_threshold
from scripts.evaluation.splits import ClinicalSplit, get_cv_splitter, get_stratified_splits
from scripts.utils.logging_setup import log_experiment_metrics
from scripts.utils.terminal_ui import console, make_progress, make_table


class StratifiedSubsampleClassifier(BaseEstimator, ClassifierMixin):
    """
    Pickle-safe wrapper (defined in scripts.models.common, never __main__) that
    caps training sample count via deterministic stratified subsampling for
    O(N^2) distance estimators like KNN on 70k–250k cohorts.
    """

    def __init__(
        self,
        base_estimator: Any,
        max_samples: int = 18_000,
        random_state: int = RANDOM_SEED,
    ) -> None:
        self.base_estimator = base_estimator
        self.max_samples = max_samples
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> StratifiedSubsampleClassifier:
        y_arr = np.asarray(y, dtype=np.int64)
        if len(y_arr) > self.max_samples:
            idx, _ = train_test_split(
                np.arange(len(y_arr)),
                train_size=self.max_samples,
                random_state=self.random_state,
                stratify=y_arr,
            )
            idx = np.sort(idx)
            X_sub = X.iloc[idx] if isinstance(X, pd.DataFrame) else X[idx]
            y_sub = y_arr[idx]
        else:
            X_sub = X
            y_sub = y_arr

        self.estimator_: Any = clone(self.base_estimator)
        self.estimator_.fit(X_sub, y_sub)
        self.classes_ = np.array([0, 1], dtype=np.int64)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        return np.asarray(self.estimator_.predict_proba(X), dtype=np.float64)

    def predict(self, X: Any) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(np.int64)


def make_scaled_pipeline(estimator: Any) -> Pipeline:
    """Wrap an estimator in leak-free median imputation + z-score standardization."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", estimator),
        ]
    )


def make_tree_pipeline(estimator: Any) -> Pipeline:
    """Wrap a tree estimator in leak-free median imputation (no scaling needed)."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", estimator),
        ]
    )


def load_active_split() -> ClinicalSplit:
    """Load the active phase's engineered feature table and return its stratified split."""
    if not FEATURES_PARQUET.exists():
        raise FileNotFoundError(
            f"Missing feature table for Phase {ACTIVE_PHASE}: {FEATURES_PARQUET}. "
            "Run scripts/feature_engineering/03_build_features.py first."
        )
    df = pd.read_parquet(FEATURES_PARQUET)
    return get_stratified_splits(df, random_state=RANDOM_SEED)


def default_cv_folds(n_train: int) -> int:
    """Use 5-fold Stratified CV up to 80k train rows, and 3-fold above 80k for fast turnaround."""
    return 3 if n_train > 80_000 else 5


def compute_oof_probabilities(
    estimator: Any,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    n_splits: int | None = None,
) -> np.ndarray:
    """Compute leak-free out-of-fold positive-class probabilities on X_train."""
    folds = default_cv_folds(len(X_train)) if n_splits is None else n_splits
    skf = get_cv_splitter(n_splits=folds, random_state=RANDOM_SEED)
    oof = np.zeros(len(X_train), dtype=np.float64)

    for tr_idx, va_idx in skf.split(X_train, y_train):
        est: Any = clone(estimator)
        est.fit(X_train.iloc[tr_idx], y_train[tr_idx])
        oof[va_idx] = clip_probs(est.predict_proba(X_train.iloc[va_idx])[:, 1])
    return oof


def reset_phase_leaderboard_and_models(all_phases: bool = False) -> None:
    """Clear leaderboard rows and .joblib models ONLY for ACTIVE_PHASE (preserving other phases)."""
    ensure_project_dirs()
    suffix = "*.joblib" if all_phases else f"*_phase{ACTIVE_PHASE}.joblib"
    for p in MODELS_DIR.glob(suffix):
        p.unlink(missing_ok=True)

    if LEADERBOARD_CSV.exists():
        if all_phases:
            LEADERBOARD_CSV.unlink(missing_ok=True)
        else:
            df = pd.read_csv(LEADERBOARD_CSV, dtype={"phase": str})
            df = df.loc[df["phase"] != ACTIVE_PHASE].copy()
            if df.empty:
                LEADERBOARD_CSV.unlink(missing_ok=True)
            else:
                df.to_csv(LEADERBOARD_CSV, index=False)


def upsert_leaderboard_row(row: dict[str, Any]) -> None:
    """Insert or update one (phase, slug) row in reports/generated/model_leaderboard_all_phases.csv."""
    ensure_project_dirs()
    new_df = pd.DataFrame([row])
    if LEADERBOARD_CSV.exists():
        existing = pd.read_csv(LEADERBOARD_CSV, dtype={"phase": str})
        mask = ~((existing["phase"] == str(row["phase"])) & (existing["slug"] == str(row["slug"])))
        combined = pd.concat([existing.loc[mask], new_df], ignore_index=True)
    else:
        combined = new_df

    combined = combined.sort_values(
        by=["phase", "val_pr_auc", "val_brier"],
        ascending=[True, False, True],
    ).reset_index(drop=True)
    combined.to_csv(LEADERBOARD_CSV, index=False)


def train_tune_and_save_single_model(
    slug: str,
    display_name: str,
    candidates: list[tuple[dict[str, Any], Callable[[], Any]]],
    logger: Any,
    family: str = "single",
) -> dict[str, Any]:
    """
    Standardized end-to-end training workflow for any single ML model family:
      1. Evaluate hyperparameter candidates via Stratified OOF CV (select by PR-AUC, tie-break Brier)
      2. Fit winning estimator on full X_train
      3. Fit post-hoc probability calibrator (Raw / Sigmoid / Isotonic) on OOF -> select on Val Brier
      4. Tune High-Sensitivity screening threshold (Sensitivity >= 90%) on Validation only
      5. Save phase-scoped .joblib artifact & upsert master leaderboard row
    """
    t0 = time.perf_counter()
    split = load_active_split()
    n_folds = default_cv_folds(len(split.X_train))

    best_idx = 0
    best_oof = np.zeros(len(split.y_train), dtype=np.float64)
    best_key = (-1.0, float("inf"))
    candidate_rows: list[tuple[dict[str, Any], dict[str, float]]] = []

    with make_progress() as progress:
        task = progress.add_task(
            f"[cyan]Tuning {display_name} ({len(candidates)} configs × {n_folds}-fold OOF)",
            total=len(candidates) + 1,
        )
        for idx, (params, builder) in enumerate(candidates):
            est = builder()
            oof_raw = compute_oof_probabilities(est, split.X_train, split.y_train, n_splits=n_folds)
            m_oof = compute_binary_metrics(split.y_train, oof_raw, threshold=0.50)
            candidate_rows.append((params, m_oof))

            key = (m_oof["pr_auc"], -m_oof["brier_score"])
            if key > best_key:
                best_key = key
                best_idx = idx
                best_oof = oof_raw
            progress.advance(task)

        best_params, best_builder = candidates[best_idx]
        fitted_est = best_builder()
        fitted_est.fit(split.X_train, split.y_train)
        val_raw = clip_probs(fitted_est.predict_proba(split.X_val)[:, 1])

        calibrator, cal_audit = fit_best_calibrator(split.y_train, best_oof, split.y_val, val_raw)
        oof_cal = calibrator.transform(best_oof)
        val_cal = calibrator.transform(val_raw)

        thresholds = tune_screening_threshold(
            split.y_val,
            val_cal,
            target_sensitivity=TARGET_SCREENING_SENSITIVITY,
        )
        val_m_050 = compute_binary_metrics(split.y_val, val_cal, threshold=0.50)
        val_m_screen = compute_binary_metrics(
            split.y_val,
            val_cal,
            threshold=thresholds["screening_threshold"],
        )
        oof_m_cal = compute_binary_metrics(split.y_train, oof_cal, threshold=0.50)
        progress.advance(task)

    elapsed = time.perf_counter() - t0
    artifact_path = model_artifact_path(slug)
    artifact: dict[str, Any] = {
        "slug": slug,
        "display_name": display_name,
        "family": family,
        "phase": ACTIVE_PHASE,
        "phase_name": PHASE_CONFIG["name"],
        "feature_cols": split.feature_cols,
        "estimator": fitted_est,
        "calibrator": calibrator,
        "calibration_audit": cal_audit,
        "thresholds": thresholds,
        "best_params": best_params,
        "oof_probs": oof_cal,
        "val_probs": val_cal,
        "oof_metrics": oof_m_cal,
        "val_metrics_050": val_m_050,
        "val_metrics_screen": val_m_screen,
        "elapsed_seconds": round(elapsed, 2),
    }
    joblib.dump(artifact, artifact_path)

    lb_row = {
        "phase": ACTIVE_PHASE,
        "phase_label": PHASE_CONFIG["short_label"],
        "slug": slug,
        "display_name": display_name,
        "family": family,
        "calibration": calibrator.method,
        "oof_pr_auc": oof_m_cal["pr_auc"],
        "oof_brier": oof_m_cal["brier_score"],
        "val_pr_auc": val_m_050["pr_auc"],
        "val_roc_auc": val_m_050["roc_auc"],
        "val_brier": val_m_050["brier_score"],
        "val_log_loss": val_m_050["log_loss"],
        "val_ece": val_m_050["ece"],
        "screen_threshold": thresholds["screening_threshold"],
        "val_screen_sensitivity": val_m_screen["sensitivity"],
        "val_screen_specificity": val_m_screen["specificity"],
        "val_screen_ppv": val_m_screen["ppv"],
        "val_screen_f2": val_m_screen["f2"],
        "elapsed_s": round(elapsed, 2),
        "best_params": str(best_params),
    }
    upsert_leaderboard_row(lb_row)
    log_experiment_metrics(logger, display_name, f"val_phase{ACTIVE_PHASE}", val_m_screen, best_params)

    _print_model_summary(display_name, candidate_rows, best_params, calibrator, thresholds, val_m_050, val_m_screen, artifact_path, elapsed)
    return artifact


def _print_model_summary(
    display_name: str,
    candidate_rows: list[tuple[dict[str, Any], dict[str, float]]],
    best_params: dict[str, Any],
    calibrator: ProbabilityCalibrator,
    thresholds: dict[str, float],
    val_m_050: dict[str, float],
    val_m_screen: dict[str, float],
    artifact_path: Any,
    elapsed: float,
) -> None:
    cand_table = make_table(
        f"{display_name} — OOF CV Hyperparameter Search ({elapsed:.2f}s)",
        [
            ("Selected", "center", "green"),
            ("Hyperparameters", "left", "cyan"),
            ("OOF PR-AUC", "right", "bold white"),
            ("OOF ROC-AUC", "right", "white"),
            ("OOF Brier", "right", "yellow"),
            ("OOF LogLoss", "right", "dim"),
        ],
    )
    for params, m in candidate_rows:
        star = "★" if params == best_params else ""
        cand_table.add_row(
            star,
            str(params),
            f"{m['pr_auc']:.4f}",
            f"{m['roc_auc']:.4f}",
            f"{m['brier_score']:.4f}",
            f"{m['log_loss']:.4f}",
        )

    val_table = make_table(
        f"{display_name} — Validation Performance (Calibrator: {calibrator.method})",
        [
            ("Operating Mode", "left", "bold cyan"),
            ("Threshold", "right", "white"),
            ("PR-AUC", "right", "bold green"),
            ("ROC-AUC", "right", "green"),
            ("Brier", "right", "yellow"),
            ("ECE", "right", "yellow"),
            ("Sensitivity", "right", "bold white"),
            ("Specificity", "right", "white"),
            ("F2 Score", "right", "magenta"),
        ],
    )
    for label, m in (
        ("Standard (0.50)", val_m_050),
        (f"Screening (>={int(thresholds['target_sensitivity'] * 100)}% Sens)", val_m_screen),
    ):
        val_table.add_row(
            label,
            f"{m['threshold']:.3f}",
            f"{m['pr_auc']:.4f}",
            f"{m['roc_auc']:.4f}",
            f"{m['brier_score']:.4f}",
            f"{m['ece']:.4f}",
            f"{m['sensitivity'] * 100:.1f}%",
            f"{m['specificity'] * 100:.1f}%",
            f"{m['f2']:.4f}",
        )

    console.print()
    console.print(cand_table)
    console.print(val_table)
    console.print(f"[bold green]✔ Saved model:[/bold green] {artifact_path.relative_to(PROJECT_ROOT)}")


def _logit_features(prob_matrix: np.ndarray) -> np.ndarray:
    p = clip_probs(prob_matrix)
    return np.log(p / (1.0 - p))


def predict_calibrated_from_artifact(artifact: dict[str, Any], X: pd.DataFrame) -> np.ndarray:
    """Produce calibrated positive-class probabilities from any single, ensemble, or champion artifact."""
    family = str(artifact.get("family", "single"))
    cal: ProbabilityCalibrator = artifact["calibrator"]

    if family == "ensemble":
        member_artifacts: list[dict[str, Any]] = artifact["member_artifacts"]
        member_probs = np.column_stack(
            [predict_calibrated_from_artifact(m, X) for m in member_artifacts]
        )
        ens_type = str(artifact["ensemble_type"])
        if ens_type in ("soft_vote", "weighted"):
            weights = np.asarray(artifact["weights"], dtype=np.float64)
            raw = clip_probs(member_probs @ weights)
        elif ens_type == "stacking":
            meta = artifact["meta_learner"]
            raw = clip_probs(meta.predict_proba(_logit_features(member_probs))[:, 1])
        else:
            raise ValueError(f"Unknown ensemble_type: {ens_type}")
        return cal.transform(raw)

    X_aligned = X.loc[:, artifact["feature_cols"]]
    raw = clip_probs(artifact["estimator"].predict_proba(X_aligned)[:, 1])
    return cal.transform(raw)

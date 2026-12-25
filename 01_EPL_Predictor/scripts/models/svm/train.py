# ==============================================================================
# FILE: scripts/models/svm/train.py
# PURPOSE: Time-series calibrated SVM (Linear & RBF) tuned on Val (2024-25)
# ==============================================================================

import sys
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for path in (PROJECT_ROOT, SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.config import RANDOM_SEED
from scripts.evaluation.calibration import compute_ece
from scripts.evaluation.metrics import evaluate_predictions, record_experiment
from scripts.evaluation.splits import get_phase1_splits
from scripts.models.common import (
    get_compact_features,
    render_train_val_report,
    save_model_artifact,
    save_val_predictions,
)
from scripts.utils.terminal_ui import get_file_logger, make_progress, print_banner


KernelType = Literal["linear", "rbf"]
GammaType = Literal["scale", "auto"]


def main() -> None:
    started = time.monotonic()
    logger = get_file_logger("train_svm", "train_svm")
    print_banner(
        "svm/train.py — Time-Series Calibrated Support Vector Machine",
        ["[cyan]CalibratedClassifierCV(TimeSeriesSplit) | Tuning kernel, C & gamma on Val (2024-25)[/cyan]"],
        border_style="magenta",
    )

    split = get_phase1_splits(allow_test=False, logger=logger)
    y_train, y_val = split.y_train.to_numpy(dtype=int), split.y_val.to_numpy(dtype=int)
    compact_cols = get_compact_features(split.feature_cols)

    linear_trials: list[tuple[KernelType, float, GammaType]] = [
        ("linear", c, "scale") for c in (0.01, 0.05, 0.1, 0.5, 1.0)
    ]
    rbf_gammas: tuple[GammaType, ...] = ("scale", "auto")
    rbf_trials: list[tuple[KernelType, float, GammaType]] = [
        ("rbf", c, g) for c in (0.1, 0.3, 1.0, 3.0) for g in rbf_gammas
    ]
    trials = linear_trials + rbf_trials

    best: dict[str, Any] | None = None
    with make_progress() as progress:
        task = progress.add_task("[bold magenta]Tuning Calibrated SVM[/bold magenta]", total=len(trials))
        for kernel, c_val, gamma in trials:
            base_pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("svc", SVC(kernel=kernel, C=c_val, gamma=gamma, random_state=RANDOM_SEED)),
            ])
            # Strictly chronological Platt calibration (replaces deprecated SVC(probability=True))
            cal_clf = CalibratedClassifierCV(
                estimator=base_pipe,
                method="sigmoid",
                cv=TimeSeriesSplit(n_splits=4),
            )
            cal_clf.fit(split.X_train.loc[:, compact_cols], y_train)
            val_proba = np.asarray(cal_clf.predict_proba(split.X_val.loc[:, compact_cols]), dtype=np.float64)
            val_m = evaluate_predictions(y_val, val_proba)
            logger.info("Trial | kernel=%s C=%s gamma=%s | val_log_loss=%.5f",
                        kernel, c_val, gamma, val_m["log_loss"])

            if best is None or val_m["log_loss"] < best["val_metrics"]["log_loss"]:
                tr_proba = np.asarray(cal_clf.predict_proba(split.X_train.loc[:, compact_cols]), dtype=np.float64)
                best = {
                    "pipe": cal_clf,
                    "cols": compact_cols,
                    "params": {"kernel": kernel, "C": c_val, "gamma": gamma, "calibration": "TimeSeriesSplit(4)"},
                    "train_metrics": evaluate_predictions(y_train, tr_proba),
                    "val_metrics": val_m,
                    "val_proba": val_proba,
                }
            progress.advance(task)

    assert best is not None
    ece_val = float(compute_ece(y_val, best["val_proba"])["macro_ece"])
    model_path = save_model_artifact("svm", {"pipeline": best["pipe"], "features": best["cols"]})
    preds_path = save_val_predictions("svm", split.meta_val, y_val, best["val_proba"])
    record_experiment("SVM", "val", best["val_metrics"], best["params"], ece=ece_val, logger=logger)

    render_train_val_report(
        "Support Vector Machine (Best on Val)",
        best["params"],
        best["train_metrics"],
        best["val_metrics"],
        ece_val,
        time.monotonic() - started,
        model_path,
        preds_path,
        "train_svm",
    )


if __name__ == "__main__":
    main()

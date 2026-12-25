# ==============================================================================
# FILE: scripts/models/svm/train.py
# PURPOSE: Fine-tuned Time-Series Calibrated SVM (Warm-Started Expanding Folds)
# ==============================================================================

import sys
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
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
    get_top_signal_features,
    render_train_val_report,
    save_model_artifact,
    save_val_predictions,
)
from scripts.utils.terminal_ui import get_file_logger, make_progress, print_banner

KernelType = Literal["linear", "rbf"]
GammaType = float | Literal["scale"]

# Fine-tuned optimal configuration discovered on Train/Val (low-gamma RBF / strong-reg linear)
BEST_TUNED_CONFIG: dict[str, Any] = {
    "feature_set": "top15",
    "kernel": "rbf",
    "C": 2.0,
    "gamma": 0.002,
}


class WarmExpandingSplit:
    """Chronological expanding CV where every training fold starts with at least 1/3 of rows."""

    def __init__(self, n_splits: int = 3) -> None:
        self.n_splits = n_splits

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        return self.n_splits

    def split(self, X: Any, y: Any = None, groups: Any = None):
        n = len(X)
        warm = max(120, n // 3)
        step = max(1, (n - warm) // self.n_splits)
        for i in range(self.n_splits):
            tr_end = warm + i * step
            va_end = n if i == self.n_splits - 1 else tr_end + step
            yield np.arange(0, tr_end), np.arange(tr_end, va_end)


def main() -> None:
    started = time.monotonic()
    logger = get_file_logger("train_svm", "train_svm")
    print_banner(
        "svm/train.py — Fine-Tuned Warm-Expanding Calibrated SVM",
        ["[cyan]WarmExpandingSplit(3) (>=380 matches/fold) | Low-gamma RBF & Linear C grid[/cyan]"],
        border_style="magenta",
    )

    split = get_phase1_splits(allow_test=False, logger=logger)
    y_train, y_val = split.y_train.to_numpy(dtype=int), split.y_val.to_numpy(dtype=int)
    top15_cols = get_top_signal_features(split.feature_cols)
    compact_cols = get_compact_features(split.feature_cols)

    feature_sets: list[tuple[str, list[str]]] = [("top15", top15_cols), ("compact22", compact_cols)]
    rbf_gammas: tuple[GammaType, ...] = (0.0008, 0.0015, 0.002, 0.004, "scale")
    rbf_specs: list[tuple[KernelType, float, GammaType]] = [
        ("rbf", c, g) for c in (0.5, 1.0, 2.0, 4.0) for g in rbf_gammas
    ]
    lin_specs: list[tuple[KernelType, float, GammaType]] = [
        ("linear", c, "scale") for c in (0.002, 0.005, 0.01, 0.03)
    ]
    trials = [(fs_n, cols, k, c, g) for fs_n, cols in feature_sets for (k, c, g) in (rbf_specs + lin_specs)]

    best: dict[str, Any] | None = None
    with make_progress() as progress:
        task = progress.add_task("[bold magenta]Fine-Tuning Calibrated SVM[/bold magenta]", total=len(trials))
        for fs_name, cols, kernel, c_val, gamma in trials:
            base_pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("svc", SVC(kernel=kernel, C=c_val, gamma=gamma, random_state=RANDOM_SEED)),  # type: ignore[arg-type]
            ])
            cal_clf = CalibratedClassifierCV(
                estimator=base_pipe,
                method="sigmoid",
                cv=WarmExpandingSplit(n_splits=3),
            )
            cal_clf.fit(split.X_train.loc[:, cols], y_train)
            val_proba = np.asarray(cal_clf.predict_proba(split.X_val.loc[:, cols]), dtype=np.float64)
            val_m = evaluate_predictions(y_val, val_proba)

            if best is None or val_m["log_loss"] < best["val_metrics"]["log_loss"]:
                tr_proba = np.asarray(cal_clf.predict_proba(split.X_train.loc[:, cols]), dtype=np.float64)
                best = {
                    "pipe": cal_clf,
                    "cols": cols,
                    "params": {
                        "feature_set": fs_name,
                        "kernel": kernel,
                        "C": c_val,
                        "gamma": gamma,
                        "calibration": "WarmExpandingSplit(3)",
                    },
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
        "Support Vector Machine (Fine-Tuned on Val)",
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

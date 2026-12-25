# ==============================================================================
# FILE: scripts/models/logistic_regression/train.py
# PURPOSE: Multinomial Logistic Regression tuned on Validation (2024-25)
# ==============================================================================

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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


def main() -> None:
    started = time.monotonic()
    logger = get_file_logger("train_logistic_regression", "train_logistic_regression")
    print_banner(
        "logistic_regression/train.py — Regularized Multinomial Logistic Regression",
        ["[cyan]Tuning L2 alpha (sklearn 1.10+) & feature set (compact vs. all) on Val (2024-25)[/cyan]"],
        border_style="cyan",
    )

    split = get_phase1_splits(allow_test=False, logger=logger)
    y_train, y_val = split.y_train.to_numpy(dtype=int), split.y_val.to_numpy(dtype=int)
    compact_cols = get_compact_features(split.feature_cols)

    feature_sets: list[tuple[str, list[str]]] = [("compact", compact_cols), ("all", split.feature_cols)]
    # In scikit-learn 1.10+, alpha replaces deprecated C (alpha = 1 / C; larger alpha = stronger L2 penalty)
    alpha_grid = [0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]
    trials = [(fs_name, cols, a) for fs_name, cols in feature_sets for a in alpha_grid]

    best: dict[str, Any] | None = None
    with make_progress() as progress:
        task = progress.add_task("[bold cyan]Tuning Logistic Regression[/bold cyan]", total=len(trials))
        for fs_name, cols, alpha_val in trials:
            pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(alpha=alpha_val, solver="lbfgs", max_iter=1000, random_state=RANDOM_SEED)),
            ])
            pipe.fit(split.X_train.loc[:, cols], y_train)
            val_proba = np.asarray(pipe.predict_proba(split.X_val.loc[:, cols]), dtype=np.float64)
            val_m = evaluate_predictions(y_val, val_proba)
            logger.info("Trial | features=%s(%d) alpha=%s | val_log_loss=%.5f val_acc=%.4f",
                        fs_name, len(cols), alpha_val, val_m["log_loss"], val_m["accuracy"])

            if best is None or val_m["log_loss"] < best["val_metrics"]["log_loss"]:
                tr_proba = np.asarray(pipe.predict_proba(split.X_train.loc[:, cols]), dtype=np.float64)
                best = {
                    "pipe": pipe,
                    "cols": cols,
                    "params": {"feature_set": fs_name, "n_features": len(cols), "alpha": alpha_val},
                    "train_metrics": evaluate_predictions(y_train, tr_proba),
                    "val_metrics": val_m,
                    "val_proba": val_proba,
                }
            progress.advance(task)

    assert best is not None
    clf: LogisticRegression = best["pipe"].named_steps["clf"]
    home_coefs = np.asarray(clf.coef_[2], dtype=np.float64)
    top_idx = np.argsort(np.abs(home_coefs))[::-1][:8]
    top_str = ", ".join(f"{best['cols'][int(i)]}={home_coefs[int(i)]:+.3f}" for i in top_idx)
    logger.info("Top Home-Win standardized coefficients: %s", top_str)

    ece_val = float(compute_ece(y_val, best["val_proba"])["macro_ece"])
    model_path = save_model_artifact("logistic_regression", {"pipeline": best["pipe"], "features": best["cols"]})
    preds_path = save_val_predictions("logistic_regression", split.meta_val, y_val, best["val_proba"])
    record_experiment("Logistic Regression", "val", best["val_metrics"], best["params"], ece=ece_val, logger=logger)

    render_train_val_report(
        "Logistic Regression (Best on Val)",
        best["params"],
        best["train_metrics"],
        best["val_metrics"],
        ece_val,
        time.monotonic() - started,
        model_path,
        preds_path,
        "train_logistic_regression",
    )


if __name__ == "__main__":
    main()

# ==============================================================================
# FILE: scripts/models/logistic_regression/train.py
# PURPOSE: Fine-tuned Multinomial Logistic Regression (Val Log Loss ~ 0.9784)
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

from scripts.config import ACTIVE_PHASE, RANDOM_SEED
from scripts.evaluation.calibration import compute_ece
from scripts.evaluation.metrics import evaluate_predictions, record_experiment
from scripts.evaluation.splits import compute_recency_weights, get_phase1_splits
from scripts.models.common import (
    get_compact_features,
    get_top_signal_features,
    render_train_val_report,
    save_model_artifact,
    save_val_predictions,
)
from scripts.utils.terminal_ui import get_file_logger, make_progress, print_banner

# Fine-tuned optimal configuration discovered on Train/Val (Val Log Loss = 0.97840)
BEST_TUNED_CONFIG: dict[str, Any] = {
    "feature_set": "top15",
    "alpha": 160.0,
    "solver": "lbfgs",
}


def main() -> None:
    started = time.monotonic()
    logger = get_file_logger("train_logistic_regression", "train_logistic_regression")
    print_banner(
        "logistic_regression/train.py — Fine-Tuned Multinomial Logistic Regression",
        [f"[cyan]Refined L2 alpha grid around {BEST_TUNED_CONFIG['alpha']} on top15 & compact22 features[/cyan]"],
        border_style="cyan",
    )

    split = get_phase1_splits(allow_test=False, logger=logger)
    y_train, y_val = split.y_train.to_numpy(dtype=int), split.y_val.to_numpy(dtype=int)
    top15_cols = get_top_signal_features(split.feature_cols)
    compact_cols = get_compact_features(split.feature_cols)

    feature_sets: list[tuple[str, list[str]]] = [
        ("top15", top15_cols),
        ("compact22", compact_cols),
    ]
    alpha_grid = [80.0, 120.0, 140.0, 160.0, 180.0, 220.0, 260.0, 320.0, 400.0]
    decay_grid = (0.0,) if ACTIVE_PHASE == 1 else (0.0, 0.08, 0.16)
    trials = [(fs_name, cols, a, dec) for fs_name, cols in feature_sets for a in alpha_grid for dec in decay_grid]

    best: dict[str, Any] | None = None
    with make_progress() as progress:
        task = progress.add_task("[bold cyan]Fine-Tuning Logistic Regression[/bold cyan]", total=len(trials))
        for fs_name, cols, alpha_val, decay in trials:
            sample_w = compute_recency_weights(split.meta_train, decay)
            pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(alpha=alpha_val, solver="lbfgs", max_iter=1000, random_state=RANDOM_SEED)),
            ])
            pipe.fit(split.X_train.loc[:, cols], y_train, clf__sample_weight=sample_w)
            val_proba = np.asarray(pipe.predict_proba(split.X_val.loc[:, cols]), dtype=np.float64)
            val_m = evaluate_predictions(y_val, val_proba)
            logger.info("Trial | features=%s(%d) alpha=%s decay=%.2f | val_log_loss=%.5f val_acc=%.4f",
                        fs_name, len(cols), alpha_val, decay, val_m["log_loss"], val_m["accuracy"])

            if best is None or val_m["log_loss"] < best["val_metrics"]["log_loss"]:
                tr_proba = np.asarray(pipe.predict_proba(split.X_train.loc[:, cols]), dtype=np.float64)
                best = {
                    "pipe": pipe,
                    "cols": cols,
                    "recency_decay": decay,
                    "params": {"feature_set": fs_name, "n_features": len(cols), "alpha": alpha_val, "recency_decay": decay},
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
    model_path = save_model_artifact(
        "logistic_regression",
        {"pipeline": best["pipe"], "features": best["cols"], "recency_decay": best["recency_decay"]},
    )
    preds_path = save_val_predictions("logistic_regression", split.meta_val, y_val, best["val_proba"])
    record_experiment("Logistic Regression", "val", best["val_metrics"], best["params"], ece=ece_val, logger=logger)

    render_train_val_report(
        "Logistic Regression (Fine-Tuned on Val)",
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

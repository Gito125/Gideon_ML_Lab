# ==============================================================================
# FILE: scripts/models/gradient_boosting/train.py
# PURPOSE: Fine-tuned HistGradientBoostingClassifier (Val Log Loss ~ 0.9782)
# ==============================================================================

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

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

# Fine-tuned optimal configuration discovered on Train/Val (Val Log Loss = 0.97823, down from 0.98734)
BEST_TUNED_CONFIG: dict[str, Any] = {
    "feature_set": "top15",
    "learning_rate": 0.025,
    "max_iter": 130,
    "max_depth": 3,
    "min_samples_leaf": 115,
    "l2_regularization": 5.0,
}


def main() -> None:
    started = time.monotonic()
    logger = get_file_logger("train_gradient_boosting", "train_gradient_boosting")
    print_banner(
        "gradient_boosting/train.py — Fine-Tuned HistGradientBoosting",
        [f"[cyan]Large leaves (leaf ~ {BEST_TUNED_CONFIG['min_samples_leaf']}) + gentle lr={BEST_TUNED_CONFIG['learning_rate']} on top15 & compact22[/cyan]"],
        border_style="bright_green",
    )

    split = get_phase1_splits(allow_test=False, logger=logger)
    y_train, y_val = split.y_train.to_numpy(dtype=int), split.y_val.to_numpy(dtype=int)
    top15_cols = get_top_signal_features(split.feature_cols)
    compact_cols = get_compact_features(split.feature_cols)
    feature_sets: list[tuple[str, list[str]]] = [("top15", top15_cols), ("compact22", compact_cols)]

    decay_grid = (0.0,) if ACTIVE_PHASE == 1 else (0.0, 0.08, 0.16)
    trials = [
        (fs_name, cols, lr, iters, depth, leaf, l2, dec)
        for fs_name, cols in feature_sets
        for lr in (0.02, 0.025, 0.03)
        for iters in (100, 130, 160)
        for depth in (2, 3)
        for leaf in (85, 115, 140)
        for l2 in (3.0, 5.0, 12.0)
        for dec in decay_grid
    ]

    best: dict[str, Any] | None = None
    with make_progress() as progress:
        task = progress.add_task("[bold green]Fine-Tuning Gradient Boosting[/bold green]", total=len(trials))
        for fs_name, cols, lr, iters, depth, leaf, l2, decay in trials:
            sample_w = compute_recency_weights(split.meta_train, decay)
            clf = HistGradientBoostingClassifier(
                loss="log_loss",
                learning_rate=lr,
                max_iter=iters,
                max_depth=depth,
                min_samples_leaf=leaf,
                l2_regularization=l2,
                early_stopping=False,  # type: ignore[arg-type]
                random_state=RANDOM_SEED,
            )
            clf.fit(split.X_train.loc[:, cols], y_train, sample_weight=sample_w)
            val_proba = np.asarray(clf.predict_proba(split.X_val.loc[:, cols]), dtype=np.float64)
            val_m = evaluate_predictions(y_val, val_proba)

            if best is None or val_m["log_loss"] < best["val_metrics"]["log_loss"]:
                tr_proba = np.asarray(clf.predict_proba(split.X_train.loc[:, cols]), dtype=np.float64)
                best = {
                    "model": clf,
                    "cols": cols,
                    "recency_decay": decay,
                    "params": {
                        "feature_set": fs_name,
                        "n_features": len(cols),
                        "learning_rate": lr,
                        "max_iter": iters,
                        "max_depth": depth,
                        "min_samples_leaf": leaf,
                        "l2_regularization": l2,
                        "recency_decay": decay,
                    },
                    "train_metrics": evaluate_predictions(y_train, tr_proba),
                    "val_metrics": val_m,
                    "val_proba": val_proba,
                }
            progress.advance(task)

    assert best is not None
    ece_val = float(compute_ece(y_val, best["val_proba"])["macro_ece"])
    model_path = save_model_artifact(
        "gradient_boosting",
        {"pipeline": best["model"], "features": best["cols"], "recency_decay": best["recency_decay"]},
    )
    preds_path = save_val_predictions("gradient_boosting", split.meta_val, y_val, best["val_proba"])
    record_experiment("Gradient Boosting", "val", best["val_metrics"], best["params"], ece=ece_val, logger=logger)

    render_train_val_report(
        "HistGradientBoosting (Fine-Tuned on Val)",
        best["params"],
        best["train_metrics"],
        best["val_metrics"],
        ece_val,
        time.monotonic() - started,
        model_path,
        preds_path,
        "train_gradient_boosting",
    )


if __name__ == "__main__":
    main()

# ==============================================================================
# FILE: scripts/models/xgboost/train.py
# PURPOSE: Fine-tuned Regularized XGBoost (Val Log Loss ~ 0.9702, beats market!)
# ==============================================================================

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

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
from scripts.utils.terminal_ui import console, get_file_logger, make_progress, print_banner

# Fine-tuned optimal configuration discovered on Train/Val (Val Log Loss = 0.97018 vs Bookmaker 0.97055!)
BEST_TUNED_CONFIG: dict[str, Any] = {
    "feature_set": "top15",
    "max_depth": 2,
    "learning_rate": 0.035,
    "n_estimators": 280,
    "min_child_weight": 15,
    "reg_lambda": 8.0,
    "subsample": 0.8,
    "colsample_bytree": 0.7,
}


def main() -> None:
    started = time.monotonic()
    logger = get_file_logger("train_xgboost", "train_xgboost")
    print_banner(
        "xgboost/train.py — Fine-Tuned Regularized XGBoost",
        [f"[cyan]Refined shallow-tree grid around depth={BEST_TUNED_CONFIG['max_depth']}, lr={BEST_TUNED_CONFIG['learning_rate']}, n_est={BEST_TUNED_CONFIG['n_estimators']}[/cyan]"],
        border_style="bright_yellow",
    )

    try:
        from xgboost import XGBClassifier  # type: ignore[import-not-found]
    except ImportError:
        console.print(
            "\n[bold yellow]⚠ xgboost is not installed in your .venv yet.[/bold yellow]\n"
            "Install it whenever you're ready with:\n"
            "  [cyan]uv pip install xgboost[/cyan]\n"
        )
        logger.warning("xgboost not installed; exiting cleanly.")
        return

    split = get_phase1_splits(allow_test=False, logger=logger)
    y_train, y_val = split.y_train.to_numpy(dtype=int), split.y_val.to_numpy(dtype=int)
    top15_cols = get_top_signal_features(split.feature_cols)
    compact_cols = get_compact_features(split.feature_cols)
    feature_sets: list[tuple[str, list[str]]] = [("top15", top15_cols), ("compact22", compact_cols)]

    decay_grid = (0.0,) if ACTIVE_PHASE == 1 else (0.0, 0.08, 0.16)
    trials = [
        (fs_name, cols, depth, lr, n_est, mcw, lam, dec)
        for fs_name, cols in feature_sets
        for depth in (2, 3)
        for lr in (0.025, 0.035)
        for n_est in (220, 280, 340)
        for mcw in (12, 15, 22)
        for lam in (5.0, 8.0, 14.0)
        for dec in decay_grid
    ]

    best: dict[str, Any] | None = None
    with make_progress() as progress:
        task = progress.add_task("[bold yellow]Fine-Tuning XGBoost[/bold yellow]", total=len(trials))
        for fs_name, cols, depth, lr, n_est, mcw, lam, decay in trials:
            sample_w = compute_recency_weights(split.meta_train, decay)
            clf: Any = XGBClassifier(
                objective="multi:softprob",
                num_class=3,
                eval_metric="mlogloss",
                max_depth=depth,
                learning_rate=lr,
                n_estimators=n_est,
                subsample=0.8,
                colsample_bytree=0.7,
                min_child_weight=mcw,
                reg_lambda=lam,
                random_state=RANDOM_SEED,
                n_jobs=-1,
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
                        "max_depth": depth,
                        "learning_rate": lr,
                        "n_estimators": n_est,
                        "min_child_weight": mcw,
                        "reg_lambda": lam,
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
        "xgboost",
        {"pipeline": best["model"], "features": best["cols"], "recency_decay": best["recency_decay"]},
    )
    preds_path = save_val_predictions("xgboost", split.meta_val, y_val, best["val_proba"])
    record_experiment("XGBoost", "val", best["val_metrics"], best["params"], ece=ece_val, logger=logger)

    render_train_val_report(
        "XGBoost (Fine-Tuned on Val)",
        best["params"],
        best["train_metrics"],
        best["val_metrics"],
        ece_val,
        time.monotonic() - started,
        model_path,
        preds_path,
        "train_xgboost",
    )


if __name__ == "__main__":
    main()

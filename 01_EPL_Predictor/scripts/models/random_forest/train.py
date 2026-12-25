# ==============================================================================
# FILE: scripts/models/random_forest/train.py
# PURPOSE: Regularized Random Forest classifier tuned on Validation (2024-25)
# ==============================================================================

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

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
    logger = get_file_logger("train_random_forest", "train_random_forest")
    print_banner(
        "random_forest/train.py — Regularized Random Forest (400 Trees)",
        ["[cyan]Tuning feature set (compact vs. all), max_depth & min_samples_leaf on Val (2024-25)[/cyan]"],
        border_style="green",
    )

    split = get_phase1_splits(allow_test=False, logger=logger)
    y_train, y_val = split.y_train.to_numpy(dtype=int), split.y_val.to_numpy(dtype=int)
    compact_cols = get_compact_features(split.feature_cols)
    feature_sets: list[tuple[str, list[str]]] = [("compact", compact_cols), ("all", split.feature_cols)]

    trials = [
        (fs_name, cols, depth, leaf)
        for fs_name, cols in feature_sets
        for depth in (3, 5, 7, 10)
        for leaf in (12, 25, 40)
    ]

    best: dict[str, Any] | None = None
    with make_progress() as progress:
        task = progress.add_task("[bold green]Tuning Random Forest[/bold green]", total=len(trials))
        for fs_name, cols, depth, leaf in trials:
            pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("clf", RandomForestClassifier(
                    n_estimators=400,
                    criterion="log_loss",
                    max_depth=depth,
                    min_samples_leaf=leaf,
                    max_features="sqrt",
                    random_state=RANDOM_SEED,
                    n_jobs=-1,
                )),
            ])
            pipe.fit(split.X_train.loc[:, cols], y_train)
            val_proba = np.asarray(pipe.predict_proba(split.X_val.loc[:, cols]), dtype=np.float64)
            val_m = evaluate_predictions(y_val, val_proba)
            logger.info("Trial | features=%s(%d) depth=%d leaf=%d | val_log_loss=%.5f",
                        fs_name, len(cols), depth, leaf, val_m["log_loss"])

            if best is None or val_m["log_loss"] < best["val_metrics"]["log_loss"]:
                tr_proba = np.asarray(pipe.predict_proba(split.X_train.loc[:, cols]), dtype=np.float64)
                best = {
                    "pipe": pipe,
                    "cols": cols,
                    "params": {
                        "feature_set": fs_name,
                        "n_features": len(cols),
                        "n_estimators": 400,
                        "max_depth": depth,
                        "min_samples_leaf": leaf,
                    },
                    "train_metrics": evaluate_predictions(y_train, tr_proba),
                    "val_metrics": val_m,
                    "val_proba": val_proba,
                }
            progress.advance(task)

    assert best is not None
    ece_val = float(compute_ece(y_val, best["val_proba"])["macro_ece"])
    model_path = save_model_artifact("random_forest", {"pipeline": best["pipe"], "features": best["cols"]})
    preds_path = save_val_predictions("random_forest", split.meta_val, y_val, best["val_proba"])
    record_experiment("Random Forest", "val", best["val_metrics"], best["params"], ece=ece_val, logger=logger)

    render_train_val_report(
        "Random Forest (Best on Val)",
        best["params"],
        best["train_metrics"],
        best["val_metrics"],
        ece_val,
        time.monotonic() - started,
        model_path,
        preds_path,
        "train_random_forest",
    )


if __name__ == "__main__":
    main()

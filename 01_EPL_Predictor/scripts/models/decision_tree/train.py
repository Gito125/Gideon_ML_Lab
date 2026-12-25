# ==============================================================================
# FILE: scripts/models/decision_tree/train.py
# PURPOSE: Fine-tuned Leaf-Regularized Decision Tree (Val Log Loss ~ 0.9931)
# ==============================================================================

import sys
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_text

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

CritType = Literal["log_loss", "gini"]

# Fine-tuned optimal configuration discovered on Train/Val (Val Log Loss = 0.99311, down from 1.00937)
BEST_TUNED_CONFIG: dict[str, Any] = {
    "feature_set": "compact22",
    "criterion": "log_loss",
    "max_leaf_nodes": 4,
    "min_samples_leaf": 220,
}


def main() -> None:
    started = time.monotonic()
    logger = get_file_logger("train_decision_tree", "train_decision_tree")
    print_banner(
        "decision_tree/train.py — Fine-Tuned Leaf-Regularized Decision Tree",
        [f"[cyan]Large-sample leaves (min_samples_leaf ~ {BEST_TUNED_CONFIG['min_samples_leaf']}) for smooth leaf probabilities[/cyan]"],
        border_style="yellow",
    )

    split = get_phase1_splits(allow_test=False, logger=logger)
    y_train, y_val = split.y_train.to_numpy(dtype=int), split.y_val.to_numpy(dtype=int)
    top15_cols = get_top_signal_features(split.feature_cols)
    compact_cols = get_compact_features(split.feature_cols)
    feature_sets: list[tuple[str, list[str]]] = [("top15", top15_cols), ("compact22", compact_cols)]

    crit_opts: tuple[CritType, ...] = ("log_loss", "gini")
    trials = [
        (fs_name, cols, crit, max_leaves, leaf)
        for fs_name, cols in feature_sets
        for crit in crit_opts
        for max_leaves in (3, 4, 5, 6, 8)
        for leaf in (100, 140, 180, 220, 260)
    ]

    best: dict[str, Any] | None = None
    with make_progress() as progress:
        task = progress.add_task("[bold yellow]Fine-Tuning Decision Tree[/bold yellow]", total=len(trials))
        for fs_name, cols, crit, max_leaves, leaf in trials:
            pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("clf", DecisionTreeClassifier(
                    criterion=crit,
                    max_leaf_nodes=max_leaves,
                    min_samples_leaf=leaf,
                    random_state=RANDOM_SEED,
                )),
            ])
            pipe.fit(split.X_train.loc[:, cols], y_train)
            val_proba = np.asarray(pipe.predict_proba(split.X_val.loc[:, cols]), dtype=np.float64)
            val_m = evaluate_predictions(y_val, val_proba)

            if best is None or val_m["log_loss"] < best["val_metrics"]["log_loss"]:
                tr_proba = np.asarray(pipe.predict_proba(split.X_train.loc[:, cols]), dtype=np.float64)
                best = {
                    "pipe": pipe,
                    "cols": cols,
                    "params": {
                        "feature_set": fs_name,
                        "criterion": crit,
                        "max_leaf_nodes": max_leaves,
                        "min_samples_leaf": leaf,
                    },
                    "train_metrics": evaluate_predictions(y_train, tr_proba),
                    "val_metrics": val_m,
                    "val_proba": val_proba,
                }
            progress.advance(task)

    assert best is not None
    rules = export_text(best["pipe"].named_steps["clf"], feature_names=best["cols"])
    logger.info("Learned Decision Tree rules:\n%s", rules)

    ece_val = float(compute_ece(y_val, best["val_proba"])["macro_ece"])
    model_path = save_model_artifact("decision_tree", {"pipeline": best["pipe"], "features": best["cols"]})
    preds_path = save_val_predictions("decision_tree", split.meta_val, y_val, best["val_proba"])
    record_experiment("Decision Tree", "val", best["val_metrics"], best["params"], ece=ece_val, logger=logger)

    render_train_val_report(
        "Decision Tree (Fine-Tuned on Val)",
        best["params"],
        best["train_metrics"],
        best["val_metrics"],
        ece_val,
        time.monotonic() - started,
        model_path,
        preds_path,
        "train_decision_tree",
    )


if __name__ == "__main__":
    main()

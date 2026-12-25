# ==============================================================================
# FILE: scripts/models/decision_tree/train.py
# PURPOSE: Interpretable depth-regularized Decision Tree tuned on Val (2024-25)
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
    render_train_val_report,
    save_model_artifact,
    save_val_predictions,
)
from scripts.utils.terminal_ui import get_file_logger, make_progress, print_banner


CritType = Literal["log_loss", "gini"]


def main() -> None:
    started = time.monotonic()
    logger = get_file_logger("train_decision_tree", "train_decision_tree")
    print_banner(
        "decision_tree/train.py — Regularized Decision Tree",
        ["[cyan]Tuning feature set, max_depth, min_samples_leaf & pruning on Val (2024-25)[/cyan]"],
        border_style="yellow",
    )

    split = get_phase1_splits(allow_test=False, logger=logger)
    y_train, y_val = split.y_train.to_numpy(dtype=int), split.y_val.to_numpy(dtype=int)
    compact_cols = get_compact_features(split.feature_cols)
    feature_sets: list[tuple[str, list[str]]] = [("compact", compact_cols), ("all", split.feature_cols)]

    crit_opts: tuple[CritType, ...] = ("log_loss", "gini")
    trials = [
        (fs_name, cols, crit, depth, leaf, alpha)
        for fs_name, cols in feature_sets
        for crit in crit_opts
        for depth in (2, 3, 4, 5)
        for leaf in (25, 45, 70)
        for alpha in (0.0, 0.003)
    ]

    best: dict[str, Any] | None = None
    with make_progress() as progress:
        task = progress.add_task("[bold yellow]Tuning Decision Tree[/bold yellow]", total=len(trials))
        for fs_name, cols, crit, depth, leaf, alpha in trials:
            pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("clf", DecisionTreeClassifier(
                    criterion=crit,
                    max_depth=depth,
                    min_samples_leaf=leaf,
                    ccp_alpha=alpha,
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
                        "max_depth": depth,
                        "min_samples_leaf": leaf,
                        "ccp_alpha": alpha,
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
        "Decision Tree (Best on Val)",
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

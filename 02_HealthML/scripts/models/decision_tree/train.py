# ==============================================================================
# FILE: scripts/models/decision_tree/train.py
# PURPOSE: Regularized Decision Tree clinical risk classifier (interpretable rules)
# ==============================================================================

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import PHASE_CONFIG, RANDOM_SEED, ensure_project_dirs, phase_log_stem
from scripts.models.common import make_tree_pipeline, train_tune_and_save_single_model
from scripts.utils.terminal_ui import get_file_logger, print_banner


def main() -> None:
    ensure_project_dirs()
    log_name = phase_log_stem("train_decision_tree")
    logger = get_file_logger("train_decision_tree", log_name)

    print_banner(
        f"decision_tree/train.py — Regularized Clinical Decision Tree ({PHASE_CONFIG['short_label']})",
        [
            "[cyan]Pipeline:[/cyan] Median Imputer -> Pruned DecisionTreeClassifier (min_samples_leaf regularization)",
            "[cyan]Selection:[/cyan] Stratified OOF PR-AUC -> Post-hoc Calibration -> >=90% Sens Threshold",
        ],
        border_style="bright_cyan",
    )

    candidates: list[tuple[dict[str, Any], Callable[[], Any]]] = []
    for max_depth in (5, 7, 9):
        for min_leaf in (50, 150):
            params = {"max_depth": max_depth, "min_samples_leaf": min_leaf}
            candidates.append(
                (
                    params,
                    lambda d=max_depth, ml=min_leaf: make_tree_pipeline(
                        DecisionTreeClassifier(
                            max_depth=d,
                            min_samples_leaf=ml,
                            random_state=RANDOM_SEED,
                        )
                    ),
                )
            )

    train_tune_and_save_single_model(
        slug="decision_tree",
        display_name="Decision Tree",
        candidates=candidates,
        logger=logger,
    )


if __name__ == "__main__":
    main()

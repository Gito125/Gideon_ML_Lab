# ==============================================================================
# FILE: scripts/models/gradient_boosting/train.py
# PURPOSE: Histogram-Based Gradient Boosted Decision Trees clinical classifier
# ==============================================================================

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

from sklearn.ensemble import HistGradientBoostingClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import PHASE_CONFIG, RANDOM_SEED, ensure_project_dirs, phase_log_stem
from scripts.models.common import make_tree_pipeline, train_tune_and_save_single_model
from scripts.utils.terminal_ui import get_file_logger, print_banner


def main() -> None:
    ensure_project_dirs()
    log_name = phase_log_stem("train_gradient_boosting")
    logger = get_file_logger("train_gradient_boosting", log_name)

    print_banner(
        f"gradient_boosting/train.py — Histogram Gradient Boosting ({PHASE_CONFIG['short_label']})",
        [
            "[cyan]Pipeline:[/cyan] Median Imputer -> HistGradientBoostingClassifier (L2-regularized leaves)",
            "[cyan]Selection:[/cyan] Stratified OOF PR-AUC -> Post-hoc Calibration -> >=90% Sens Threshold",
        ],
        border_style="bright_cyan",
    )

    candidates: list[tuple[dict[str, Any], Callable[[], Any]]] = []
    for lr in (0.03, 0.06):
        for max_leaf in (15, 31):
            for l2 in (1.0, 5.0):
                params = {"learning_rate": lr, "max_leaf_nodes": max_leaf, "l2_regularization": l2, "max_iter": 250}
                candidates.append(
                    (
                        params,
                        lambda r=lr, ml=max_leaf, reg=l2: make_tree_pipeline(
                            HistGradientBoostingClassifier(
                                learning_rate=r,
                                max_leaf_nodes=ml,
                                min_samples_leaf=40,
                                l2_regularization=reg,
                                max_iter=250,
                                early_stopping="auto",
                                random_state=RANDOM_SEED,
                            )
                        ),
                    )
                )

    train_tune_and_save_single_model(
        slug="gradient_boosting",
        display_name="Gradient Boosting",
        candidates=candidates,
        logger=logger,
    )


if __name__ == "__main__":
    main()

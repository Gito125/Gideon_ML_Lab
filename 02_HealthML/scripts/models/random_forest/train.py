# ==============================================================================
# FILE: scripts/models/random_forest/train.py
# PURPOSE: Bagged Random Forest clinical risk classifier
# ==============================================================================

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

from sklearn.ensemble import RandomForestClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import PHASE_CONFIG, RANDOM_SEED, ensure_project_dirs, phase_log_stem
from scripts.models.common import make_tree_pipeline, train_tune_and_save_single_model
from scripts.utils.terminal_ui import get_file_logger, print_banner


def main() -> None:
    ensure_project_dirs()
    log_name = phase_log_stem("train_random_forest")
    logger = get_file_logger("train_random_forest", log_name)

    print_banner(
        f"random_forest/train.py — Random Forest Classifier ({PHASE_CONFIG['short_label']})",
        [
            "[cyan]Pipeline:[/cyan] Median Imputer -> Parallel RandomForestClassifier",
            "[cyan]Selection:[/cyan] Stratified OOF PR-AUC -> Post-hoc Calibration -> >=90% Sens Threshold",
        ],
        border_style="bright_cyan",
    )

    candidates: list[tuple[dict[str, Any], Callable[[], Any]]] = []
    for max_depth in (10, 14):
        for min_leaf in (20, 50):
            for cw in (None, "balanced_subsample"):
                params = {"n_estimators": 250, "max_depth": max_depth, "min_samples_leaf": min_leaf, "class_weight": cw}
                candidates.append(
                    (
                        params,
                        lambda d=max_depth, ml=min_leaf, w=cw: make_tree_pipeline(
                            RandomForestClassifier(
                                n_estimators=250,
                                max_depth=d,
                                min_samples_leaf=ml,
                                max_features="sqrt",
                                class_weight=w,
                                n_jobs=-1,
                                random_state=RANDOM_SEED,
                            )
                        ),
                    )
                )

    train_tune_and_save_single_model(
        slug="random_forest",
        display_name="Random Forest",
        candidates=candidates,
        logger=logger,
    )


if __name__ == "__main__":
    main()

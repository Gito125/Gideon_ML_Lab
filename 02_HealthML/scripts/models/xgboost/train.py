# ==============================================================================
# FILE: scripts/models/xgboost/train.py
# PURPOSE: Regularized Histogram XGBoost clinical risk classifier
# ==============================================================================

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import PHASE_CONFIG, RANDOM_SEED, ensure_project_dirs, phase_log_stem
from scripts.models.common import make_tree_pipeline, train_tune_and_save_single_model
from scripts.utils.terminal_ui import get_file_logger, print_banner


def main() -> None:
    ensure_project_dirs()
    log_name = phase_log_stem("train_xgboost")
    logger = get_file_logger("train_xgboost", log_name)

    print_banner(
        f"xgboost/train.py — Regularized Histogram XGBoost ({PHASE_CONFIG['short_label']})",
        [
            "[cyan]Pipeline:[/cyan] Median Imputer -> XGBClassifier(tree_method='hist', L1/L2 + column subsampling)",
            "[cyan]Selection:[/cyan] Stratified OOF PR-AUC -> Post-hoc Calibration -> >=90% Sens Threshold",
        ],
        border_style="bright_cyan",
    )

    candidates: list[tuple[dict[str, Any], Callable[[], Any]]] = []
    for max_depth in (4, 6):
        for lr in (0.03, 0.06):
            for reg_lambda in (2.0, 8.0):
                params = {
                    "n_estimators": 300,
                    "max_depth": max_depth,
                    "learning_rate": lr,
                    "reg_lambda": reg_lambda,
                }
                candidates.append(
                    (
                        params,
                        lambda d=max_depth, r=lr, rl=reg_lambda: make_tree_pipeline(
                            XGBClassifier(
                                n_estimators=300,
                                max_depth=d,
                                learning_rate=r,
                                subsample=0.85,
                                colsample_bytree=0.85,
                                min_child_weight=15.0,
                                reg_alpha=0.5,
                                reg_lambda=rl,
                                tree_method="hist",
                                eval_metric="logloss",
                                n_jobs=-1,
                                random_state=RANDOM_SEED,
                            )
                        ),
                    )
                )

    train_tune_and_save_single_model(
        slug="xgboost",
        display_name="XGBoost",
        candidates=candidates,
        logger=logger,
    )


if __name__ == "__main__":
    main()

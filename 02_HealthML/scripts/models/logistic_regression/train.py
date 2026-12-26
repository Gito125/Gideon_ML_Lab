# ==============================================================================
# FILE: scripts/models/logistic_regression/train.py
# PURPOSE: Regularized Logistic Regression clinical risk classifier
# ==============================================================================

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

from sklearn.linear_model import LogisticRegression

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import PHASE_CONFIG, RANDOM_SEED, ensure_project_dirs, phase_log_stem
from scripts.models.common import make_scaled_pipeline, train_tune_and_save_single_model
from scripts.utils.terminal_ui import get_file_logger, print_banner


def main() -> None:
    ensure_project_dirs()
    log_name = phase_log_stem("train_logistic_regression")
    logger = get_file_logger("train_logistic_regression", log_name)

    print_banner(
        f"logistic_regression/train.py — Regularized Logistic Regression ({PHASE_CONFIG['short_label']})",
        [
            "[cyan]Pipeline:[/cyan] Median Imputer -> StandardScaler -> L2 LogisticRegression",
            "[cyan]Selection:[/cyan] Stratified OOF PR-AUC (tie-break Brier) -> Post-hoc Calibration -> >=90% Sens Threshold",
        ],
        border_style="bright_cyan",
    )

    candidates: list[tuple[dict[str, Any], Callable[[], Any]]] = []
    for alpha in (0.05, 0.25, 1.0, 5.0):
        for cw in (None, "balanced"):
            params = {"alpha": alpha, "class_weight": cw}
            candidates.append(
                (
                    params,
                    lambda a=alpha, w=cw: make_scaled_pipeline(
                        LogisticRegression(alpha=a, class_weight=w, max_iter=1000, random_state=RANDOM_SEED)
                    ),
                )
            )

    train_tune_and_save_single_model(
        slug="logistic_regression",
        display_name="Logistic Regression",
        candidates=candidates,
        logger=logger,
    )


if __name__ == "__main__":
    main()

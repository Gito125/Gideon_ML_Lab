# ==============================================================================
# FILE: scripts/models/knn/train.py
# PURPOSE: Distance-Weighted K-Nearest Neighbours clinical risk classifier
#          (with deterministic stratified prototype cap for 70k–250k scalability)
# ==============================================================================

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

from sklearn.neighbors import KNeighborsClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import PHASE_CONFIG, RANDOM_SEED, ensure_project_dirs, phase_log_stem
from scripts.models.common import (
    StratifiedSubsampleClassifier,
    make_scaled_pipeline,
    train_tune_and_save_single_model,
)
from scripts.utils.terminal_ui import get_file_logger, print_banner


def main() -> None:
    ensure_project_dirs()
    log_name = phase_log_stem("train_knn")
    logger = get_file_logger("train_knn", log_name)

    print_banner(
        f"knn/train.py — Distance-Weighted K-Nearest Neighbours ({PHASE_CONFIG['short_label']})",
        [
            "[cyan]Pipeline:[/cyan] Stratified Prototype Cap (18k) -> Median Imputer -> StandardScaler -> KNN",
            "[cyan]Selection:[/cyan] Stratified OOF PR-AUC -> Post-hoc Calibration -> >=90% Sens Threshold",
        ],
        border_style="bright_cyan",
    )

    candidates: list[tuple[dict[str, Any], Callable[[], Any]]] = []
    for k in (25, 51, 85):
        for weights in ("uniform", "distance"):
            params = {"n_neighbors": k, "weights": weights}
            candidates.append(
                (
                    params,
                    lambda n_k=k, w=weights: StratifiedSubsampleClassifier(
                        base_estimator=make_scaled_pipeline(
                            KNeighborsClassifier(n_neighbors=n_k, weights=w, n_jobs=-1)
                        ),
                        max_samples=18_000,
                        random_state=RANDOM_SEED,
                    ),
                )
            )

    train_tune_and_save_single_model(
        slug="knn",
        display_name="K-Nearest Neighbours",
        candidates=candidates,
        logger=logger,
    )


if __name__ == "__main__":
    main()

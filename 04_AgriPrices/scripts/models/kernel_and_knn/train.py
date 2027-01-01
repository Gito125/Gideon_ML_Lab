# ==============================================================================
# FILE: scripts/models/kernel_and_knn/train.py
# PURPOSE: Distance & kernel regression models:
#          Temporal KNeighborsRegressor (analog-period matching) & LinearSVR.
# ==============================================================================

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import LinearSVR

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import ACTIVE_HORIZON, ACTIVE_PHASE, PHASE_CONFIG, PROJECT_NAME, RANDOM_SEED, phase_log_stem
from scripts.models.common import train_and_evaluate_regressor_candidates
from scripts.utils.terminal_ui import get_file_logger, print_banner


def run_kernel_and_knn(horizon: int = ACTIVE_HORIZON, phase: str = ACTIVE_PHASE) -> list[dict[str, Any]]:
    logger = get_file_logger(__name__, phase_log_stem("train_kernel_and_knn", phase))
    print_banner(
        f"{PROJECT_NAME} — Kernel & Distance Regressors (Phase {phase}, h={horizon}m)",
        [f"Active Phase : [bold cyan]{PHASE_CONFIG['name']}[/bold cyan]"],
    )

    candidates = [
        (
            "knn_distance_25",
            "Distance: Temporal KNN (k=25, distance)",
            lambda: Pipeline([("scaler", RobustScaler()), ("reg", KNeighborsRegressor(n_neighbors=25, weights="distance", n_jobs=4))]),
            {"n_neighbors": 25, "weights": "distance"},
        ),
        (
            "svr_linear_l1",
            "Kernel: LinearSVR (Primal Squared-Epsilon)",
            lambda: Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "reg",
                        LinearSVR(
                            loss="squared_epsilon_insensitive",
                            dual=False,
                            C=0.5,
                            epsilon=0.01,
                            max_iter=5000,
                            random_state=RANDOM_SEED,
                        ),
                    ),
                ]
            ),
            {"loss": "squared_epsilon_insensitive", "dual": False, "C": 0.5, "epsilon": 0.01},
        ),
    ]
    return train_and_evaluate_regressor_candidates("Kernel/KNN", candidates, horizon=horizon, phase=phase, logger=logger)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Kernel & KNN regression forecasters.")
    parser.add_argument("--horizon", type=int, default=ACTIVE_HORIZON)
    args = parser.parse_args()
    run_kernel_and_knn(horizon=args.horizon)


if __name__ == "__main__":
    main()

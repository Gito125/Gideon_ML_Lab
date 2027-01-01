# ==============================================================================
# FILE: scripts/models/hist_gbdt/train.py
# PURPOSE: Scikit-learn HistGradientBoostingRegressor (L2 + Absolute/L1 loss).
# ==============================================================================

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from sklearn.ensemble import HistGradientBoostingRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import ACTIVE_HORIZON, ACTIVE_PHASE, PHASE_CONFIG, PROJECT_NAME, RANDOM_SEED, phase_log_stem
from scripts.models.common import train_and_evaluate_regressor_candidates
from scripts.utils.terminal_ui import get_file_logger, print_banner


def run_hist_gbdt(horizon: int = ACTIVE_HORIZON, phase: str = ACTIVE_PHASE) -> list[dict[str, Any]]:
    logger = get_file_logger(__name__, phase_log_stem("train_hist_gbdt", phase))
    print_banner(
        f"{PROJECT_NAME} — HistGradientBoosting Regressors (Phase {phase}, h={horizon}m)",
        [f"Active Phase : [bold cyan]{PHASE_CONFIG['name']}[/bold cyan]"],
    )

    candidates = [
        (
            "hgb_squared",
            "GBDT: HistGradientBoosting (L2)",
            lambda: HistGradientBoostingRegressor(
                loss="squared_error",
                learning_rate=0.04,
                max_iter=400,
                max_leaf_nodes=31,
                min_samples_leaf=25,
                l2_regularization=2.0,
                early_stopping=True,
                random_state=RANDOM_SEED,
            ),
            {"loss": "squared_error", "lr": 0.04, "max_iter": 400},
        ),
        (
            "hgb_absolute",
            "GBDT: HistGradientBoosting (MAE/L1)",
            lambda: HistGradientBoostingRegressor(
                loss="absolute_error",
                learning_rate=0.04,
                max_iter=400,
                max_leaf_nodes=31,
                min_samples_leaf=25,
                l2_regularization=2.0,
                early_stopping=True,
                random_state=RANDOM_SEED,
            ),
            {"loss": "absolute_error", "lr": 0.04, "max_iter": 400},
        ),
    ]
    return train_and_evaluate_regressor_candidates("HistGBDT", candidates, horizon=horizon, phase=phase, logger=logger)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HistGradientBoosting forecasters.")
    parser.add_argument("--horizon", type=int, default=ACTIVE_HORIZON)
    args = parser.parse_args()
    run_hist_gbdt(horizon=args.horizon)


if __name__ == "__main__":
    main()

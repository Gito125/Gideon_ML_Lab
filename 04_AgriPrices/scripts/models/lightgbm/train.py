# ==============================================================================
# FILE: scripts/models/lightgbm/train.py
# PURPOSE: LightGBM Regressors (L2 Regression + Huber + L1/MAE robust loss).
# ==============================================================================

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from lightgbm import LGBMRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import ACTIVE_HORIZON, ACTIVE_PHASE, PHASE_CONFIG, PROJECT_NAME, RANDOM_SEED, phase_log_stem
from scripts.models.common import train_and_evaluate_regressor_candidates
from scripts.utils.terminal_ui import get_file_logger, print_banner


def run_lightgbm(horizon: int = ACTIVE_HORIZON, phase: str = ACTIVE_PHASE) -> list[dict[str, Any]]:
    logger = get_file_logger(__name__, phase_log_stem("train_lightgbm", phase))
    print_banner(
        f"{PROJECT_NAME} - LightGBM Regressors (Phase {phase}, h={horizon}m)",
        [f"Active Phase : [bold cyan]{PHASE_CONFIG['name']}[/bold cyan]"],
    )

    candidates = [
        (
            "lgbm_l2",
            "LightGBM: LGBMRegressor (L2)",
            lambda: LGBMRegressor(
                objective="regression",
                n_estimators=600,
                learning_rate=0.03,
                num_leaves=31,
                min_child_samples=25,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_alpha=0.5,
                reg_lambda=2.0,
                n_jobs=4,
                random_state=RANDOM_SEED,
                verbose=-1,
            ),
            {"objective": "regression", "n_estimators": 600, "num_leaves": 31},
        ),
        (
            "lgbm_huber",
            "LightGBM: LGBMRegressor (Huber)",
            lambda: LGBMRegressor(
                objective="huber",
                alpha=0.10,
                n_estimators=600,
                learning_rate=0.03,
                num_leaves=31,
                min_child_samples=25,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_alpha=0.5,
                reg_lambda=2.0,
                n_jobs=4,
                random_state=RANDOM_SEED,
                verbose=-1,
            ),
            {"objective": "huber", "alpha": 0.10, "n_estimators": 600},
        ),
        (
            "lgbm_l1",
            "LightGBM: LGBMRegressor (MAE/L1)",
            lambda: LGBMRegressor(
                objective="regression_l1",
                n_estimators=600,
                learning_rate=0.03,
                num_leaves=31,
                min_child_samples=25,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_alpha=0.5,
                reg_lambda=2.0,
                n_jobs=4,
                random_state=RANDOM_SEED,
                verbose=-1,
            ),
            {"objective": "regression_l1", "n_estimators": 600},
        ),
    ]
    return train_and_evaluate_regressor_candidates("LightGBM", candidates, horizon=horizon, phase=phase, logger=logger)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LightGBM price forecasters.")
    parser.add_argument("--horizon", type=int, default=ACTIVE_HORIZON)
    args = parser.parse_args()
    run_lightgbm(horizon=args.horizon)


if __name__ == "__main__":
    main()

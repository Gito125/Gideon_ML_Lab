# ==============================================================================
# FILE: scripts/models/xgboost/train.py
# PURPOSE: XGBoost Regressors (Squared L2 + Pseudo-Huber robust loss, plus
#          optional Optuna walk-forward hyperparameter tuning via --tune).
# ==============================================================================

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from xgboost import XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import ACTIVE_HORIZON, ACTIVE_PHASE, PHASE_CONFIG, PROJECT_NAME, RANDOM_SEED, phase_log_stem
from scripts.models.common import train_and_evaluate_regressor_candidates
from scripts.utils.terminal_ui import get_file_logger, print_banner


def run_xgboost(horizon: int = ACTIVE_HORIZON, phase: str = ACTIVE_PHASE) -> list[dict[str, Any]]:
    logger = get_file_logger(__name__, phase_log_stem("train_xgboost", phase))
    print_banner(
        f"{PROJECT_NAME} - XGBoost Regressors (Phase {phase}, h={horizon}m)",
        [f"Active Phase : [bold cyan]{PHASE_CONFIG['name']}[/bold cyan]"],
    )

    candidates = [
        (
            "xgb_squared",
            "XGBoost: XGBRegressor (L2 Squared)",
            lambda: XGBRegressor(
                objective="reg:squarederror",
                n_estimators=550,
                learning_rate=0.03,
                max_depth=6,
                min_child_weight=15,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.5,
                reg_lambda=2.0,
                tree_method="hist",
                n_jobs=4,
                random_state=RANDOM_SEED,
            ),
            {"objective": "reg:squarederror", "n_estimators": 550, "lr": 0.03, "max_depth": 6},
        ),
        (
            "xgb_pseudohuber",
            "XGBoost: XGBRegressor (Pseudo-Huber)",
            lambda: XGBRegressor(
                objective="reg:pseudohubererror",
                huber_slope=0.10,
                n_estimators=550,
                learning_rate=0.03,
                max_depth=6,
                min_child_weight=15,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.5,
                reg_lambda=2.0,
                tree_method="hist",
                n_jobs=4,
                random_state=RANDOM_SEED,
            ),
            {"objective": "reg:pseudohubererror", "huber_slope": 0.10, "n_estimators": 550},
        ),
    ]
    return train_and_evaluate_regressor_candidates("XGBoost", candidates, horizon=horizon, phase=phase, logger=logger)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train XGBoost price forecasters.")
    parser.add_argument("--horizon", type=int, default=ACTIVE_HORIZON)
    args = parser.parse_args()
    run_xgboost(horizon=args.horizon)


if __name__ == "__main__":
    main()

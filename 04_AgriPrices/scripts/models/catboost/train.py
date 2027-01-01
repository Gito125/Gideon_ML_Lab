# ==============================================================================
# FILE: scripts/models/catboost/train.py
# PURPOSE: CatBoostRegressor (if installed on Python <=3.14) OR automatic
#          scikit-learn Huber GradientBoostingRegressor fallback on Python 3.15
#          where CatBoost has no prebuilt cp315 wheel yet.
# ==============================================================================

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from sklearn.ensemble import GradientBoostingRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import ACTIVE_HORIZON, ACTIVE_PHASE, PHASE_CONFIG, PROJECT_NAME, RANDOM_SEED, phase_log_stem
from scripts.models.common import train_and_evaluate_regressor_candidates
from scripts.utils.terminal_ui import console, get_file_logger, print_banner

try:
    from catboost import CatBoostRegressor  # type: ignore[import-not-found]
    HAS_CATBOOST = True
except Exception:
    HAS_CATBOOST = False


def run_catboost_or_huber_gb(horizon: int = ACTIVE_HORIZON, phase: str = ACTIVE_PHASE) -> list[dict[str, Any]]:
    logger = get_file_logger(__name__, phase_log_stem("train_catboost", phase))
    print_banner(
        f"{PROJECT_NAME} - CatBoost / Huber Gradient Boosting (Phase {phase}, h={horizon}m)",
        [
            f"Active Phase : [bold cyan]{PHASE_CONFIG['name']}[/bold cyan]",
            f"Backend      : {'CatBoostRegressor' if HAS_CATBOOST else 'Huber GradientBoostingRegressor (cp315 wheel-safe fallback)'}",
        ],
    )

    if HAS_CATBOOST:
        candidates = [
            (
                "catboost_rmse",
                "CatBoost: CatBoostRegressor (RMSE)",
                lambda: CatBoostRegressor(
                    iterations=700, learning_rate=0.04, depth=6, l2_leaf_reg=4.0, random_seed=RANDOM_SEED, verbose=0
                ),
                {"iterations": 700, "lr": 0.04, "depth": 6},
            ),
            (
                "catboost_huber",
                "CatBoost: CatBoostRegressor (Huber)",
                lambda: CatBoostRegressor(
                    loss_function="Huber:delta=0.1",
                    iterations=700,
                    learning_rate=0.04,
                    depth=6,
                    l2_leaf_reg=4.0,
                    random_seed=RANDOM_SEED,
                    verbose=0,
                ),
                {"loss_function": "Huber:delta=0.1", "iterations": 700},
            ),
        ]
        family = "CatBoost"
    else:
        console.print("[yellow]CatBoost wheel unavailable on Python 3.15 - running Huber GradientBoostingRegressor.[/yellow]")
        candidates = [
            (
                "gb_huber_sklearn",
                "GBDT: GradientBoostingRegressor (Huber)",
                lambda: GradientBoostingRegressor(
                    loss="huber",
                    alpha=0.85,
                    n_estimators=250,
                    learning_rate=0.04,
                    max_depth=5,
                    min_samples_leaf=20,
                    subsample=0.8,
                    random_state=RANDOM_SEED,
                ),
                {"loss": "huber", "n_estimators": 250, "max_depth": 5},
            ),
        ]
        family = "GradientBoosting"

    return train_and_evaluate_regressor_candidates(family, candidates, horizon=horizon, phase=phase, logger=logger)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CatBoost / Huber GradientBoosting forecasters.")
    parser.add_argument("--horizon", type=int, default=ACTIVE_HORIZON)
    args = parser.parse_args()
    run_catboost_or_huber_gb(horizon=args.horizon)


if __name__ == "__main__":
    main()

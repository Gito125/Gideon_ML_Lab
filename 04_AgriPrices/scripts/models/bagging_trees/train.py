# ==============================================================================
# FILE: scripts/models/bagging_trees/train.py
# PURPOSE: Tree & bagging regression models:
#          DecisionTreeRegressor, RandomForestRegressor, ExtraTreesRegressor.
# ==============================================================================

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import ACTIVE_HORIZON, ACTIVE_PHASE, PHASE_CONFIG, PROJECT_NAME, RANDOM_SEED, phase_log_stem
from scripts.models.common import train_and_evaluate_regressor_candidates
from scripts.utils.terminal_ui import get_file_logger, print_banner


def run_bagging_trees(horizon: int = ACTIVE_HORIZON, phase: str = ACTIVE_PHASE) -> list[dict[str, Any]]:
    logger = get_file_logger(__name__, phase_log_stem("train_bagging_trees", phase))
    print_banner(
        f"{PROJECT_NAME} - Decision Tree & Bagging Ensembles (Phase {phase}, h={horizon}m)",
        [f"Active Phase : [bold cyan]{PHASE_CONFIG['name']}[/bold cyan]"],
    )

    candidates = [
        (
            "tree_decision",
            "Tree: Pruned DecisionTreeRegressor",
            lambda: DecisionTreeRegressor(max_depth=8, min_samples_leaf=25, random_state=RANDOM_SEED),
            {"max_depth": 8, "min_samples_leaf": 25},
        ),
        (
            "tree_random_forest",
            "Bagging: RandomForestRegressor (250 trees)",
            lambda: RandomForestRegressor(
                n_estimators=250, max_depth=14, min_samples_leaf=10, max_features="sqrt", n_jobs=4, random_state=RANDOM_SEED
            ),
            {"n_estimators": 250, "max_depth": 14, "min_samples_leaf": 10},
        ),
        (
            "tree_extra_trees",
            "Bagging: ExtraTreesRegressor (300 trees)",
            lambda: ExtraTreesRegressor(
                n_estimators=300, max_depth=16, min_samples_leaf=8, max_features="sqrt", n_jobs=4, random_state=RANDOM_SEED
            ),
            {"n_estimators": 300, "max_depth": 16, "min_samples_leaf": 8},
        ),
    ]
    return train_and_evaluate_regressor_candidates("Bagging/Trees", candidates, horizon=horizon, phase=phase, logger=logger)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DecisionTree, RandomForest, and ExtraTrees forecasters.")
    parser.add_argument("--horizon", type=int, default=ACTIVE_HORIZON)
    args = parser.parse_args()
    run_bagging_trees(horizon=args.horizon)


if __name__ == "__main__":
    main()

# ==============================================================================
# FILE: scripts/models/linear_models/train.py
# PURPOSE: Regularized & robust linear regression models:
#          Ridge, ElasticNet, HuberRegressor (outlier-robust), and Quantile (L1).
# ==============================================================================

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from sklearn.linear_model import ElasticNet, HuberRegressor, Ridge, SGDRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import ACTIVE_HORIZON, ACTIVE_PHASE, PHASE_CONFIG, PROJECT_NAME, RANDOM_SEED, phase_log_stem
from scripts.models.common import train_and_evaluate_regressor_candidates
from scripts.utils.terminal_ui import get_file_logger, print_banner


def run_linear_models(horizon: int = ACTIVE_HORIZON, phase: str = ACTIVE_PHASE) -> list[dict[str, Any]]:
    logger = get_file_logger(__name__, phase_log_stem("train_linear_models", phase))
    print_banner(
        f"{PROJECT_NAME} - Linear & Robust Regression Models (Phase {phase}, h={horizon}m)",
        [f"Active Phase : [bold cyan]{PHASE_CONFIG['name']}[/bold cyan]"],
    )

    candidates = [
        (
            "linear_ridge",
            "Linear: Global Ridge (L2)",
            lambda: Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=50.0, solver="svd"))]),
            {"alpha": 50.0, "solver": "svd"},
        ),
        (
            "linear_elasticnet",
            "Linear: Global ElasticNet (L1+L2)",
            lambda: Pipeline([("scaler", RobustScaler()), ("reg", ElasticNet(alpha=0.002, l1_ratio=0.3, max_iter=3000, random_state=RANDOM_SEED))]),
            {"alpha": 0.002, "l1_ratio": 0.3},
        ),
        (
            "linear_huber",
            "Linear: Robust HuberRegressor",
            lambda: Pipeline([("scaler", StandardScaler()), ("reg", HuberRegressor(alpha=25.0, epsilon=1.35, max_iter=2000, tol=1e-4))]),
            {"alpha": 25.0, "epsilon": 1.35, "max_iter": 2000},
        ),
        (
            "linear_sgd_l1_robust",
            "Linear: SGD Huber-L2 Regressor",
            lambda: Pipeline([("scaler", RobustScaler()), ("reg", SGDRegressor(loss="huber", epsilon=0.05, alpha=0.01, max_iter=1500, random_state=RANDOM_SEED))]),
            {"loss": "huber", "epsilon": 0.05, "alpha": 0.01},
        ),
    ]
    return train_and_evaluate_regressor_candidates("Linear", candidates, horizon=horizon, phase=phase, logger=logger)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train linear & robust regression forecasters.")
    parser.add_argument("--horizon", type=int, default=ACTIVE_HORIZON)
    args = parser.parse_args()
    run_linear_models(horizon=args.horizon)


if __name__ == "__main__":
    main()

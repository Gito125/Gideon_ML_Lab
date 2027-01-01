# ==============================================================================
# FILE: scripts/models/neural_forecasters/train.py
# PURPOSE: Neural multi-series forecaster: scaled MLPRegressor architectures
#          (deep & compact Bottleneck MLPs with L2 decay & early stopping).
# ==============================================================================

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import ACTIVE_HORIZON, ACTIVE_PHASE, PHASE_CONFIG, PROJECT_NAME, RANDOM_SEED, phase_log_stem
from scripts.models.common import train_and_evaluate_regressor_candidates
from scripts.utils.terminal_ui import get_file_logger, print_banner


def run_neural_forecasters(horizon: int = ACTIVE_HORIZON, phase: str = ACTIVE_PHASE) -> list[dict[str, Any]]:
    logger = get_file_logger(__name__, phase_log_stem("train_neural_forecasters", phase))
    print_banner(
        f"{PROJECT_NAME} — Neural Multi-Series Forecasters (Phase {phase}, h={horizon}m)",
        [f"Active Phase : [bold cyan]{PHASE_CONFIG['name']}[/bold cyan]"],
    )

    candidates = [
        (
            "neural_mlp_compact",
            "Neural: Compact MLP (64-32, ReLU)",
            lambda: Pipeline(
                [
                    ("scaler", RobustScaler()),
                    (
                        "reg",
                        MLPRegressor(
                            hidden_layer_sizes=(64, 32),
                            activation="relu",
                            alpha=1e-2,
                            batch_size=256,
                            learning_rate_init=1e-3,
                            max_iter=150,
                            early_stopping=True,
                            n_iter_no_change=12,
                            random_state=RANDOM_SEED,
                        ),
                    ),
                ]
            ),
            {"layers": "64-32", "alpha": 1e-2},
        ),
        (
            "neural_mlp_deep",
            "Neural: Deep MLP (128-64-32, Tanh)",
            lambda: Pipeline(
                [
                    ("scaler", RobustScaler()),
                    (
                        "reg",
                        MLPRegressor(
                            hidden_layer_sizes=(128, 64, 32),
                            activation="tanh",
                            alpha=5e-2,
                            batch_size=256,
                            learning_rate_init=1e-3,
                            max_iter=150,
                            early_stopping=True,
                            n_iter_no_change=12,
                            random_state=RANDOM_SEED,
                        ),
                    ),
                ]
            ),
            {"layers": "128-64-32", "activation": "tanh", "alpha": 5e-2},
        ),
    ]
    return train_and_evaluate_regressor_candidates("Neural", candidates, horizon=horizon, phase=phase, logger=logger)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Neural MLP price forecasters.")
    parser.add_argument("--horizon", type=int, default=ACTIVE_HORIZON)
    args = parser.parse_args()
    run_neural_forecasters(horizon=args.horizon)


if __name__ == "__main__":
    main()

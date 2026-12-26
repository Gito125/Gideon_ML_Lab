# ==============================================================================
# FILE: scripts/models/svm/train.py
# PURPOSE: Nonlinear RBF-Kernel Support Vector / Margin Classifier via Nystroem
#          RBF Kernel Approximation (scales linearly to 70k–250k clinical rows)
# ==============================================================================

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

from sklearn.impute import SimpleImputer
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import PHASE_CONFIG, RANDOM_SEED, ensure_project_dirs, phase_log_stem
from scripts.models.common import train_tune_and_save_single_model
from scripts.utils.terminal_ui import get_file_logger, print_banner


def _make_rbf_svm_pipeline(gamma: float, alpha: float, n_components: int = 300) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "rbf_map",
                Nystroem(
                    kernel="rbf",
                    gamma=gamma,
                    n_components=n_components,
                    random_state=RANDOM_SEED,
                    n_jobs=-1,
                ),
            ),
            (
                "clf",
                LogisticRegression(alpha=alpha, max_iter=1000, random_state=RANDOM_SEED),
            ),
        ]
    )


def main() -> None:
    ensure_project_dirs()
    log_name = phase_log_stem("train_svm")
    logger = get_file_logger("train_svm", log_name)

    print_banner(
        f"svm/train.py — Nonlinear RBF-Kernel Classifier ({PHASE_CONFIG['short_label']})",
        [
            "[cyan]Pipeline:[/cyan] Median Imputer -> StandardScaler -> Nystroem RBF Kernel (300d) -> L2 Margin Head",
            "[cyan]Selection:[/cyan] Stratified OOF PR-AUC -> Post-hoc Calibration -> >=90% Sens Threshold",
        ],
        border_style="bright_cyan",
    )

    candidates: list[tuple[dict[str, Any], Callable[[], Any]]] = []
    for gamma in (0.015, 0.04, 0.10):
        for alpha in (0.2, 1.0):
            params = {"gamma": gamma, "alpha": alpha, "n_components": 300}
            candidates.append(
                (
                    params,
                    lambda g=gamma, a=alpha: _make_rbf_svm_pipeline(gamma=g, alpha=a, n_components=300),
                )
            )

    train_tune_and_save_single_model(
        slug="svm",
        display_name="RBF-Kernel SVM",
        candidates=candidates,
        logger=logger,
    )


if __name__ == "__main__":
    main()

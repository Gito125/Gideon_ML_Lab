# ==============================================================================
# FILE: scripts/models/baselines/train.py
# PURPOSE: Establish Phase 1 reference baselines before training ML models
# ==============================================================================

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for path in (PROJECT_ROOT, SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.config import ACTIVE_PHASE, FEATURE_SET_VERSION, LOGS_DIR, PHASE, RANDOM_SEED
from scripts.evaluation.calibration import compute_ece
from scripts.evaluation.metrics import (
    LEADERBOARD_PATH,
    evaluate_predictions,
    odds_to_implied_probs,
    record_experiment,
)
from scripts.evaluation.splits import get_phase1_splits
from scripts.models.common import clean_stale_model_artifacts, save_model_artifact, save_val_predictions
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner


def main() -> None:
    parser = argparse.ArgumentParser(description=f"Run Phase {ACTIVE_PHASE} reference baselines on Validation (2024-25)")
    parser.add_argument(
        "--reset-leaderboard",
        action="store_true",
        help="Clear current phase rows in experiment_leaderboard.csv and stale models/ artifacts",
    )
    parser.add_argument(
        "--reset-all-phases",
        action="store_true",
        help="Delete experiment_leaderboard.csv completely across all phases",
    )
    args = parser.parse_args()

    started = time.monotonic()
    logger = get_file_logger("train_baselines", "train_baselines")
    print_banner(
        f"baselines/train.py — Reference Floor & Ceiling Baselines ({FEATURE_SET_VERSION})",
        [f"[cyan]{PHASE} -> Evaluate on Validation (2024-25)[/cyan]"],
        border_style="bright_black",
    )

    if args.reset_all_phases and LEADERBOARD_PATH.exists():
        LEADERBOARD_PATH.unlink()
        removed = clean_stale_model_artifacts(all_phases=True)
        logger.info("Deleted full leaderboard across all phases & removed %d artifacts", removed)
    elif args.reset_leaderboard:
        if LEADERBOARD_PATH.exists():
            existing = pd.read_csv(LEADERBOARD_PATH)
            kept = existing[existing["feature_set_version"] != FEATURE_SET_VERSION]
            if kept.empty:
                LEADERBOARD_PATH.unlink()
            else:
                kept.to_csv(LEADERBOARD_PATH, index=False)
        removed = clean_stale_model_artifacts(all_phases=False)
        logger.info("Reset leaderboard for %s & removed %d stale model/prediction artifacts", FEATURE_SET_VERSION, removed)

    split = get_phase1_splits(allow_test=False, logger=logger)
    X_train, y_train = split.X_train, split.y_train.to_numpy(dtype=int)
    X_val, y_val = split.X_val, split.y_val.to_numpy(dtype=int)

    results: list[tuple[str, dict[str, Any], float]] = []

    # 1. Most-Frequent Class Baseline
    dummy_mf = DummyClassifier(strategy="most_frequent")
    dummy_mf.fit(X_train, y_train)
    p_mf = np.asarray(dummy_mf.predict_proba(X_val), dtype=np.float64)
    m_mf = evaluate_predictions(y_val, p_mf)
    e_mf = float(compute_ece(y_val, p_mf)["macro_ece"])
    save_val_predictions("baseline_most_frequent", split.meta_val, y_val, p_mf)
    record_experiment("Baseline: Most-Frequent", "val", m_mf, {"strategy": "most_frequent"}, ece=e_mf, logger=logger)
    results.append(("Baseline: Most-Frequent", m_mf, e_mf))

    # 2. Home-Advantage / Train-Prior Probabilistic Baseline
    dummy_prior = DummyClassifier(strategy="prior")
    dummy_prior.fit(X_train, y_train)
    p_prior = np.asarray(dummy_prior.predict_proba(X_val), dtype=np.float64)
    m_prior = evaluate_predictions(y_val, p_prior)
    e_prior = float(compute_ece(y_val, p_prior)["macro_ece"])
    save_val_predictions("baseline_prior", split.meta_val, y_val, p_prior)
    record_experiment("Baseline: Train-Prior", "val", m_prior, {"strategy": "prior"}, ece=e_prior, logger=logger)
    results.append(("Baseline: Train-Prior", m_prior, e_prior))

    # 3. Elo-Only Logistic Regression Baseline (uses sklearn 1.10 native alpha=1.0)
    elo_cols = ["elo_diff_pre"]
    elo_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(alpha=1.0, max_iter=1000, random_state=RANDOM_SEED)),
    ])
    elo_pipe.fit(X_train.loc[:, elo_cols], y_train)
    p_elo = np.asarray(elo_pipe.predict_proba(X_val.loc[:, elo_cols]), dtype=np.float64)
    m_elo = evaluate_predictions(y_val, p_elo)
    e_elo = float(compute_ece(y_val, p_elo)["macro_ece"])
    save_model_artifact("baseline_elo_only", {"pipeline": elo_pipe, "features": elo_cols})
    save_val_predictions("baseline_elo_only", split.meta_val, y_val, p_elo)
    record_experiment("Baseline: Elo-Only LogReg", "val", m_elo, {"features": "elo_diff_pre", "alpha": 1.0}, ece=e_elo, logger=logger)
    results.append(("Baseline: Elo-Only LogReg", m_elo, e_elo))

    # 4. External Bookmaker Odds Benchmark (reference ceiling)
    p_odds = odds_to_implied_probs(split.meta_val)
    m_odds = evaluate_predictions(y_val, p_odds)
    e_odds = float(compute_ece(y_val, p_odds)["macro_ece"])
    save_val_predictions("benchmark_bookmaker_odds", split.meta_val, y_val, p_odds)
    record_experiment(
        "Benchmark: Bookmaker Odds", "val", m_odds, {"source": "odds_avg"}, ece=e_odds,
        notes="External market upper bound (not an ML feature)", logger=logger,
    )
    results.append(("Benchmark: Bookmaker Odds", m_odds, e_odds))

    table = make_table(
        f"Phase {ACTIVE_PHASE} Baselines on Validation 2024-25 ({time.monotonic() - started:.2f}s)",
        [
            ("Baseline", "left", "bold"),
            ("Log Loss ↓", "right", "bold cyan"),
            ("Brier ↓", "right", "cyan"),
            ("Accuracy ↑", "right", "white"),
            ("Macro F1 ↑", "right", "white"),
            ("ROC-AUC ↑", "right", "green"),
            ("ECE ↓", "right", "yellow"),
        ],
    )
    for name, m, ece in results:
        table.add_row(
            name,
            f"{m['log_loss']:.4f}",
            f"{m['brier_score']:.4f}",
            f"{m['accuracy'] * 100:.1f}%",
            f"{m['macro_f1']:.4f}",
            f"{m['roc_auc_ovr']:.4f}",
            f"{ece:.4f}",
        )

    console.print()
    console.print(table)
    console.print(f"[dim]Leaderboard -> {LEADERBOARD_PATH}[/dim]")
    console.print(f"[dim]Full log    -> {LOGS_DIR / 'train_baselines.log'}[/dim]\n")


if __name__ == "__main__":
    main()

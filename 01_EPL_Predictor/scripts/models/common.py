# ==============================================================================
# FILE: scripts/models/common.py
# PURPOSE: Shared saving, reporting, cleanup, and curated feature-set helpers
# ==============================================================================

import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for path in (PROJECT_ROOT, SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.config import ACTIVE_PHASE, LOGS_DIR, MODELS_DIR, TRAIN_SEASONS, VAL_SEASONS
from scripts.evaluation.metrics import ArrayLike, validate_probabilities
from scripts.utils.terminal_ui import console, make_table

# Top-15 highest-signal pre-match features (verified via Validation log-loss permutation importance)
TOP_SIGNAL_FEATURES = [
    "elo_diff_pre",
    "expected_goal_threat_diff",
    "home_elo_pre",
    "diff_elo_change_last5",
    "elo_expected_home",
    "home_is_promoted",
    "diff_venue_roll5_gd",
    "diff_ewm_points",
    "diff_roll5_shots_diff",
    "diff_roll10_sot_diff",
    "away_elo_pre",
    "diff_venue_roll5_points",
    "diff_ewm_sot_diff",
    "diff_rest_days",
    "diff_roll10_gd",
]

# Expanded 22-feature compact set
CORE_COMPACT_FEATURES = [
    "home_elo_pre",
    "away_elo_pre",
    "elo_diff_pre",
    "elo_expected_home",
    "diff_elo_change_last5",
    "diff_ewm_points",
    "diff_ewm_gd",
    "diff_ewm_sot_diff",
    "diff_roll5_points",
    "diff_roll10_points",
    "diff_roll5_gd",
    "diff_roll10_gd",
    "diff_roll5_sot_diff",
    "diff_roll10_sot_diff",
    "diff_roll5_shots_diff",
    "diff_venue_roll5_points",
    "diff_venue_roll5_gd",
    "expected_goal_threat_diff",
    "expected_sot_threat_diff",
    "diff_rest_days",
    "home_is_promoted",
    "away_is_promoted",
]


def get_top_signal_features(available_cols: list[str]) -> list[str]:
    return [c for c in TOP_SIGNAL_FEATURES if c in available_cols]


def get_compact_features(available_cols: list[str]) -> list[str]:
    return [c for c in CORE_COMPACT_FEATURES if c in available_cols]


def model_artifact_path(slug: str, phase: int = ACTIVE_PHASE) -> Path:
    return MODELS_DIR / f"{slug}_phase{phase}.joblib"


def resolve_model_artifact_path(slug: str) -> Path | None:
    """Locate `{slug}_phase{ACTIVE_PHASE}.joblib` (auto-migrating legacy `{slug}_phase1.joblib` if needed)."""
    target = model_artifact_path(slug, ACTIVE_PHASE)
    if target.exists():
        return target
    legacy = MODELS_DIR / f"{slug}_phase1.joblib"
    if ACTIVE_PHASE != 1 and legacy.exists():
        legacy.rename(target)
        return target
    return None


def clean_stale_model_artifacts() -> int:
    """Remove old saved model joblibs and prediction CSVs before a fresh full run."""
    if not MODELS_DIR.exists():
        return 0
    removed = 0
    for pattern in ("*_phase*.joblib", "val_preds_*.csv", "test_preds_*.csv"):
        for path in MODELS_DIR.glob(pattern):
            path.unlink()
            removed += 1
    return removed


def save_val_predictions(
    slug: str,
    meta_val: pd.DataFrame,
    y_val: ArrayLike,
    val_proba: ArrayLike,
    split_prefix: str = "val",
) -> Path:
    probs = validate_probabilities(val_proba)
    out = pd.DataFrame(
        meta_val.loc[:, ["match_id", "season", "date", "home_team", "away_team"]]
    ).copy().reset_index(drop=True)
    out["target"] = np.asarray(y_val, dtype=int)
    out["prob_A"] = probs[:, 0]
    out["prob_D"] = probs[:, 1]
    out["prob_H"] = probs[:, 2]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = MODELS_DIR / f"{split_prefix}_preds_{slug}.csv"
    out.to_csv(path, index=False)
    return path


def save_model_artifact(slug: str, model_obj: dict[str, Any]) -> Path:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = model_artifact_path(slug, ACTIVE_PHASE)
    joblib.dump(model_obj, path)
    return path


def render_train_val_report(
    title: str,
    best_params: dict[str, Any],
    train_metrics: dict[str, Any],
    val_metrics: dict[str, Any],
    ece_val: float,
    elapsed: float,
    model_path: Path | None,
    preds_path: Path,
    log_name: str,
) -> None:
    train_lbl = (
        f"Train ({TRAIN_SEASONS[0][:4]}-{TRAIN_SEASONS[-1][-2:]})"
        if TRAIN_SEASONS
        else "Train"
    )
    val_lbl = f"Validation ({VAL_SEASONS[0]})" if VAL_SEASONS else "Validation"
    table = make_table(
        f"{title} ({elapsed:.2f}s)",
        [
            ("Metric", "left", "bold"),
            (train_lbl, "right", "dim"),
            (val_lbl, "right", "bold cyan"),
        ],
    )
    rows = [
        ("Multiclass Log Loss ↓", f"{train_metrics['log_loss']:.4f}", f"{val_metrics['log_loss']:.4f}"),
        ("Multiclass Brier ↓", f"{train_metrics['brier_score']:.4f}", f"{val_metrics['brier_score']:.4f}"),
        ("Accuracy ↑", f"{train_metrics['accuracy'] * 100:.1f}%", f"{val_metrics['accuracy'] * 100:.1f}%"),
        ("Macro F1 ↑", f"{train_metrics['macro_f1']:.4f}", f"{val_metrics['macro_f1']:.4f}"),
        ("ROC-AUC (OvR) ↑", f"{train_metrics['roc_auc_ovr']:.4f}", f"{val_metrics['roc_auc_ovr']:.4f}"),
        ("Draw Recall", f"{train_metrics['draw_recall'] * 100:.1f}%", f"{val_metrics['draw_recall'] * 100:.1f}%"),
        ("Macro ECE ↓", "-", f"{ece_val:.4f}"),
    ]
    for r in rows:
        table.add_row(*r)

    console.print()
    console.print(table)
    console.print(f"[cyan]Best params:[/cyan] {best_params}")
    if model_path is not None:
        console.print(f"[green]✔ Saved model:[/green] {model_path}")
    console.print(f"[green]✔ Saved preds:[/green] {preds_path}")
    console.print(f"[dim]Full log -> {LOGS_DIR / f'{log_name}.log'}[/dim]\n")

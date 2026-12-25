# ==============================================================================
# FILE: scripts/evaluation/metrics.py
# PURPOSE: Honest probabilistic & classification metrics + experiment ledger
# ==============================================================================

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for path in (PROJECT_ROOT, SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.config import (
    CLASS_NAMES,
    FEATURE_SET_VERSION,
    LOGS_DIR,
    REPORTS_DIR,
    STANDARDIZED_TARGET_ENCODING,
)
from scripts.utils.logging_setup import get_logger, log_experiment_metrics
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner

LEADERBOARD_PATH = REPORTS_DIR / "experiment_leaderboard.csv"
ArrayLike = npt.ArrayLike


def validate_probabilities(y_proba: ArrayLike) -> npt.NDArray[np.float64]:
    """Ensure probability matrix has shape (n, 3), finite values in [0, 1], and rows summing to 1."""
    probs = np.asarray(y_proba, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] != 3:
        raise ValueError(f"Expected y_proba shape (n, 3), got {probs.shape}")
    if not np.isfinite(probs).all():
        raise ValueError("y_proba contains NaN or infinite values!")
    if (probs < -1e-6).any() or (probs > 1.0 + 1e-6).any():
        raise ValueError("y_proba contains values outside [0, 1]!")
    probs = np.clip(probs, 1e-15, 1.0)
    row_sums = probs.sum(axis=1, keepdims=True)
    if not np.allclose(row_sums, 1.0, atol=1e-3):
        raise ValueError("y_proba rows do not sum to 1.0!")
    return np.asarray(probs / row_sums, dtype=np.float64)


def multiclass_brier_score(y_true: ArrayLike, y_proba: ArrayLike) -> float:
    """Compute multiclass Brier score: mean over samples of sum_c (p_ic - y_ic)^2 (lower is better)."""
    y_arr = np.asarray(y_true, dtype=int)
    probs = validate_probabilities(y_proba)
    one_hot = np.eye(3, dtype=np.float64)[y_arr]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def odds_to_implied_probs(meta_df: pd.DataFrame) -> npt.NDArray[np.float64]:
    """Convert decimal bookmaker odds to normalized implied probabilities aligned to class order [A=0, D=1, H=2]."""
    code_to_col = {"H": "odds_avg_h", "D": "odds_avg_d", "A": "odds_avg_a"}
    ordered_cols: list[str] = ["", "", ""]
    for code, idx in STANDARDIZED_TARGET_ENCODING.items():
        ordered_cols[idx] = code_to_col[code]

    odds = meta_df.loc[:, ordered_cols].to_numpy(dtype=np.float64)
    raw_p = 1.0 / odds
    implied = raw_p / raw_p.sum(axis=1, keepdims=True)
    return validate_probabilities(implied)


def evaluate_predictions(
    y_true: ArrayLike,
    y_proba: ArrayLike,
    class_names: list[str] | None = None,
) -> dict[str, Any]:
    """Compute comprehensive probabilistic and classification metrics."""
    resolved_names = class_names or list(CLASS_NAMES)
    y_arr = np.asarray(y_true, dtype=int)
    probs = validate_probabilities(y_proba)
    y_pred = np.argmax(probs, axis=1)

    ll = float(log_loss(y_arr, probs, labels=[0, 1, 2]))
    brier = multiclass_brier_score(y_arr, probs)
    acc = float(accuracy_score(y_arr, y_pred))
    macro_f1 = float(f1_score(y_arr, y_pred, average="macro", zero_division=0.0))  # type: ignore[arg-type]
    weighted_f1 = float(f1_score(y_arr, y_pred, average="weighted", zero_division=0.0))  # type: ignore[arg-type]
    try:
        raw_auc = roc_auc_score(y_arr, probs, multi_class="ovr", average="macro", labels=[0, 1, 2])
        roc_auc = float(np.asarray(raw_auc, dtype=np.float64).item())
    except ValueError:
        roc_auc = float("nan")

    prf_raw: Any = precision_recall_fscore_support(
        y_arr, y_pred, labels=[0, 1, 2], average=None, zero_division=0.0  # type: ignore[arg-type]
    )
    prec = np.asarray(prf_raw[0], dtype=np.float64)
    rec = np.asarray(prf_raw[1], dtype=np.float64)
    f1_per_cls = np.asarray(prf_raw[2], dtype=np.float64)
    support = np.asarray(prf_raw[3], dtype=int)

    cm_raw = confusion_matrix(y_arr, y_pred, labels=[0, 1, 2])
    cm_norm = cm_raw / np.maximum(cm_raw.sum(axis=1, keepdims=True), 1)

    per_class: dict[str, dict[str, float | int]] = {}
    for idx, name in enumerate(resolved_names):
        per_class[name] = {
            "precision": float(prec[idx]),
            "recall": float(rec[idx]),
            "f1": float(f1_per_cls[idx]),
            "support": int(support[idx]),
            "actual_share": float((y_arr == idx).mean()),
            "pred_share": float((y_pred == idx).mean()),
        }

    draw_idx = STANDARDIZED_TARGET_ENCODING["D"]
    return {
        "log_loss": ll,
        "brier_score": brier,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "roc_auc_ovr": roc_auc,
        "draw_recall": float(rec[draw_idx]),
        "draw_pred_share": float((y_pred == draw_idx).mean()),
        "per_class": per_class,
        "confusion_matrix_raw": cm_raw.tolist(),
        "confusion_matrix_norm": cm_norm.tolist(),
    }


def record_experiment(
    model_name: str,
    split_name: str,
    metrics_dict: dict[str, Any],
    params_dict: dict[str, Any] | None = None,
    ece: float | None = None,
    feature_set_version: str | None = None,
    notes: str = "",
    logger=None,
) -> Path:
    """Append an experiment row to reports/generated/experiment_leaderboard.csv and log it."""
    logger = logger or get_logger("metrics", "metrics")
    resolved_params = params_dict or {}
    resolved_version = feature_set_version or FEATURE_SET_VERSION

    row = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "model_name": model_name,
        "split": split_name,
        "feature_set_version": resolved_version,
        "log_loss": round(float(metrics_dict["log_loss"]), 5),
        "brier_score": round(float(metrics_dict["brier_score"]), 5),
        "accuracy": round(float(metrics_dict["accuracy"]), 5),
        "macro_f1": round(float(metrics_dict["macro_f1"]), 5),
        "weighted_f1": round(float(metrics_dict["weighted_f1"]), 5),
        "roc_auc_ovr": round(float(metrics_dict["roc_auc_ovr"]), 5),
        "draw_recall": round(float(metrics_dict["draw_recall"]), 5),
        "draw_pred_share": round(float(metrics_dict["draw_pred_share"]), 5),
        "ece": round(float(ece), 5) if ece is not None else np.nan,
        "hyperparameters_json": json.dumps(resolved_params, sort_keys=True),
        "notes": notes,
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame([row])
    if LEADERBOARD_PATH.exists():
        existing = pd.read_csv(LEADERBOARD_PATH)
        combined = pd.concat([existing, new_df], ignore_index=True)
    else:
        combined = new_df
    combined.to_csv(LEADERBOARD_PATH, index=False)

    log_experiment_metrics(
        logger,
        model_name=model_name,
        split_name=split_name,
        metrics_dict={
            "log_loss": row["log_loss"],
            "brier": row["brier_score"],
            "acc": row["accuracy"],
            "macro_f1": row["macro_f1"],
            "roc_auc": row["roc_auc_ovr"],
        },
        params_dict=resolved_params,
    )
    return LEADERBOARD_PATH


def main() -> None:
    from scripts.evaluation.splits import get_phase1_splits

    started = time.monotonic()
    logger = get_file_logger("metrics", "metrics")
    print_banner(
        "metrics.py — Reference Metric Floor & Ceiling Check (Validation 2024-25)",
        ["[cyan]Comparing Train-Prior Floor vs. Bookmaker Odds Benchmark on Val (n=380)[/cyan]"],
        border_style="blue",
    )

    split = get_phase1_splits(allow_test=False, logger=logger)
    y_val = split.y_val.to_numpy(dtype=int)

    prior_probs = np.bincount(split.y_train.to_numpy(dtype=int), minlength=3) / len(split.y_train)
    val_prior_proba = np.tile(prior_probs, (len(y_val), 1))
    m_prior = evaluate_predictions(y_val, val_prior_proba)

    val_odds_proba = odds_to_implied_probs(split.meta_val)
    m_odds = evaluate_predictions(y_val, val_odds_proba)

    table = make_table(
        f"Validation (2024-25) Reference Bounds ({time.monotonic() - started:.2f}s)",
        [
            ("Reference", "left", "bold"),
            ("Log Loss ↓", "right", "bold cyan"),
            ("Brier ↓", "right", "cyan"),
            ("Accuracy ↑", "right", "white"),
            ("Macro F1 ↑", "right", "white"),
            ("ROC-AUC ↑", "right", "green"),
            ("Draw Recall", "right", "yellow"),
        ],
    )
    for name, m in (("Train-Prior Floor", m_prior), ("Bookmaker Odds Ceiling", m_odds)):
        table.add_row(
            name,
            f"{m['log_loss']:.4f}",
            f"{m['brier_score']:.4f}",
            f"{m['accuracy'] * 100:.1f}%",
            f"{m['macro_f1']:.4f}",
            f"{m['roc_auc_ovr']:.4f}",
            f"{m['draw_recall'] * 100:.1f}%",
        )

    console.print()
    console.print(table)
    console.print(
        f"[dim]Target zone for Phase 1 ML models: beat Log Loss < {m_prior['log_loss']:.4f} "
        f"and approach Bookmaker Benchmark ({m_odds['log_loss']:.4f}).[/dim]"
    )
    console.print(f"[dim]Full log -> {LOGS_DIR / 'metrics.log'}[/dim]\n")


if __name__ == "__main__":
    main()

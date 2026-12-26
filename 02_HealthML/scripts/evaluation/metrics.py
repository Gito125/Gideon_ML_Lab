# ==============================================================================
# FILE: scripts/evaluation/metrics.py
# PURPOSE: Clinical binary classification metrics (PR-AUC, ROC-AUC, Brier,
#          Log Loss, ECE, Sensitivity, Specificity, PPV, NPV, F1, F2) +
#          Validation-only High-Sensitivity Screening Threshold Optimizer
# ==============================================================================

from __future__ import annotations

from typing import Any, cast

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    roc_auc_score,
)

from scripts.config import TARGET_SCREENING_SENSITIVITY

PROB_EPS = 1e-6


def clip_probs(y_prob: np.ndarray) -> np.ndarray:
    """Clip predicted probabilities safely away from exact 0 and 1."""
    return np.clip(np.asarray(y_prob, dtype=np.float64), PROB_EPS, 1.0 - PROB_EPS)


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute binary Expected Calibration Error (ECE) over equal-width probability bins."""
    y_t = np.asarray(y_true, dtype=np.float64)
    p = clip_probs(y_prob)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_t)
    if n == 0:
        return 0.0

    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        obs_rate = float(np.mean(y_t[mask]))
        pred_mean = float(np.mean(p[mask]))
        ece += (cnt / n) * abs(obs_rate - pred_mean)
    return float(ece)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, float]:
    """Compute comprehensive clinical discrimination, calibration, and operating-point metrics."""
    y_t = np.asarray(y_true, dtype=np.int64)
    p = clip_probs(y_prob)
    y_pred = (p >= threshold).astype(np.int64)

    has_both = len(np.unique(y_t)) == 2
    roc_auc = float(cast(Any, roc_auc_score(y_t, p))) if has_both else float("nan")
    pr_auc = float(cast(Any, average_precision_score(y_t, p))) if has_both else float("nan")
    brier = float(cast(Any, brier_score_loss(y_t, p)))
    ll = float(cast(Any, log_loss(y_t, p, labels=[0, 1])))
    ece = expected_calibration_error(y_t, p, n_bins=10)

    cm = confusion_matrix(y_t, y_pred, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    accuracy = (tp + tn) / max(1, tp + tn + fp + fn)
    f1 = (2.0 * ppv * sensitivity / (ppv + sensitivity)) if (ppv + sensitivity) > 0 else 0.0
    # F2 weights Sensitivity (Recall) 2x higher than Precision (clinical screening focus)
    f2 = (5.0 * ppv * sensitivity / (4.0 * ppv + sensitivity)) if (4.0 * ppv + sensitivity) > 0 else 0.0

    return {
        "pr_auc": round(pr_auc, 5),
        "roc_auc": round(roc_auc, 5),
        "brier_score": round(brier, 5),
        "log_loss": round(ll, 5),
        "ece": round(ece, 5),
        "threshold": round(float(threshold), 4),
        "sensitivity": round(float(sensitivity), 5),
        "specificity": round(float(specificity), 5),
        "fn_rate": round(float(1.0 - sensitivity), 5),
        "ppv": round(float(ppv), 5),
        "npv": round(float(npv), 5),
        "f1": round(float(f1), 5),
        "f2": round(float(f2), 5),
        "accuracy": round(float(accuracy), 5),
        "tp": float(tp),
        "fp": float(fp),
        "tn": float(tn),
        "fn": float(fn),
    }


def tune_screening_threshold(
    y_val: np.ndarray,
    y_prob_val: np.ndarray,
    target_sensitivity: float = TARGET_SCREENING_SENSITIVITY,
) -> dict[str, float]:
    """
    Tune clinical decision thresholds strictly on Validation probabilities.

    Returns:
      - screening_threshold: Highest threshold achieving Sensitivity >= target_sensitivity
        (minimizes false alarms while guaranteeing high disease-detection recall).
      - youden_threshold: Threshold maximizing Youden's J = Sensitivity + Specificity - 1.
      - f2_threshold: Threshold maximizing clinical F2 score (recall-weighted).
    """
    y_t = np.asarray(y_val, dtype=np.int64)
    p = clip_probs(y_prob_val)
    grid = np.concatenate([np.linspace(0.005, 0.10, 96), np.linspace(0.105, 0.95, 170)])

    best_screen_thr = 0.005
    best_screen_spec = -1.0
    best_youden_thr = 0.50
    best_youden_val = -2.0
    best_f2_thr = 0.50
    best_f2_val = -1.0

    pos_total = int(np.sum(y_t == 1))
    neg_total = int(np.sum(y_t == 0))

    for thr in grid:
        pred = (p >= thr).astype(np.int64)
        tp = int(np.sum((pred == 1) & (y_t == 1)))
        tn = int(np.sum((pred == 0) & (y_t == 0)))
        fp = neg_total - tn

        sens = tp / pos_total if pos_total > 0 else 0.0
        spec = tn / neg_total if neg_total > 0 else 0.0
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f2 = (5.0 * ppv * sens / (4.0 * ppv + sens)) if (4.0 * ppv + sens) > 0 else 0.0
        youden = sens + spec - 1.0

        if sens >= target_sensitivity and spec >= best_screen_spec:
            best_screen_spec = spec
            best_screen_thr = float(thr)

        if youden > best_youden_val:
            best_youden_val = youden
            best_youden_thr = float(thr)

        if f2 > best_f2_val:
            best_f2_val = f2
            best_f2_thr = float(thr)

    return {
        "screening_threshold": round(best_screen_thr, 4),
        "target_sensitivity": round(float(target_sensitivity), 4),
        "youden_threshold": round(best_youden_thr, 4),
        "f2_threshold": round(best_f2_thr, 4),
    }

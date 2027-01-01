# ==============================================================================
# FILE: scripts/evaluation/metrics.py
# PURPOSE: Imbalance-aware multi-class classification & probability calibration
#          metrics: Macro-F1 (headline), Balanced Accuracy, Top-1 Accuracy,
#          Multi-Class Log Loss, Multi-Class Brier Score, ECE, and per-class F1.
# ==============================================================================

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
)


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error (ECE) on top-1 predicted confidence."""
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    acc = (pred == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(y_true), 1)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(acc[mask]) - np.mean(conf[mask])))
    return float(ece)


def compute_multiclass_brier(y_true: np.ndarray, probs: np.ndarray, num_classes: int) -> float:
    """Multi-class Brier score: mean over samples of sum_k (p_ik - y_ik)^2 (range 0..2)."""
    onehot = np.eye(num_classes, dtype=float)[y_true]
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def compute_classification_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    class_names: dict[int, str],
) -> dict[str, Any]:
    """Compute complete classification + probability calibration metrics."""
    yt = np.asarray(y_true, dtype=int)
    pr = np.asarray(probs, dtype=float)
    pr = np.clip(pr, 1e-7, 1.0)
    pr = pr / pr.sum(axis=1, keepdims=True)
    num_classes = pr.shape[1]
    labels = list(range(num_classes))
    yp = np.argmax(pr, axis=1)

    macro_f1 = float(f1_score(yt, yp, labels=labels, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(yt, yp, labels=labels, average="weighted", zero_division=0))
    bal_acc = float(balanced_accuracy_score(yt, yp))
    top1_acc = float(accuracy_score(yt, yp))
    ll = float(log_loss(yt, pr, labels=labels))
    brier = compute_multiclass_brier(yt, pr, num_classes=num_classes)
    ece = compute_ece(yt, pr)

    prec, rec, f1s, sup = precision_recall_fscore_support(yt, yp, labels=labels, average=None, zero_division=0)
    per_class = {
        class_names.get(k, str(k)): {
            "precision": round(float(prec[k]), 5),
            "recall": round(float(rec[k]), 5),
            "f1": round(float(f1s[k]), 5),
            "support": int(sup[k]),
        }
        for k in labels
    }
    cm = confusion_matrix(yt, yp, labels=labels).tolist()

    return {
        "macro_f1": round(macro_f1, 5),
        "weighted_f1": round(weighted_f1, 5),
        "balanced_accuracy": round(bal_acc, 5),
        "accuracy": round(top1_acc, 5),
        "log_loss": round(ll, 5),
        "brier_score": round(brier, 5),
        "ece": round(ece, 5),
        "minority_min_recall": round(float(np.min(rec)), 5),
        "n_samples": int(len(yt)),
        "per_class": per_class,
        "confusion_matrix": cm,
    }

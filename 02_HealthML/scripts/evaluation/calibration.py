# ==============================================================================
# FILE: scripts/evaluation/calibration.py
# PURPOSE: Post-hoc binary probability calibration (Raw vs. Platt Sigmoid vs.
#          Isotonic Regression) fit strictly on OOF predictions and selected
#          on Validation Brier Score + Log Loss
# ==============================================================================

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from scripts.evaluation.metrics import clip_probs, compute_binary_metrics


def _logit(p: np.ndarray) -> np.ndarray:
    p_c = clip_probs(p)
    return np.log(p_c / (1.0 - p_c))


@dataclass
class ProbabilityCalibrator:
    """Serializable binary probability calibrator ('raw', 'sigmoid', or 'isotonic')."""

    method: str = "raw"
    calibrator: Any = None

    def transform(self, probs: np.ndarray) -> np.ndarray:
        p = clip_probs(probs)
        if self.method == "raw" or self.calibrator is None:
            return p
        if self.method == "sigmoid":
            logits = _logit(p).reshape(-1, 1)
            return clip_probs(self.calibrator.predict_proba(logits)[:, 1])
        if self.method == "isotonic":
            return clip_probs(self.calibrator.predict(p))
        raise ValueError(f"Unknown calibration method: {self.method}")


def fit_best_calibrator(
    y_oof: np.ndarray,
    p_oof: np.ndarray,
    y_val: np.ndarray,
    p_val: np.ndarray,
) -> tuple[ProbabilityCalibrator, dict[str, dict[str, float]]]:
    """
    Fit Platt Sigmoid and Isotonic calibrators on OOF predictions only, then
    select the calibrator minimizing Validation Brier Score (tie-broken by Log Loss).
    """
    y_o = np.asarray(y_oof, dtype=np.int64)
    p_o = clip_probs(p_oof)
    y_v = np.asarray(y_val, dtype=np.int64)
    p_v = clip_probs(p_val)

    candidates: dict[str, ProbabilityCalibrator] = {
        "raw": ProbabilityCalibrator(method="raw", calibrator=None),
    }

    # 1. Platt Sigmoid scaling on OOF log-odds (sklearn >= 1.10 uses alpha = 1/C)
    platt = LogisticRegression(alpha=0.1, max_iter=1000)
    platt.fit(_logit(p_o).reshape(-1, 1), y_o)
    candidates["sigmoid"] = ProbabilityCalibrator(method="sigmoid", calibrator=platt)

    # 2. Isotonic Regression on OOF probabilities
    iso = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip")
    iso.fit(p_o, y_o)
    candidates["isotonic"] = ProbabilityCalibrator(method="isotonic", calibrator=iso)

    val_scores: dict[str, dict[str, float]] = {}
    best_name = "raw"
    best_key = (float("inf"), float("inf"))

    for name, cal in candidates.items():
        p_cal = cal.transform(p_v)
        m = compute_binary_metrics(y_v, p_cal, threshold=0.50)
        val_scores[name] = {
            "brier_score": m["brier_score"],
            "log_loss": m["log_loss"],
            "ece": m["ece"],
            "roc_auc": m["roc_auc"],
            "pr_auc": m["pr_auc"],
        }
        key = (m["brier_score"], m["log_loss"])
        if key < best_key:
            best_key = key
            best_name = name

    return candidates[best_name], val_scores


def calibration_curve_table(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Build a bin-by-bin reliability table for calibration curve visualizations."""
    y_t = np.asarray(y_true, dtype=np.float64)
    p = clip_probs(y_prob)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows: list[dict[str, float | int]] = []

    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (p >= lo) & (p <= hi) if i == n_bins - 1 else (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        rows.append(
            {
                "bin_index": i + 1,
                "bin_low": round(lo, 2),
                "bin_high": round(hi, 2),
                "count": cnt,
                "mean_predicted": float(np.mean(p[mask])),
                "observed_rate": float(np.mean(y_t[mask])),
            }
        )
    return pd.DataFrame(rows)

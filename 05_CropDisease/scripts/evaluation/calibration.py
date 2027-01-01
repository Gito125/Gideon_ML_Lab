# ==============================================================================
# FILE: scripts/evaluation/calibration.py
# PURPOSE: Post-hoc Temperature Scaling fitted strictly on validation logits
#          to minimize negative log-likelihood (NLL) without changing argmax.
# ==============================================================================

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax


def probs_to_logits(probs: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(probs, dtype=float), 1e-7, 1.0)
    clipped = clipped / clipped.sum(axis=1, keepdims=True)
    return np.log(clipped)


@dataclass(frozen=True)
class TemperatureScaler:
    temperature: float

    @classmethod
    def fit(cls, val_logits: np.ndarray, y_val: np.ndarray) -> TemperatureScaler:
        logits = np.asarray(val_logits, dtype=float)
        yv = np.asarray(y_val, dtype=int)

        def nll(temp: float) -> float:
            scaled = softmax(logits / max(temp, 0.05), axis=1)
            p_true = np.clip(scaled[np.arange(len(yv)), yv], 1e-12, 1.0)
            return float(-np.mean(np.log(p_true)))

        res = minimize_scalar(nll, bounds=(0.2, 5.0), method="bounded")
        return cls(temperature=round(float(res.x), 5))

    def transform_logits(self, logits: np.ndarray) -> np.ndarray:
        return np.asarray(softmax(np.asarray(logits, dtype=float) / max(self.temperature, 0.05), axis=1), dtype=float)

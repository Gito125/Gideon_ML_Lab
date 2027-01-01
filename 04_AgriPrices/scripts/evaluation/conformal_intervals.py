# ==============================================================================
# FILE: scripts/evaluation/conformal_intervals.py
# PURPOSE: Split-conformal & Conformalized Quantile Regression (CQR) uncertainty
#          calibration in log-return space (guarantees positive price intervals).
# ==============================================================================

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ConformalCalibrator:
    """Symmetric split-conformal half-widths in log-return space fitted on validation."""

    q80_radius: float
    q90_radius: float
    n_cal: int

    @classmethod
    def fit(cls, val_true_log_ret: np.ndarray, val_pred_log_ret: np.ndarray) -> ConformalCalibrator:
        resid = np.abs(np.asarray(val_true_log_ret, dtype=float) - np.asarray(val_pred_log_ret, dtype=float))
        n = len(resid)
        if n == 0:
            return cls(q80_radius=0.10, q90_radius=0.15, n_cal=0)

        def _conformal_q(alpha: float) -> float:
            level = min(np.ceil((1.0 - alpha) * (n + 1)) / n, 1.0)
            return float(np.quantile(resid, level))

        return cls(
            q80_radius=_conformal_q(0.20),
            q90_radius=_conformal_q(0.10),
            n_cal=n,
        )

    def predict_price_bands(
        self,
        origin_price: np.ndarray,
        pred_log_ret: np.ndarray,
    ) -> dict[str, np.ndarray]:
        p0 = np.clip(np.asarray(origin_price, dtype=float), 1e-6, None)
        pr = np.asarray(pred_log_ret, dtype=float)
        return {
            "lower_80": p0 * np.exp(pr - self.q80_radius),
            "upper_80": p0 * np.exp(pr + self.q80_radius),
            "lower_90": p0 * np.exp(pr - self.q90_radius),
            "upper_90": p0 * np.exp(pr + self.q90_radius),
        }

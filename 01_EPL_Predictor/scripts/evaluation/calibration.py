# ==============================================================================
# FILE: scripts/evaluation/calibration.py
# PURPOSE: Probability calibration checks (ECE, reliability bins) & recalibration
# ==============================================================================

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for path in (PROJECT_ROOT, SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.config import CLASS_NAMES, LOGS_DIR
from scripts.evaluation.metrics import ArrayLike, validate_probabilities
from scripts.utils.logging_setup import get_logger
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner


def compute_ece(
    y_true: ArrayLike,
    y_proba: ArrayLike,
    n_bins: int = 10,
    class_names: list[str] | None = None,
) -> dict[str, Any]:
    """Compute per-class and macro Expected Calibration Error (ECE) + reliability bin data."""
    resolved_names = class_names or list(CLASS_NAMES)
    y_arr = np.asarray(y_true, dtype=int)
    probs = validate_probabilities(y_proba)
    n_samples = len(y_arr)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)

    per_class: dict[str, dict[str, Any]] = {}
    ece_values: list[float] = []

    for cls_idx, cls_name in enumerate(resolved_names):
        p_c = probs[:, cls_idx]
        y_c = (y_arr == cls_idx).astype(np.float64)

        bin_confs: list[float] = []
        bin_accs: list[float] = []
        bin_counts: list[int] = []
        ece_c = 0.0

        for b in range(n_bins):
            low, high = float(bin_edges[b]), float(bin_edges[b + 1])
            mask = (p_c >= low) & (p_c <= high if b == n_bins - 1 else p_c < high)
            count = int(mask.sum())
            bin_counts.append(count)
            if count > 0:
                conf = float(p_c[mask].mean())
                acc = float(y_c[mask].mean())
                ece_c += (count / n_samples) * abs(acc - conf)
                bin_confs.append(conf)
                bin_accs.append(acc)
            else:
                bin_confs.append(float("nan"))
                bin_accs.append(float("nan"))

        ece_values.append(ece_c)
        per_class[cls_name] = {
            "ece": float(ece_c),
            "bin_confs": bin_confs,
            "bin_accs": bin_accs,
            "bin_counts": bin_counts,
        }

    return {
        "macro_ece": float(np.mean(ece_values)),
        "per_class": per_class,
        "bin_edges": bin_edges.tolist(),
    }


def apply_temperature_scaling(y_proba: ArrayLike, temperature: float) -> npt.NDArray[np.float64]:
    """Apply scalar temperature T to predicted probabilities via numerically stable log-softmax."""
    probs = validate_probabilities(y_proba)
    scaled_logits = np.log(probs) / max(float(temperature), 1e-4)
    scaled_logits -= scaled_logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(scaled_logits)
    return validate_probabilities(exp_logits / exp_logits.sum(axis=1, keepdims=True))


def fit_temperature_scaling(y_val: ArrayLike, val_proba: ArrayLike, logger=None) -> float:
    """Fit 1-parameter temperature scaling strictly on Validation probabilities to minimize log loss."""
    logger = logger or get_logger("calibration", "calibration")
    y_arr = np.asarray(y_val, dtype=int)
    probs = validate_probabilities(val_proba)

    before_ll = float(log_loss(y_arr, probs, labels=[0, 1, 2]))

    def _objective(temp: float) -> float:
        cal_p = apply_temperature_scaling(probs, temp)
        return float(log_loss(y_arr, cal_p, labels=[0, 1, 2]))

    res: Any = minimize_scalar(_objective, bounds=(0.25, 4.0), method="bounded")
    best_temp = float(res.x)
    after_ll = float(res.fun)
    logger.info(
        "Temperature scaling fit | T=%.4f | Val log_loss: %.5f -> %.5f (delta=%+.5f)",
        best_temp, before_ll, after_ll, after_ll - before_ll,
    )
    # Guard against numerical jitter: if T does not strictly improve Val log loss, keep T=1.0
    return best_temp if after_ll < before_ll - 1e-6 else 1.0


def fit_platt_ovr_calibrator(y_val: ArrayLike, val_proba: ArrayLike, logger=None) -> list[LogisticRegression]:
    """Fit one-vs-rest Platt sigmoid calibrators strictly on Validation probabilities."""
    logger = logger or get_logger("calibration", "calibration")
    y_arr = np.asarray(y_val, dtype=int)
    probs = validate_probabilities(val_proba)
    logits = np.log(probs / np.clip(1.0 - probs, 1e-15, 1.0))

    calibrators: list[LogisticRegression] = []
    for cls_idx in range(3):
        lr = LogisticRegression(alpha=0.1, solver="lbfgs")
        lr.fit(logits[:, [cls_idx]], (y_arr == cls_idx).astype(int))
        calibrators.append(lr)

    cal_probs = apply_platt_ovr_calibrator(probs, calibrators)
    before_ll = float(log_loss(y_arr, probs, labels=[0, 1, 2]))
    after_ll = float(log_loss(y_arr, cal_probs, labels=[0, 1, 2]))
    logger.info(
        "Platt OvR calibrator fit | Val log_loss: %.5f -> %.5f (delta=%+.5f)",
        before_ll, after_ll, after_ll - before_ll,
    )
    return calibrators


def apply_platt_ovr_calibrator(
    y_proba: ArrayLike,
    calibrators: list[LogisticRegression],
) -> npt.NDArray[np.float64]:
    """Apply fitted one-vs-rest Platt calibrators and re-normalize probabilities across 3 classes."""
    probs = validate_probabilities(y_proba)
    logits = np.log(probs / np.clip(1.0 - probs, 1e-15, 1.0))
    raw_cal = np.column_stack([
        np.asarray(cal.predict_proba(logits[:, [idx]]), dtype=np.float64)[:, 1]
        for idx, cal in enumerate(calibrators)
    ])
    return validate_probabilities(raw_cal / raw_cal.sum(axis=1, keepdims=True))


def main() -> None:
    from scripts.evaluation.metrics import odds_to_implied_probs
    from scripts.evaluation.splits import get_phase1_splits

    started = time.monotonic()
    logger = get_file_logger("calibration", "calibration")
    print_banner(
        "calibration.py — Reliability & ECE Audit (Validation 2024-25)",
        ["[cyan]Checking Bookmaker Implied Probabilities ECE + Temperature Scaling smoke test[/cyan]"],
        border_style="magenta",
    )

    split = get_phase1_splits(allow_test=False, logger=logger)
    y_val = split.y_val.to_numpy(dtype=int)
    odds_proba = odds_to_implied_probs(split.meta_val)

    ece_before = compute_ece(y_val, odds_proba, n_bins=10)
    best_t = fit_temperature_scaling(y_val, odds_proba, logger=logger)
    cal_proba = apply_temperature_scaling(odds_proba, best_t)
    ece_after = compute_ece(y_val, cal_proba, n_bins=10)

    table = make_table(
        f"Calibration Audit on Validation 2024-25 ({time.monotonic() - started:.2f}s)",
        [
            ("Class", "left", "bold"),
            ("ECE (Raw)", "right", "cyan"),
            (f"ECE (Temp T={best_t:.2f})", "right", "green"),
        ],
    )
    for cls_name in CLASS_NAMES:
        table.add_row(
            cls_name,
            f"{ece_before['per_class'][cls_name]['ece']:.4f}",
            f"{ece_after['per_class'][cls_name]['ece']:.4f}",
        )
    table.add_section()
    table.add_row("Macro ECE", f"{ece_before['macro_ece']:.4f}", f"{ece_after['macro_ece']:.4f}")

    console.print()
    console.print(table)
    console.print(f"[dim]Full log -> {LOGS_DIR / 'calibration.log'}[/dim]\n")


if __name__ == "__main__":
    main()

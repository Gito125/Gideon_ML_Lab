# Evaluation Utilities (Phase 1)

Shared, leakage-proof evaluation tools imported by every model in `scripts/models/`:

- `splits.py` — Chronological Train (`2021-22`–`2023-24`) / Validation (`2024-25`) / Test (`2025-26`) splitters + expanding-window CV helper + strict date-order assertions.
- `metrics.py` — Multiclass log loss, multiclass Brier score, accuracy, macro/weighted F1, per-class precision/recall, multiclass ROC-AUC, and experiment ledger logging.
- `calibration.py` — Reliability bins, Expected Calibration Error (ECE), and validation-only probability calibration (Platt/sigmoid & isotonic).

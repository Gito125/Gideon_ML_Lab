# ==============================================================================
# FILE: scripts/forecasting/common.py
# PURPOSE: Shared champion loader & single-row / batch prediction helper
#          supporting both single-model and multi-member ensemble champions.
# ==============================================================================

from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd

from scripts.config import ACTIVE_HORIZON, ACTIVE_PHASE, MODELS_DIR, PRICE_COL, model_artifact_path
from scripts.models.common import reconstruct_price


def load_champion(horizon: int = ACTIVE_HORIZON, phase: str = ACTIVE_PHASE) -> dict[str, Any]:
    path = model_artifact_path("champion", horizon=horizon, phase=phase)
    if not path.exists():
        raise FileNotFoundError(
            f"Champion model not found: {path}. Run scripts/models/ensemble/train.py first."
        )
    return dict(joblib.load(path))


def predict_with_champion(champion: dict[str, Any], feat_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Run point + 80%/90% conformal interval forecast using a saved champion bundle."""
    fcols: list[str] = list(champion["feature_columns"])
    X = feat_df[fcols].to_numpy(dtype=np.float32)
    p0 = feat_df[PRICE_COL].to_numpy(dtype=float)

    if champion.get("is_ensemble", False):
        member_files = champion.get("member_artifacts", [])
        if not member_files:
            raise ValueError("Ensemble champion has no member_artifacts recorded.")
        preds = []
        for fname in member_files:
            art = joblib.load(MODELS_DIR / fname)
            preds.append(np.asarray(art["model"].predict(X), dtype=float))
        mat = np.column_stack(preds)
        if champion.get("meta_model") is not None and mat.shape[1] == len(champion.get("member_slugs", [])):
            pred_ret = np.asarray(champion["meta_model"].predict(mat), dtype=float)
        elif champion.get("weights") is not None:
            raw_w = np.asarray(champion["weights"], dtype=float)
            idxs = champion.get("live_member_indices")
            w = raw_w[idxs] if idxs is not None else raw_w[: mat.shape[1]]
            w = w / max(float(np.sum(w)), 1e-8)
            pred_ret = mat @ w
        else:
            pred_ret = np.mean(mat, axis=1)
    elif "model" in champion and champion["model"] is not None:
        pred_ret = np.asarray(champion["model"].predict(X), dtype=float)
    elif champion.get("fallback_ml_artifact"):
        art = joblib.load(MODELS_DIR / str(champion["fallback_ml_artifact"]))
        pred_ret = np.asarray(art["model"].predict(X), dtype=float)
    else:
        pred_ret = np.zeros(len(feat_df), dtype=float)

    pred_price = reconstruct_price(p0, pred_ret)
    bands = champion["calibrator"].predict_price_bands(p0, pred_ret)
    return {
        "pred_log_return": pred_ret,
        "pred_price": pred_price,
        **bands,
    }

"""Shared HealthML (02_HealthML Phases 1 & 2) live inference engine.

Used by both api/serve (live local FastAPI via health_worker.py) and
api/export/export_health.py (saved examples.json).
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any

import joblib

REPO_ROOT = Path(__file__).resolve().parents[2]
HEALTH_ROOT = REPO_ROOT / "02_HealthML"

DATASET_TO_PHASE = {
    "clinic": "1",
    "survey": "2",
}

# Exact training ranges from Gate 0 (docs/DISCOVERY.md §8)
CLINIC_RANGES: dict[str, tuple[float, float]] = {
    "age_years": (29.5, 65.0),
    "sex": (0, 1),
    "height": (120.0, 207.0),
    "weight": (35.0, 200.0),
    "ap_hi": (70.0, 240.0),
    "ap_lo": (40.0, 180.0),
    "cholesterol": (1, 3),
    "gluc": (1, 3),
    "smoke": (0, 1),
    "alco": (0, 1),
    "active": (0, 1),
}

SURVEY_RANGES: dict[str, tuple[float, float]] = {
    "diabetes_status": (0, 1),
    "high_bp": (0, 1),
    "high_chol": (0, 1),
    "chol_check": (0, 1),
    "bmi": (12.0, 98.0),
    "smoker": (0, 1),
    "stroke": (0, 1),
    "phys_activity": (0, 1),
    "fruits": (0, 1),
    "veggies": (0, 1),
    "hvy_alcohol_consump": (0, 1),
    "any_healthcare": (0, 1),
    "no_doc_bc_cost": (0, 1),
    "gen_hlth": (1, 5),
    "ment_hlth": (0, 30),
    "phys_hlth": (0, 30),
    "diff_walk": (0, 1),
    "sex": (0, 1),
    "age_bracket": (1, 13),
    "education": (1, 6),
    "income": (1, 8),
}


def _ensure_health_on_path() -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
    for p in (str(HEALTH_ROOT), str(HEALTH_ROOT / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)


class HealthEngine:
    """Lazy-loaded HealthML predictor supporting both Clinic exam (P1) and Health survey (P2)."""

    def __init__(self) -> None:
        _ensure_health_on_path()
        self._artifacts: dict[str, dict[str, Any]] = {}

    def _get_artifact(self, dataset: str) -> dict[str, Any]:
        if dataset not in DATASET_TO_PHASE:
            raise ValueError("dataset must be 'clinic' or 'survey'.")
        if dataset not in self._artifacts:
            phase = DATASET_TO_PHASE[dataset]
            path = HEALTH_ROOT / f"models/champion_phase{phase}.joblib"
            self._artifacts[dataset] = joblib.load(path)
        return self._artifacts[dataset]

    def loaded_datasets(self) -> list[str]:
        return sorted(self._artifacts.keys())

    def validate_fields(self, dataset: str, fields: dict[str, Any]) -> dict[str, float]:
        if dataset not in DATASET_TO_PHASE:
            raise ValueError("dataset must be 'clinic' or 'survey'.")
        ranges = CLINIC_RANGES if dataset == "clinic" else SURVEY_RANGES
        cleaned: dict[str, float] = {}
        for key, (lo, hi) in ranges.items():
            if key not in fields:
                raise ValueError(f"Missing required field '{key}'.")
            val = float(fields[key])
            if not math.isfinite(val) or val < lo or val > hi:
                raise ValueError(f"Field '{key}' must be between {lo} and {hi} (got {val}).")
            cleaned[key] = val

        if dataset == "clinic" and cleaned["ap_lo"] >= cleaned["ap_hi"]:
            raise ValueError("Diastolic blood pressure (ap_lo) must be lower than systolic (ap_hi).")
        return cleaned

    def predict(self, dataset: str, fields: dict[str, Any]) -> dict[str, Any]:
        cleaned = self.validate_fields(dataset, fields)
        art = self._get_artifact(dataset)
        phase = DATASET_TO_PHASE[dataset]

        from scripts.screening.common import (
            classify_risk_tier,
            predict_calibrated_from_artifact,
            raw_records_to_features,
        )

        feat_df = raw_records_to_features([cleaned], phase=phase)
        prob = float(predict_calibrated_from_artifact(art, feat_df)[0])
        cutoff = float(art["thresholds"]["screening_threshold"])
        flagged = bool(prob >= cutoff)
        tier = str(classify_risk_tier(prob, cutoff))

        return {
            "dataset": dataset,
            "model_name": str(art["display_name"]),
            "probability": round(prob, 5),
            "cutoff": round(cutoff, 5),
            "flagged": flagged,
            "risk_tier": tier,
            "fields": cleaned,
        }

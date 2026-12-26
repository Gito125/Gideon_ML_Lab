# ==============================================================================
# FILE: scripts/feature_engineering/01_clinical_indices.py
# PURPOSE: Deterministic, row-level clinical & physiological feature engineering
#          (100% leak-free — uses only single-patient measurements)
# ==============================================================================

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.config import ACTIVE_PHASE


def _who_bmi_category(bmi: np.ndarray) -> np.ndarray:
    """Map BMI (kg/m^2) to WHO ordinal tier: 0=Underweight, 1=Normal, 2=Overweight, 3=Obese."""
    return np.select(
        [bmi < 18.5, bmi < 25.0, bmi < 30.0],
        [0, 1, 2],
        default=3,
    ).astype(np.int64)


def add_clinical_indices_phase1(df: pd.DataFrame) -> pd.DataFrame:
    """Compute cardiovascular exam indices for Phase 1 (70k OpenML 45547)."""
    out = df.copy()
    height_m = out["height"].to_numpy(dtype=float) / 100.0
    weight_kg = out["weight"].to_numpy(dtype=float)
    ap_hi = out["ap_hi"].to_numpy(dtype=float)
    ap_lo = out["ap_lo"].to_numpy(dtype=float)
    chol = out["cholesterol"].to_numpy(dtype=int)
    gluc = out["gluc"].to_numpy(dtype=int)

    bmi = np.round(weight_kg / np.square(height_m), 2)
    out["bmi"] = bmi
    out["bmi_category"] = _who_bmi_category(bmi)
    out["obese_flag"] = (bmi >= 30.0).astype(np.int64)

    # Hemodynamic indices: Pulse Pressure & Mean Arterial Pressure (MAP)
    pulse_pressure = ap_hi - ap_lo
    out["pulse_pressure"] = np.round(pulse_pressure, 2)
    out["map_bp"] = np.round(ap_lo + pulse_pressure / 3.0, 2)

    # AHA/ACC Blood Pressure clinical stages (0=Normal, 1=Elevated, 2=Stage 1, 3=Stage 2, 4=Crisis)
    out["bp_stage"] = np.select(
        [
            (ap_hi >= 180) | (ap_lo >= 120),
            (ap_hi >= 140) | (ap_lo >= 90),
            (ap_hi >= 130) | (ap_lo >= 80),
            (ap_hi >= 120) & (ap_lo < 80),
        ],
        [4, 3, 2, 1],
        default=0,
    ).astype(np.int64)

    out["hypertension_flag"] = ((ap_hi >= 140) | (ap_lo >= 90)).astype(np.int64)
    out["high_chol_flag"] = (chol >= 2).astype(np.int64)
    out["very_high_chol_flag"] = (chol == 3).astype(np.int64)
    out["high_gluc_flag"] = (gluc >= 2).astype(np.int64)
    return out


def add_clinical_indices_phase2(df: pd.DataFrame) -> pd.DataFrame:
    """Compute cardiometabolic & health-burden indices for Phase 2 (253k CDC BRFSS)."""
    out = df.copy()
    bmi = out["bmi"].to_numpy(dtype=float)
    out["bmi_category"] = _who_bmi_category(bmi)
    out["obese_flag"] = (bmi >= 30.0).astype(np.int64)

    ment = out["ment_hlth"].to_numpy(dtype=float)
    phys = out["phys_hlth"].to_numpy(dtype=float)
    out["total_unhealthy_days"] = np.clip(ment + phys, 0.0, 30.0).astype(np.float64)
    out["poor_health_flag"] = (out["gen_hlth"].to_numpy(dtype=int) >= 4).astype(np.int64)

    # Cardiometabolic risk-factor count (0..5)
    diab_pos = (
        (out["diabetes_status"].to_numpy(dtype=int) > 0).astype(np.int64)
        if "diabetes_status" in out.columns
        else np.zeros(len(out), dtype=np.int64)
    )
    out["cardiometabolic_count"] = (
        out["high_bp"].to_numpy(dtype=np.int64)
        + out["high_chol"].to_numpy(dtype=np.int64)
        + diab_pos
        + out["obese_flag"].to_numpy(dtype=np.int64)
        + out["stroke"].to_numpy(dtype=np.int64)
    )

    out["healthy_diet_score"] = (
        out["fruits"].to_numpy(dtype=np.int64) + out["veggies"].to_numpy(dtype=np.int64)
    )
    out["access_barrier_flag"] = (
        (out["any_healthcare"].to_numpy(dtype=int) == 0)
        | (out["no_doc_bc_cost"].to_numpy(dtype=int) == 1)
    ).astype(np.int64)
    return out


def add_clinical_indices(df: pd.DataFrame, phase: str | None = None) -> pd.DataFrame:
    """Dispatch clinical index feature engineering for the active phase."""
    p = ACTIVE_PHASE if phase is None else str(phase).strip()
    if p == "1":
        return add_clinical_indices_phase1(df)
    return add_clinical_indices_phase2(df)

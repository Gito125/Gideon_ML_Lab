# ==============================================================================
# FILE: scripts/feature_engineering/02_interactions.py
# PURPOSE: Row-level clinical interaction & composite lifestyle/metabolic burden
#          features (strictly single-patient, zero target leakage)
# ==============================================================================

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.config import ACTIVE_PHASE


def add_interactions_phase1(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Phase 1 cardiovascular interaction & composite risk features."""
    out = df.copy()
    age = out["age_years"].to_numpy(dtype=float)
    ap_hi = out["ap_hi"].to_numpy(dtype=float)
    ap_lo = out["ap_lo"].to_numpy(dtype=float)
    pp = out["pulse_pressure"].to_numpy(dtype=float)
    bmi = out["bmi"].to_numpy(dtype=float)

    # Modifiable lifestyle risk burden (0 = optimal, 3 = smokes + alcohol + inactive)
    out["lifestyle_risk_score"] = (
        out["smoke"].to_numpy(dtype=np.int64)
        + out["alco"].to_numpy(dtype=np.int64)
        + (1 - out["active"].to_numpy(dtype=np.int64))
    )

    # Stacked metabolic/hemodynamic burden (0..4)
    out["metabolic_risk_count"] = (
        out["hypertension_flag"].to_numpy(dtype=np.int64)
        + out["high_chol_flag"].to_numpy(dtype=np.int64)
        + out["high_gluc_flag"].to_numpy(dtype=np.int64)
        + out["obese_flag"].to_numpy(dtype=np.int64)
    )

    # Vascular aging & hemodynamic ratio interactions
    out["age_x_ap_hi"] = np.round((age * ap_hi) / 100.0, 3)
    out["age_x_pulse_pressure"] = np.round((age * pp) / 100.0, 3)
    out["bmi_x_ap_hi"] = np.round((bmi * ap_hi) / 100.0, 3)
    out["bp_ratio"] = np.round(ap_hi / ap_lo, 4)
    out["chol_x_gluc"] = (
        out["cholesterol"].to_numpy(dtype=np.int64) * out["gluc"].to_numpy(dtype=np.int64)
    )
    return out


def add_interactions_phase2(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Phase 2 CDC population-health interaction & composite burden features."""
    out = df.copy()
    age_b = out["age_bracket"].to_numpy(dtype=np.int64)

    # Modifiable lifestyle risk score (0..5)
    out["lifestyle_risk_score"] = (
        out["smoker"].to_numpy(dtype=np.int64)
        + out["hvy_alcohol_consump"].to_numpy(dtype=np.int64)
        + (1 - out["phys_activity"].to_numpy(dtype=np.int64))
        + (1 - out["fruits"].to_numpy(dtype=np.int64))
        + (1 - out["veggies"].to_numpy(dtype=np.int64))
    )

    # Age × clinical comorbidity & self-rated health interactions
    out["age_x_high_bp"] = age_b * out["high_bp"].to_numpy(dtype=np.int64)
    out["age_x_gen_hlth"] = age_b * out["gen_hlth"].to_numpy(dtype=np.int64)
    out["age_x_cardiometabolic"] = age_b * out["cardiometabolic_count"].to_numpy(dtype=np.int64)
    out["mobility_x_phys_hlth"] = (
        out["diff_walk"].to_numpy(dtype=np.int64) * out["phys_hlth"].to_numpy(dtype=np.int64)
    )
    out["socioeconomic_index"] = (
        out["education"].to_numpy(dtype=np.int64) + out["income"].to_numpy(dtype=np.int64)
    )
    return out


def add_clinical_interactions(df: pd.DataFrame, phase: str | None = None) -> pd.DataFrame:
    """Dispatch clinical interaction feature engineering for the active phase."""
    p = ACTIVE_PHASE if phase is None else str(phase).strip()
    if p == "1":
        return add_interactions_phase1(df)
    return add_interactions_phase2(df)

# ==============================================================================
# FILE: scripts/screening/common.py
# PURPOSE: Shared model loader, raw-to-engineered single-patient transformer,
#          risk-tier classifier, and holistic per-patient risk attribution
# ==============================================================================

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from scripts.config import (
    ACTIVE_PHASE,
    AGE_GROUP_COL,
    CLEAN_PATIENTS_PARQUET,
    PATIENT_ID_COL,
    SEX_COL,
    TARGET_COL,
    model_artifact_path,
)
from scripts.evaluation.splits import get_stratified_splits
from scripts.models.common import load_active_split, predict_calibrated_from_artifact
from scripts.visualization.viz_style import pretty_feature_name


def _import_build_features() -> Any:
    mod_path = Path(__file__).resolve().parents[1] / "feature_engineering" / "03_build_features.py"
    spec = importlib.util.spec_from_file_location("health_build_features", mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def age_to_group_phase1(age_years: float) -> str:
    if age_years < 45.0:
        return "<45"
    if age_years < 55.0:
        return "45-54"
    if age_years < 65.0:
        return "55-64"
    return "65+"


def bracket_to_group_phase2(bracket: float) -> str:
    if bracket <= 5:
        return "<45"
    if bracket <= 7:
        return "45-54"
    if bracket <= 9:
        return "55-64"
    return "65+"


def load_champion_or_best() -> dict[str, Any]:
    """Load the active phase's crowned Champion artifact (falling back to best saved model)."""
    for slug in ("champion", "ensemble_stacking", "ensemble_weighted", "xgboost", "gradient_boosting", "logistic_regression"):
        path = model_artifact_path(slug)
        if path.exists():
            return joblib.load(path)
    raise FileNotFoundError(
        f"No trained Phase {ACTIVE_PHASE} model found in models/. "
        "Run Step 4 model training and `ensemble/train.py --evaluate-test` first."
    )


def load_healthy_reference_raw(phase: str | None = None) -> dict[str, float]:
    """
    Compute median raw clinical inputs among No-CVD training patients ONLY
    (zero test-set leakage) to serve as a clean physiological reference baseline.
    """
    p = ACTIVE_PHASE if phase is None else str(phase).strip()
    if not CLEAN_PATIENTS_PARQUET.exists():
        raise FileNotFoundError(f"Missing clean patient table: {CLEAN_PATIENTS_PARQUET}")

    clean_df = pd.read_parquet(CLEAN_PATIENTS_PARQUET)
    split = get_stratified_splits(clean_df)
    healthy_train = split.train_df.loc[split.train_df[TARGET_COL] == 0]
    raw_cols = [c for c in clean_df.columns if c not in (PATIENT_ID_COL, AGE_GROUP_COL, TARGET_COL)]

    ref: dict[str, float] = {}
    for col in raw_cols:
        med = float(np.median(healthy_train[col].to_numpy(dtype=float)))
        if p == "1" and col in ("age_years", "height", "weight", "ap_hi", "ap_lo"):
            ref[col] = round(med, 1)
        elif p == "2" and col == "bmi":
            ref[col] = round(med, 1)
        else:
            ref[col] = float(int(round(med)))
    return ref


def raw_records_to_features(records: list[dict[str, Any]], phase: str | None = None) -> pd.DataFrame:
    """Convert raw clinical dicts into engineered model features identically to training."""
    p = ACTIVE_PHASE if phase is None else str(phase).strip()
    rows: list[dict[str, Any]] = []
    for idx, r in enumerate(records, start=1):
        row = dict(r)
        row.setdefault(PATIENT_ID_COL, f"SCR-{idx:04d}")
        row.setdefault(TARGET_COL, 0)
        if p == "1":
            row[AGE_GROUP_COL] = age_to_group_phase1(float(row["age_years"]))
        else:
            row[AGE_GROUP_COL] = bracket_to_group_phase2(float(row["age_bracket"]))
        rows.append(row)

    raw_df = pd.DataFrame(rows)
    bf_mod = _import_build_features()
    feat_df, _ = bf_mod.build_feature_frame(raw_df, phase=p)
    return feat_df


def classify_risk_tier(prob: float, screen_thr: float) -> str:
    """Map calibrated probability into an interpretable 4-level screening tier."""
    high_cut = max(0.60, min(0.85, screen_thr + 0.25))
    borderline_cut = screen_thr * 0.65
    if prob < borderline_cut:
        return "Low Risk"
    if prob < screen_thr:
        return "Borderline Risk"
    if prob < high_cut:
        return "Elevated Risk (Refer)"
    return "High Risk (Priority)"


def explain_patient_drivers(
    artifact: dict[str, Any],
    raw_patient: dict[str, Any],
    healthy_ref: dict[str, float],
    phase: str | None = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """
    Compute holistic per-patient risk drivers by replacing one raw clinical input
    at a time with the healthy training-cohort reference median and recomputing
    all derived physiological indices & interaction features together.
    """
    p = ACTIVE_PHASE if phase is None else str(phase).strip()
    base_feat = raw_records_to_features([raw_patient], phase=p)
    base_prob = float(predict_calibrated_from_artifact(artifact, base_feat)[0])

    # Group coupled blood-pressure check safely so ap_hi > ap_lo always holds
    raw_keys = [k for k in healthy_ref if k in raw_patient and k != SEX_COL]
    perturbed_records: list[dict[str, Any]] = []
    tested_keys: list[str] = []

    for key in raw_keys:
        if float(raw_patient[key]) == float(healthy_ref[key]):
            continue
        cand = dict(raw_patient)
        cand[key] = healthy_ref[key]
        if p == "1":
            # Keep ap_hi > ap_lo valid during single-variable perturbation
            if key == "ap_hi" and float(cand["ap_hi"]) <= float(cand["ap_lo"]):
                cand["ap_lo"] = min(float(healthy_ref["ap_lo"]), float(cand["ap_hi"]) - 15.0)
            elif key == "ap_lo" and float(cand["ap_hi"]) <= float(cand["ap_lo"]):
                cand["ap_hi"] = max(float(healthy_ref["ap_hi"]), float(cand["ap_lo"]) + 15.0)
        perturbed_records.append(cand)
        tested_keys.append(key)

    if not perturbed_records:
        return []

    pert_feat = raw_records_to_features(perturbed_records, phase=p)
    pert_probs = predict_calibrated_from_artifact(artifact, pert_feat)

    impacts: list[dict[str, Any]] = []
    for key, p_alt in zip(tested_keys, pert_probs):
        # Positive delta_pp means the patient's current value INCREASES CVD risk vs healthy median
        delta_pp = (base_prob - float(p_alt)) * 100.0
        impacts.append(
            {
                "raw_feature": key,
                "label": pretty_feature_name(key),
                "patient_value": raw_patient[key],
                "healthy_reference": healthy_ref[key],
                "delta_risk_pp": round(delta_pp, 2),
            }
        )

    impacts.sort(key=lambda d: abs(float(d["delta_risk_pp"])), reverse=True)
    return impacts[:top_k]


def get_demo_profiles(phase: str | None = None) -> list[dict[str, Any]]:
    """Return 3 realistic clinical screening archetypes for Phase 1 or Phase 2."""
    p = ACTIVE_PHASE if phase is None else str(phase).strip()
    if p == "1":
        return [
            {
                PATIENT_ID_COL: "DEMO-LOW",
                "profile_label": "Active Normotensive Adult (42y Female)",
                "age_years": 42.0,
                SEX_COL: 0,
                "height": 166.0,
                "weight": 61.0,
                "ap_hi": 114.0,
                "ap_lo": 74.0,
                "cholesterol": 1,
                "gluc": 1,
                "smoke": 0,
                "alco": 0,
                "active": 1,
            },
            {
                PATIENT_ID_COL: "DEMO-MOD",
                "profile_label": "Stage-1 Hypertensive Overweight Adult (53y Male)",
                "age_years": 53.0,
                SEX_COL: 1,
                "height": 176.0,
                "weight": 86.0,
                "ap_hi": 134.0,
                "ap_lo": 86.0,
                "cholesterol": 2,
                "gluc": 1,
                "smoke": 0,
                "alco": 0,
                "active": 1,
            },
            {
                PATIENT_ID_COL: "DEMO-HIGH",
                "profile_label": "Stage-2 Hypertensive Smoker with Dyslipidemia (60y Male)",
                "age_years": 60.0,
                SEX_COL: 1,
                "height": 174.0,
                "weight": 97.0,
                "ap_hi": 162.0,
                "ap_lo": 98.0,
                "cholesterol": 3,
                "gluc": 2,
                "smoke": 1,
                "alco": 1,
                "active": 0,
            },
        ]

    return [
        {
            PATIENT_ID_COL: "DEMO-LOW",
            "profile_label": "Active Healthy Adult (Age 35-39, Female)",
            "high_bp": 0,
            "high_chol": 0,
            "chol_check": 1,
            "bmi": 22.5,
            "smoker": 0,
            "stroke": 0,
            "diabetes_status": 0,
            "phys_activity": 1,
            "fruits": 1,
            "veggies": 1,
            "hvy_alcohol_consump": 0,
            "any_healthcare": 1,
            "no_doc_bc_cost": 0,
            "gen_hlth": 1,
            "ment_hlth": 0,
            "phys_hlth": 0,
            "diff_walk": 0,
            SEX_COL: 0,
            "age_bracket": 4,
            "education": 6,
            "income": 7,
        },
        {
            PATIENT_ID_COL: "DEMO-MOD",
            "profile_label": "Midlife Hypertensive Adult (Age 55-59, Male)",
            "high_bp": 1,
            "high_chol": 1,
            "chol_check": 1,
            "bmi": 29.0,
            "smoker": 0,
            "stroke": 0,
            "diabetes_status": 0,
            "phys_activity": 1,
            "fruits": 1,
            "veggies": 1,
            "hvy_alcohol_consump": 0,
            "any_healthcare": 1,
            "no_doc_bc_cost": 0,
            "gen_hlth": 3,
            "ment_hlth": 2,
            "phys_hlth": 3,
            "diff_walk": 0,
            SEX_COL: 1,
            "age_bracket": 8,
            "education": 5,
            "income": 6,
        },
        {
            PATIENT_ID_COL: "DEMO-HIGH",
            "profile_label": "Older Multi-Morbidity Smoker (Age 70-74, Male)",
            "high_bp": 1,
            "high_chol": 1,
            "chol_check": 1,
            "bmi": 34.5,
            "smoker": 1,
            "stroke": 0,
            "diabetes_status": 1,
            "phys_activity": 0,
            "fruits": 0,
            "veggies": 0,
            "hvy_alcohol_consump": 0,
            "any_healthcare": 1,
            "no_doc_bc_cost": 0,
            "gen_hlth": 4,
            "ment_hlth": 4,
            "phys_hlth": 14,
            "diff_walk": 1,
            SEX_COL: 1,
            "age_bracket": 11,
            "education": 4,
            "income": 4,
        },
    ]


__all__ = [
    "age_to_group_phase1",
    "bracket_to_group_phase2",
    "classify_risk_tier",
    "explain_patient_drivers",
    "get_demo_profiles",
    "load_active_split",
    "load_champion_or_best",
    "load_healthy_reference_raw",
    "raw_records_to_features",
]

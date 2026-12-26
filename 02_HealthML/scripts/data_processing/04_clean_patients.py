# ==============================================================================
# FILE: scripts/data_processing/04_clean_patients.py
# PURPOSE: Phase-aware clinical cleaning & artifact remediation:
#          - Phase 1: Converts age days -> years, normalizes sex (0/1), removes
#                     physiologically impossible BP / inverted BP / height / weight
#                     errors, deduplicates exact clinical rows.
#          - Phase 2: Standardizes CDC indicators to snake_case, validates bounds,
#                     maps CDC age brackets -> age_group, deduplicates exact profiles.
# ==============================================================================

from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    AGE_GROUP_COL,
    PATIENT_ID_COL,
    PHASE1_PHYSIOLOGICAL_BOUNDS,
    PHASE2_ORDINAL_BOUNDS,
    PHASE_CONFIG,
    SEX_COL,
    TARGET_COL,
)
from scripts.utils.logging_setup import log_dataframe_summary, log_row_count_diff
from scripts.utils.terminal_ui import console, get_file_logger, make_progress, make_table, print_banner


def _import_load_data() -> Any:
    module_path = Path(__file__).resolve().parent / "02_load_data.py"
    spec = importlib.util.spec_from_file_location("health_load_data", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {module_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _age_years_to_group(age_years: float) -> str:
    if age_years < 45.0:
        return "<45"
    if age_years < 55.0:
        return "45-54"
    if age_years < 65.0:
        return "55-64"
    return "65+"


def _cdc_bracket_to_group(bracket: float) -> str:
    # CDC BRFSS 13-level Age: 1=18-24, 2=25-29, 3=30-34, 4=35-39, 5=40-44,
    # 6=45-49, 7=50-54, 8=55-59, 9=60-64, 10=65-69, 11=70-74, 12=75-79, 13=80+
    if bracket <= 5:
        return "<45"
    if bracket <= 7:
        return "45-54"
    if bracket <= 9:
        return "55-64"
    return "65+"


def clean_phase1(df_raw: pd.DataFrame, logger: Any | None = None) -> tuple[pd.DataFrame, list[tuple[str, int, int, str]]]:
    """Clean Phase 1 (70k Cardiovascular Clinical Exam) dataset."""
    steps: list[tuple[str, int, int, str]] = []
    df = df_raw.copy()
    if "id" in df.columns:
        df = df.drop(columns=["id"])

    # 1. Convert age (days -> years) if stored in days
    age_arr = df["age"].to_numpy(dtype=float)
    if float(np.nanmedian(age_arr)) > 150.0:
        df["age_years"] = np.round(age_arr / 365.25, 2)
    else:
        df["age_years"] = np.round(age_arr, 2)

    # 2. Normalize gender (1=Female, 2=Male) -> canonical sex (0=Female, 1=Male)
    df[SEX_COL] = (df["gender"].astype("int64") == 2).astype("int64")
    df[TARGET_COL] = df["cardio"].astype("int64")

    # 3. Drop rows with physiologically impossible blood pressure or inverted BP (ap_hi <= ap_lo)
    before = len(df)
    lo_hi, hi_hi = PHASE1_PHYSIOLOGICAL_BOUNDS["ap_hi"]
    lo_lo, hi_lo = PHASE1_PHYSIOLOGICAL_BOUNDS["ap_lo"]
    bp_valid = (
        df["ap_hi"].between(lo_hi, hi_hi)
        & df["ap_lo"].between(lo_lo, hi_lo)
        & (df["ap_hi"] > df["ap_lo"])
    )
    df = df.loc[bp_valid].copy()
    steps.append(("Filter impossible / inverted BP", before, len(df), f"ap_hi in [{lo_hi:.0f},{hi_hi:.0f}], ap_lo in [{lo_lo:.0f},{hi_lo:.0f}], ap_hi > ap_lo"))
    if logger is not None:
        log_row_count_diff(logger, before, len(df), "phase1_filter_bp_outliers")

    # 4. Drop physiologically impossible height / weight / age records
    before = len(df)
    lo_h, hi_h = PHASE1_PHYSIOLOGICAL_BOUNDS["height"]
    lo_w, hi_w = PHASE1_PHYSIOLOGICAL_BOUNDS["weight"]
    lo_a, hi_a = PHASE1_PHYSIOLOGICAL_BOUNDS["age_years"]
    anthro_valid = (
        df["height"].between(lo_h, hi_h)
        & df["weight"].between(lo_w, hi_w)
        & df["age_years"].between(lo_a, hi_a)
    )
    df = df.loc[anthro_valid].copy()
    steps.append(("Filter impossible height/weight/age", before, len(df), f"height [{lo_h:.0f},{hi_h:.0f}] cm, weight [{lo_w:.0f},{hi_w:.0f}] kg"))
    if logger is not None:
        log_row_count_diff(logger, before, len(df), "phase1_filter_anthro_outliers")

    # 5. Remove exact duplicate clinical profiles (prevents Train/Test leakage)
    before = len(df)
    clinical_cols = [
        "age_years",
        SEX_COL,
        "height",
        "weight",
        "ap_hi",
        "ap_lo",
        "cholesterol",
        "gluc",
        "smoke",
        "alco",
        "active",
        TARGET_COL,
    ]
    df = df.drop_duplicates(subset=clinical_cols, keep="first").reset_index(drop=True)
    steps.append(("Deduplicate exact exam records", before, len(df), "Prevents identical profiles leaking across splits"))
    if logger is not None:
        log_row_count_diff(logger, before, len(df), "phase1_deduplicate")

    # 6. Final canonical column types & metadata
    df[PATIENT_ID_COL] = [f"P1-{i:06d}" for i in range(1, len(df) + 1)]
    df[AGE_GROUP_COL] = [ _age_years_to_group(float(a)) for a in df["age_years"].to_numpy(dtype=float) ]
    for int_col in ("cholesterol", "gluc", "smoke", "alco", "active", SEX_COL, TARGET_COL):
        df[int_col] = df[int_col].astype("int64")
    for flt_col in ("age_years", "height", "weight", "ap_hi", "ap_lo"):
        df[flt_col] = df[flt_col].astype("float64")

    ordered = [
        PATIENT_ID_COL,
        "age_years",
        AGE_GROUP_COL,
        SEX_COL,
        "height",
        "weight",
        "ap_hi",
        "ap_lo",
        "cholesterol",
        "gluc",
        "smoke",
        "alco",
        "active",
        TARGET_COL,
    ]
    cleaned = df.loc[:, ordered].copy()
    if logger is not None:
        log_dataframe_summary(logger, cleaned, "cleaned_phase1")
    return cleaned, steps


def clean_phase2(df_raw: pd.DataFrame, logger: Any | None = None) -> tuple[pd.DataFrame, list[tuple[str, int, int, str]]]:
    """Clean Phase 2 (253k CDC BRFSS Health Indicators) dataset."""
    steps: list[tuple[str, int, int, str]] = []
    df = df_raw.copy()
    id_cols = [c for c in df.columns if c.lower() == "id"]
    if id_cols:
        df = df.drop(columns=id_cols)

    # 1. Drop any rows with null values in required columns
    before = len(df)
    df = df.dropna().copy()
    steps.append(("Drop incomplete survey rows", before, len(df), "Requires complete CDC indicator profile"))
    if logger is not None:
        log_row_count_diff(logger, before, len(df), "phase2_drop_nulls")

    # 2. Enforce valid ordinal / BMI bounds
    before = len(df)
    mask = pd.Series(True, index=df.index)
    for col, (lo, hi) in PHASE2_ORDINAL_BOUNDS.items():
        if col in df.columns:
            mask &= df[col].between(lo, hi)
    df = df.loc[mask].copy()
    steps.append(("Enforce CDC indicator bounds", before, len(df), "BMI [12,98], GenHlth [1,5], Ment/PhysHlth [0,30], Age [1,13]"))
    if logger is not None:
        log_row_count_diff(logger, before, len(df), "phase2_enforce_bounds")

    # 3. Standardize column names to clean snake_case
    rename_map: dict[str, str] = {
        "HighBP": "high_bp",
        "HighChol": "high_chol",
        "CholCheck": "chol_check",
        "BMI": "bmi",
        "Smoker": "smoker",
        "Stroke": "stroke",
        "HeartDiseaseorAttack": TARGET_COL,
        "PhysActivity": "phys_activity",
        "Fruits": "fruits",
        "Veggies": "veggies",
        "HvyAlcoholConsump": "hvy_alcohol_consump",
        "AnyHealthcare": "any_healthcare",
        "NoDocbcCost": "no_doc_bc_cost",
        "GenHlth": "gen_hlth",
        "MentHlth": "ment_hlth",
        "PhysHlth": "phys_hlth",
        "DiffWalk": "diff_walk",
        "Sex": SEX_COL,
        "Age": "age_bracket",
        "Education": "education",
        "Income": "income",
        "Diabetes_binary": "diabetes_status",
        "Diabetes_012": "diabetes_status",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    # 4. Deduplicate exact identical survey profiles (crucial in BRFSS to prevent Train/Test leakage)
    before = len(df)
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    steps.append(("Deduplicate exact survey profiles", before, len(df), "Prevents identical profiles leaking across Train/Test"))
    if logger is not None:
        log_row_count_diff(logger, before, len(df), "phase2_deduplicate")

    # 5. Assign deterministic IDs, human-readable age_group & clean dtypes
    df[PATIENT_ID_COL] = [f"P2-{i:06d}" for i in range(1, len(df) + 1)]
    df[AGE_GROUP_COL] = [
        _cdc_bracket_to_group(float(b)) for b in df["age_bracket"].to_numpy(dtype=float)
    ]

    for col in df.columns:
        if col in (PATIENT_ID_COL, AGE_GROUP_COL):
            continue
        if col == "bmi":
            df[col] = df[col].astype("float64")
        else:
            df[col] = df[col].astype("int64")

    feature_cols = [c for c in df.columns if c not in (PATIENT_ID_COL, AGE_GROUP_COL, TARGET_COL)]
    ordered = [PATIENT_ID_COL, AGE_GROUP_COL] + feature_cols + [TARGET_COL]
    cleaned = df.loc[:, ordered].copy()
    if logger is not None:
        log_dataframe_summary(logger, cleaned, "cleaned_phase2")
    return cleaned, steps


def clean_active_phase(df_raw: pd.DataFrame, logger: Any | None = None) -> tuple[pd.DataFrame, list[tuple[str, int, int, str]]]:
    if ACTIVE_PHASE == "1":
        return clean_phase1(df_raw, logger=logger)
    return clean_phase2(df_raw, logger=logger)


def main() -> None:
    logger = get_file_logger("04_clean_patients", f"04_clean_patients_phase{ACTIVE_PHASE}")
    t_start = time.perf_counter()

    print_banner(
        f"04_clean_patients: Clinical Cleaning & Deduplication ({PHASE_CONFIG['short_label']})",
        [
            "[cyan]Goal:[/cyan] Remediate impossible physiological artifacts, standardize schema, remove exact duplicates",
            "[cyan]Leakage Policy:[/cyan] Zero target/distribution fitting across rows: strictly row-level deterministic cleaning",
        ],
        border_style="bright_cyan",
    )

    load_mod = _import_load_data()
    with make_progress() as progress:
        task_id = progress.add_task(f"[cyan]Cleaning Phase {ACTIVE_PHASE} Cohort", total=2)
        df_raw = load_mod.load_raw_dataset(logger=logger)
        progress.advance(task_id)
        cleaned, steps = clean_active_phase(df_raw, logger=logger)
        progress.advance(task_id)

    elapsed = time.perf_counter() - t_start
    table = make_table(
        f"Phase {ACTIVE_PHASE} Cleaning Audit ({elapsed:.2f}s)",
        [
            ("Cleaning Step", "left", "bold cyan"),
            ("Before", "right", "dim"),
            ("After", "right", "bold green"),
            ("Dropped", "right", "yellow"),
            ("Notes", "left", "white"),
        ],
    )
    for name, before, after, note in steps:
        dropped = before - after
        pct = (dropped / before * 100.0) if before else 0.0
        table.add_row(name, f"{before:,}", f"{after:,}", f"{dropped:,} ({pct:.2f}%)", note)

    console.print()
    console.print(table)
    console.print(
        f"[dim]In-memory clean dataset ready ({len(cleaned):,} rows × {cleaned.shape[1]} cols). "
        "Run 05_build_patient_table.py to export parquet & CSV.[/dim]"
    )
    console.print(
        f"[dim]Full log -> {PROJECT_ROOT / 'logs' / f'04_clean_patients_phase{ACTIVE_PHASE}.log'}[/dim]"
    )


if __name__ == "__main__":
    main()

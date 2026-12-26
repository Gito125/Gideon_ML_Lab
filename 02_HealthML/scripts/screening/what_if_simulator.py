# ==============================================================================
# FILE: scripts/screening/what_if_simulator.py
# PURPOSE: Counterfactual "What-If" Modifiable Risk-Factor Simulator showing how
#          adjusting modifiable clinical & lifestyle inputs shifts model-estimated
#          cardiovascular risk while keeping immutable demographics fixed
# ==============================================================================

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    CLEAN_PATIENTS_PARQUET,
    CLINICAL_DISCLAIMER,
    PATIENT_ID_COL,
    PHASE_CONFIG,
    SEX_COL,
    SEX_LABELS,
    ensure_project_dirs,
    phase_log_stem,
    phase_report_path,
)
from scripts.models.common import predict_calibrated_from_artifact
from scripts.screening.common import (
    classify_risk_tier,
    explain_patient_drivers,
    get_demo_profiles,
    load_champion_or_best,
    load_healthy_reference_raw,
    raw_records_to_features,
)
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner

CAUSAL_CAVEAT = (
    "Observational counterfactual only: shows how the trained classifier responds to "
    "modified risk-factor profiles. Observational associations do not establish causal treatment effects."
)


def _resolve_baseline_patient(args: argparse.Namespace) -> dict[str, Any]:
    """Load baseline patient from --patient-id, custom CLI overrides, or default high-risk case."""
    if args.patient_id is not None:
        clean_df = pd.read_parquet(CLEAN_PATIENTS_PARQUET)
        match = clean_df.loc[clean_df[PATIENT_ID_COL] == args.patient_id]
        if match.empty:
            raise ValueError(f"patient_id '{args.patient_id}' not found in {CLEAN_PATIENTS_PARQUET.name}")
        rec = match.iloc[0].to_dict()
        sex_lbl = SEX_LABELS.get(int(rec[SEX_COL]), "Unknown")
        rec["profile_label"] = f"Cohort Patient {args.patient_id} ({sex_lbl})"
        return rec

    base = dict(get_demo_profiles()[-1])  # Default to multi-factor high-risk archetype
    overrides_applied = False
    if ACTIVE_PHASE == "1":
        for attr, col in (
            ("age", "age_years"),
            ("sex", SEX_COL),
            ("height", "height"),
            ("weight", "weight"),
            ("ap_hi", "ap_hi"),
            ("ap_lo", "ap_lo"),
            ("cholesterol", "cholesterol"),
            ("gluc", "gluc"),
            ("smoke", "smoke"),
            ("alco", "alco"),
            ("active", "active"),
        ):
            val = getattr(args, attr, None)
            if val is not None:
                base[col] = val
                overrides_applied = True
    else:
        for attr, col in (
            ("age_bracket", "age_bracket"),
            ("sex", SEX_COL),
            ("bmi", "bmi"),
            ("high_bp", "high_bp"),
            ("high_chol", "high_chol"),
            ("smoker", "smoker"),
            ("active", "phys_activity"),
        ):
            val = getattr(args, attr, None)
            if val is not None:
                base[col] = val
                overrides_applied = True

    if overrides_applied:
        base[PATIENT_ID_COL] = "WHATIF-CUSTOM"
        base["profile_label"] = "Custom What-If Baseline Profile"
    return base


def _build_scenarios(base: dict[str, Any]) -> list[tuple[str, str, dict[str, Any]]]:
    """Construct single-lever and combined modifiable counterfactual scenarios."""
    scenarios: list[tuple[str, str, dict[str, Any]]] = [
        ("0_baseline", "Baseline Profile (Current Measurements)", dict(base)),
    ]

    if ACTIVE_PHASE == "1":
        height_m = float(base["height"]) / 100.0
        target_weight = round(min(float(base["weight"]), 23.5 * (height_m ** 2)), 1)

        s_life = dict(base)
        s_life.update({"smoke": 0, "alco": 0, "active": 1})
        scenarios.append(("1_lifestyle", "Lifestyle: Non-Smoking, No Alcohol, Regular Activity", s_life))

        s_weight = dict(base)
        s_weight["weight"] = target_weight
        scenarios.append(("2_weight", f"Weight Target: Healthy BMI (Weight -> {target_weight:.1f} kg)", s_weight))

        s_metab = dict(base)
        s_metab.update({"cholesterol": 1, "gluc": 1})
        scenarios.append(("3_lipids_glucose", "Metabolic Target: Normal Cholesterol and Glucose Tiers", s_metab))

        s_bp = dict(base)
        s_bp.update({"ap_hi": min(float(base["ap_hi"]), 118.0), "ap_lo": min(float(base["ap_lo"]), 76.0)})
        scenarios.append(("4_blood_pressure", "Hemodynamic Target: Normotensive BP (118/76 mm Hg)", s_bp))

        s_all = dict(base)
        s_all.update(
            {
                "smoke": 0,
                "alco": 0,
                "active": 1,
                "weight": target_weight,
                "cholesterol": 1,
                "gluc": 1,
                "ap_hi": min(float(base["ap_hi"]), 118.0),
                "ap_lo": min(float(base["ap_lo"]), 76.0),
            }
        )
        scenarios.append(("5_combined_all", "Combined Modifiable Profile (All Targets Together)", s_all))
    else:
        target_bmi = round(min(float(base["bmi"]), 23.5), 1)

        s_life = dict(base)
        s_life.update({"smoker": 0, "hvy_alcohol_consump": 0, "phys_activity": 1, "fruits": 1, "veggies": 1})
        scenarios.append(("1_lifestyle", "Lifestyle: Non-Smoking, Active, Daily Fruit & Vegetables", s_life))

        s_bmi = dict(base)
        s_bmi["bmi"] = target_bmi
        scenarios.append(("2_bmi", f"Weight Target: Healthy BMI ({target_bmi:.1f} kg/m^2)", s_bmi))

        s_bp_chol = dict(base)
        s_bp_chol.update({"high_bp": 0, "high_chol": 0})
        scenarios.append(("3_bp_chol", "Cardiometabolic Target: Controlled BP and Cholesterol", s_bp_chol))

        s_all = dict(base)
        s_all.update(
            {
                "smoker": 0,
                "hvy_alcohol_consump": 0,
                "phys_activity": 1,
                "fruits": 1,
                "veggies": 1,
                "bmi": target_bmi,
                "high_bp": 0,
                "high_chol": 0,
            }
        )
        scenarios.append(("4_combined_all", "Combined Modifiable Profile (All Targets Together)", s_all))

    return scenarios


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Counterfactual What-If Modifiable Cardiovascular Risk Simulator."
    )
    parser.add_argument("--patient-id", type=str, default=None, help="Existing patient_id from clean cohort to simulate.")
    parser.add_argument("--age", type=float, default=None, help="Baseline age in years (Phase 1).")
    parser.add_argument("--sex", type=int, choices=[0, 1], default=None, help="Biological sex: 0=Female, 1=Male.")
    parser.add_argument("--height", type=float, default=None, help="Baseline height in cm (Phase 1).")
    parser.add_argument("--weight", type=float, default=None, help="Baseline weight in kg (Phase 1).")
    parser.add_argument("--ap-hi", type=float, default=None, help="Baseline systolic BP mm Hg (Phase 1).")
    parser.add_argument("--ap-lo", type=float, default=None, help="Baseline diastolic BP mm Hg (Phase 1).")
    parser.add_argument("--cholesterol", type=int, choices=[1, 2, 3], default=None, help="Baseline cholesterol tier 1..3 (Phase 1).")
    parser.add_argument("--gluc", type=int, choices=[1, 2, 3], default=None, help="Baseline glucose tier 1..3 (Phase 1).")
    parser.add_argument("--smoke", type=int, choices=[0, 1], default=None, help="Baseline smoking status 0/1 (Phase 1).")
    parser.add_argument("--alco", type=int, choices=[0, 1], default=None, help="Baseline alcohol status 0/1 (Phase 1).")
    parser.add_argument("--active", type=int, choices=[0, 1], default=None, help="Baseline physical activity 0/1.")
    parser.add_argument("--age-bracket", type=int, default=None, help="CDC age bracket 1..13 (Phase 2).")
    parser.add_argument("--bmi", type=float, default=None, help="Baseline BMI kg/m^2 (Phase 2).")
    parser.add_argument("--high-bp", type=int, choices=[0, 1], default=None, help="Baseline high BP 0/1 (Phase 2).")
    parser.add_argument("--high-chol", type=int, choices=[0, 1], default=None, help="Baseline high cholesterol 0/1 (Phase 2).")
    parser.add_argument("--smoker", type=int, choices=[0, 1], default=None, help="Baseline smoker flag 0/1 (Phase 2).")
    args = parser.parse_args()

    ensure_project_dirs()
    log_name = phase_log_stem("what_if_simulator")
    logger = get_file_logger("what_if_simulator", log_name)
    t0 = time.perf_counter()

    champion = load_champion_or_best()
    healthy_ref = load_healthy_reference_raw()
    screen_thr = float(champion["thresholds"]["screening_threshold"])

    base_patient = _resolve_baseline_patient(args)
    scenarios = _build_scenarios(base_patient)
    scenario_records = [rec for _, _, rec in scenarios]

    feat_df = raw_records_to_features(scenario_records)
    probs = predict_calibrated_from_artifact(champion, feat_df)
    base_prob = float(probs[0])
    top_drivers = explain_patient_drivers(champion, base_patient, healthy_ref, top_k=6)

    print_banner(
        f"what_if_simulator.py: Modifiable Risk Counterfactuals | {PHASE_CONFIG['short_label']}",
        [
            f"[cyan]Baseline Profile:[/cyan] {base_patient[PATIENT_ID_COL]} ({base_patient.get('profile_label', '')})",
            f"[cyan]Champion Model:[/cyan]   {champion['display_name']} (Screening Cutoff: {screen_thr * 100:.1f}%)",
            f"[yellow]Caveat:[/yellow] {CAUSAL_CAVEAT}",
        ],
        border_style="bright_cyan",
    )

    out_rows: list[dict[str, Any]] = []
    for (key, label, _), p_val in zip(scenarios, probs):
        p = float(p_val)
        abs_diff_pp = (p - base_prob) * 100.0
        rel_diff_pct = ((p - base_prob) / base_prob * 100.0) if base_prob > 1e-6 else 0.0
        out_rows.append(
            {
                "phase": ACTIVE_PHASE,
                "patient_id": str(base_patient[PATIENT_ID_COL]),
                "scenario_key": key,
                "scenario_label": label,
                "predicted_risk_pct": round(p * 100.0, 2),
                "abs_change_pp": round(abs_diff_pp, 2),
                "rel_change_pct": round(rel_diff_pct, 1),
                "screening_threshold_pct": round(screen_thr * 100.0, 2),
                "below_screening_cutoff": bool(p < screen_thr),
                "risk_tier": classify_risk_tier(p, screen_thr),
            }
        )

    out_csv = phase_report_path("what_if_simulation", ext="csv")
    out_json = phase_report_path("what_if_simulation", ext="json")
    pd.DataFrame(out_rows).to_csv(out_csv, index=False)

    payload = {
        "phase": ACTIVE_PHASE,
        "phase_label": PHASE_CONFIG["short_label"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": champion["display_name"],
        "screening_threshold_pct": round(screen_thr * 100.0, 2),
        "disclaimer": CLINICAL_DISCLAIMER,
        "causal_caveat": CAUSAL_CAVEAT,
        "baseline_patient": {k: (float(v) if isinstance(v, (int, float)) else str(v)) for k, v in base_patient.items()},
        "baseline_top_drivers": top_drivers,
        "scenarios": out_rows,
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Simulated %d counterfactual scenarios -> %s", len(out_rows), out_csv)

    elapsed = time.perf_counter() - t0
    table = make_table(
        f"Modifiable Risk-Factor Counterfactual Trajectory ({elapsed:.2f}s)",
        [
            ("Scenario", "left", "bold cyan"),
            ("Estimated Risk", "right", "bold white"),
            ("Abs Shift (pp)", "right", "green"),
            ("Relative Shift", "right", "green"),
            ("Risk Tier", "left", "yellow"),
            ("Clears Cutoff?", "center", "white"),
        ],
    )
    for idx, r in enumerate(out_rows):
        abs_s = "Baseline" if idx == 0 else f"{r['abs_change_pp']:+.2f} pp"
        rel_s = "-" if idx == 0 else f"{r['rel_change_pct']:+.1f}%"
        cleared = "[green]YES (Cleared)[/green]" if r["below_screening_cutoff"] else "[red]NO (Referred)[/red]"
        table.add_row(
            str(r["scenario_label"]),
            f"{r['predicted_risk_pct']:.1f}%",
            abs_s,
            rel_s,
            str(r["risk_tier"]),
            cleared,
        )

    console.print()
    console.print(table)
    console.print(f"[bold green]Saved simulation CSV  ->[/bold green] {out_csv.relative_to(PROJECT_ROOT)}")
    console.print(f"[bold green]Saved simulation JSON ->[/bold green] {out_json.relative_to(PROJECT_ROOT)}")
    console.print(f"[dim]{CLINICAL_DISCLAIMER}[/dim]")


if __name__ == "__main__":
    main()

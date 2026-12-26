# ==============================================================================
# FILE: scripts/screening/predict_patient_risk.py
# PURPOSE: CLI Cardiovascular Risk Screener & Batch CSV Predictor using the
#          Phase Champion model, calibrated probabilities, high-sensitivity
#          screening threshold, and per-patient risk-driver explanations
# ==============================================================================

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    CLINICAL_DISCLAIMER,
    PATIENT_ID_COL,
    PHASE_CONFIG,
    SEX_COL,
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


def _build_custom_single_record(args: argparse.Namespace, healthy_ref: dict[str, float]) -> dict[str, Any]:
    """Build a single patient record starting from healthy reference defaults overlaid with CLI flags."""
    rec: dict[str, Any] = dict(healthy_ref)
    rec[PATIENT_ID_COL] = "CLI-PATIENT"
    rec["profile_label"] = "Custom CLI Patient Profile"

    if ACTIVE_PHASE == "1":
        mapping = {
            "age_years": args.age,
            SEX_COL: args.sex,
            "height": args.height,
            "weight": args.weight,
            "ap_hi": args.ap_hi,
            "ap_lo": args.ap_lo,
            "cholesterol": args.cholesterol,
            "gluc": args.gluc,
            "smoke": args.smoke,
            "alco": args.alco,
            "active": args.active,
        }
    else:
        mapping = {
            "age_bracket": args.age_bracket,
            SEX_COL: args.sex,
            "bmi": args.bmi,
            "high_bp": args.high_bp,
            "high_chol": args.high_chol,
            "smoker": args.smoker,
            "diabetes_status": args.diabetes,
            "phys_activity": args.active,
            "gen_hlth": args.gen_hlth,
            "phys_hlth": args.phys_hlth,
            "diff_walk": args.diff_walk,
        }

    for k, val in mapping.items():
        if val is not None:
            rec[k] = val
    return rec


def _has_custom_cli_flags(args: argparse.Namespace) -> bool:
    flag_names = (
        "age",
        "sex",
        "height",
        "weight",
        "ap_hi",
        "ap_lo",
        "cholesterol",
        "gluc",
        "smoke",
        "alco",
        "active",
        "age_bracket",
        "bmi",
        "high_bp",
        "high_chol",
        "smoker",
        "diabetes",
        "gen_hlth",
        "phys_hlth",
        "diff_walk",
    )
    return any(getattr(args, name, None) is not None for name in flag_names)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CLI Cardiovascular Risk Screener and Batch CSV Predictor (educational research only)."
    )
    parser.add_argument("--input-csv", type=Path, default=None, help="Optional CSV of raw patient profiles to score.")
    parser.add_argument("--output-csv", type=Path, default=None, help="Destination CSV path for scored predictions.")

    # Phase 1 custom single-patient flags
    parser.add_argument("--age", type=float, default=None, help="Patient age in years (Phase 1).")
    parser.add_argument("--sex", type=int, choices=[0, 1], default=None, help="Biological sex code: 0=Female, 1=Male.")
    parser.add_argument("--height", type=float, default=None, help="Height in cm (Phase 1).")
    parser.add_argument("--weight", type=float, default=None, help="Weight in kg (Phase 1).")
    parser.add_argument("--ap-hi", type=float, default=None, help="Systolic blood pressure in mm Hg (Phase 1).")
    parser.add_argument("--ap-lo", type=float, default=None, help="Diastolic blood pressure in mm Hg (Phase 1).")
    parser.add_argument("--cholesterol", type=int, choices=[1, 2, 3], default=None, help="Cholesterol tier 1..3 (Phase 1).")
    parser.add_argument("--gluc", type=int, choices=[1, 2, 3], default=None, help="Glucose tier 1..3 (Phase 1).")
    parser.add_argument("--smoke", type=int, choices=[0, 1], default=None, help="Current smoking status 0/1 (Phase 1).")
    parser.add_argument("--alco", type=int, choices=[0, 1], default=None, help="Alcohol intake flag 0/1 (Phase 1).")
    parser.add_argument("--active", type=int, choices=[0, 1], default=None, help="Physical activity flag 0/1.")

    # Phase 2 custom single-patient flags
    parser.add_argument("--age-bracket", type=int, default=None, help="CDC 13-level age bracket 1..13 (Phase 2).")
    parser.add_argument("--bmi", type=float, default=None, help="Body Mass Index kg/m^2 (Phase 2).")
    parser.add_argument("--high-bp", type=int, choices=[0, 1], default=None, help="Diagnosed high BP 0/1 (Phase 2).")
    parser.add_argument("--high-chol", type=int, choices=[0, 1], default=None, help="Diagnosed high cholesterol 0/1 (Phase 2).")
    parser.add_argument("--smoker", type=int, choices=[0, 1], default=None, help="Ever smoked 100+ cigarettes 0/1 (Phase 2).")
    parser.add_argument("--diabetes", type=int, choices=[0, 1, 2], default=None, help="Diabetes status 0/1 (Phase 2).")
    parser.add_argument("--gen-hlth", type=int, choices=[1, 2, 3, 4, 5], default=None, help="Self-rated health 1..5 (Phase 2).")
    parser.add_argument("--phys-hlth", type=float, default=None, help="Physical unhealthy days 0..30 (Phase 2).")
    parser.add_argument("--diff-walk", type=int, choices=[0, 1], default=None, help="Difficulty walking 0/1 (Phase 2).")
    args = parser.parse_args()

    ensure_project_dirs()
    log_name = phase_log_stem("predict_patient_risk")
    logger = get_file_logger("predict_patient_risk", log_name)
    t0 = time.perf_counter()

    champion = load_champion_or_best()
    healthy_ref = load_healthy_reference_raw()
    screen_thr = float(champion["thresholds"]["screening_threshold"])

    print_banner(
        f"predict_patient_risk.py: Calibrated Patient Risk Screener | {PHASE_CONFIG['short_label']}",
        [
            f"[cyan]Active Model:[/cyan] {champion['display_name']} (Calibrator: {champion['calibrator'].method})",
            f"[cyan]Screening Cutoff:[/cyan] {screen_thr:.3f} (calibrated on Validation for >=90% Sensitivity)",
            f"[yellow]Notice:[/yellow] {CLINICAL_DISCLAIMER}",
        ],
        border_style="bright_cyan",
    )

    if args.input_csv is not None:
        if not args.input_csv.exists():
            raise FileNotFoundError(f"Input CSV not found: {args.input_csv}")
        in_df = pd.read_csv(args.input_csv)
        records: list[dict[str, Any]] = []
        for idx, row in enumerate(in_df.to_dict(orient="records"), start=1):
            merged: dict[str, Any] = dict(healthy_ref)
            merged.update({str(k): v for k, v in row.items() if pd.notna(v)})
            merged.setdefault(PATIENT_ID_COL, f"BATCH-{idx:05d}")
            merged.setdefault("profile_label", f"Batch Record {idx}")
            records.append(merged)
        mode_label = f"Batch CSV ({len(records):,} profiles)"
        out_csv = args.output_csv or phase_report_path("batch_patient_screening", ext="csv")
    elif _has_custom_cli_flags(args):
        records = [_build_custom_single_record(args, healthy_ref)]
        mode_label = "Custom CLI Patient Profile"
        out_csv = args.output_csv or phase_report_path("custom_patient_screening", ext="csv")
    else:
        records = get_demo_profiles()
        mode_label = "Built-In Clinical Archetype Showcase (3 Demo Profiles)"
        out_csv = args.output_csv or phase_report_path("sample_patient_screening", ext="csv")

    feat_df = raw_records_to_features(records)
    probs = predict_calibrated_from_artifact(champion, feat_df)

    scored_rows: list[dict[str, Any]] = []
    detailed_drivers: list[tuple[str, str, float, list[dict[str, Any]]]] = []

    for idx, (rec, prob_val) in enumerate(zip(records, probs)):
        prob = float(prob_val)
        refer = int(prob >= screen_thr)
        tier = classify_risk_tier(prob, screen_thr)

        drivers: list[dict[str, Any]] = []
        if len(records) <= 25:
            drivers = explain_patient_drivers(champion, rec, healthy_ref, top_k=5)
            detailed_drivers.append((str(rec[PATIENT_ID_COL]), str(rec.get("profile_label", "")), prob, drivers))

        top_driver_str = (
            f"{drivers[0]['label']} ({drivers[0]['delta_risk_pp']:+.1f} pp)"
            if drivers
            else "See feature profile"
        )
        out_row = dict(rec)
        out_row["predicted_cvd_risk_pct"] = round(prob * 100.0, 2)
        out_row["screening_threshold_pct"] = round(screen_thr * 100.0, 2)
        out_row["screening_referral_flag"] = refer
        out_row["risk_tier"] = tier
        out_row["primary_risk_driver"] = top_driver_str
        scored_rows.append(out_row)

    scored_df = pd.DataFrame(scored_rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    scored_df.to_csv(out_csv, index=False)
    logger.info("Mode=%s | scored=%d | exported=%s", mode_label, len(scored_df), out_csv)

    elapsed = time.perf_counter() - t0
    summary_table = make_table(
        f"{mode_label} ({elapsed:.2f}s)",
        [
            ("Patient ID", "left", "bold cyan"),
            ("Profile Summary", "left", "white"),
            ("Calibrated Risk", "right", "bold white"),
            ("Screen Cutoff", "right", "dim"),
            ("Risk Tier", "left", "yellow"),
            ("Primary Driver", "left", "white"),
        ],
    )
    for row in scored_rows[:15]:
        risk_pct = float(row["predicted_cvd_risk_pct"])
        risk_str = f"[bold red]{risk_pct:.1f}%[/bold red]" if row["screening_referral_flag"] else f"[green]{risk_pct:.1f}%[/green]"
        summary_table.add_row(
            str(row[PATIENT_ID_COL]),
            str(row.get("profile_label", ""))[:48],
            risk_str,
            f"{row['screening_threshold_pct']:.1f}%",
            str(row["risk_tier"]),
            str(row["primary_risk_driver"]),
        )

    console.print()
    console.print(summary_table)

    # Show detailed Top-5 factor attributions for single/demo runs (up to 5 patients)
    for pid, plabel, prob, drivers in detailed_drivers[:5]:
        if not drivers:
            continue
        drv_table = make_table(
            f"Top Contributing Factors for {pid}: {plabel} (Predicted Risk: {prob * 100:.1f}%)",
            [
                ("Clinical Factor", "left", "cyan"),
                ("Patient Value", "right", "bold white"),
                ("Healthy Reference", "right", "dim"),
                ("Marginal Risk Shift", "right", "yellow"),
            ],
        )
        for d in drivers:
            delta = float(d["delta_risk_pp"])
            shift_str = f"[red]{delta:+.2f} pp (raises risk)[/red]" if delta > 0 else f"[green]{delta:+.2f} pp (protective)[/green]"
            drv_table.add_row(
                str(d["label"]),
                str(d["patient_value"]),
                str(d["healthy_reference"]),
                shift_str,
            )
        console.print(drv_table)

    console.print(f"[bold green]Saved screening results ->[/bold green] {out_csv.relative_to(PROJECT_ROOT)}")
    console.print(f"[dim]{CLINICAL_DISCLAIMER}[/dim]")


if __name__ == "__main__":
    main()

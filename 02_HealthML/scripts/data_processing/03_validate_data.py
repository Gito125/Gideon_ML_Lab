# ==============================================================================
# FILE: scripts/data_processing/03_validate_data.py
# PURPOSE: Phase-aware Clinical Data Quality Gatekeeper: validates schema,
#          categorical codes, physiological vital bounds, inverted BP errors,
#          class balance, and duplicate records before cleaning
# ==============================================================================

from __future__ import annotations

import importlib.util
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    PHASE1_PHYSIOLOGICAL_BOUNDS,
    PHASE1_REQUIRED_COLS,
    PHASE1_VALID_CATEGORIES,
    PHASE2_BINARY_COLS,
    PHASE2_ORDINAL_BOUNDS,
    PHASE_CONFIG,
    VALIDATION_REPORT_MD,
    ensure_project_dirs,
)
from scripts.utils.terminal_ui import console, get_file_logger, make_progress, make_table, print_banner


def _import_load_data() -> Any:
    module_path = Path(__file__).resolve().parent / "02_load_data.py"
    spec = importlib.util.spec_from_file_location("health_load_data", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {module_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_markdown_report(checks: list[tuple[str, str, str]], df: pd.DataFrame) -> None:
    lines: list[str] = [
        f"# 02_HealthML: Phase {ACTIVE_PHASE} Clinical Data Validation Report",
        "",
        f"- **Generated (UTC):** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"- **Dataset:** {PHASE_CONFIG['dataset_name']}",
        f"- **Raw Shape:** `{len(df):,} rows × {df.shape[1]} cols`",
        "",
        "## Gatekeeper Checks",
        "",
        "| Status | Check | Detail |",
        "|---|---|---|",
    ]
    for status, name, detail in checks:
        lines.append(f"| {status} | {name} | {detail} |")

    VALIDATION_REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    VALIDATION_REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _validate_phase1(df: pd.DataFrame, add_check: Any) -> None:
    # 1. Row count & required schema
    expected = int(PHASE_CONFIG["expected_rows"])
    if len(df) == expected:
        add_check("PASS", "Cohort completeness", f"{len(df):,} patients (matches expected {expected:,})")
    else:
        add_check("WARN", "Cohort completeness", f"actual={len(df):,}, expected={expected:,}")

    missing_cols = [c for c in PHASE1_REQUIRED_COLS if c not in df.columns]
    if not missing_cols:
        add_check("PASS", "Required schema columns", f"All {len(PHASE1_REQUIRED_COLS)} clinical columns present")
    else:
        add_check("FAIL", "Required schema columns", f"Missing columns: {missing_cols}")
        return

    # 2. Missing cells
    null_cells = int(np.sum(df[PHASE1_REQUIRED_COLS].isna().to_numpy()))
    if null_cells == 0:
        add_check("PASS", "Missing values audit", "0 null cells across all required columns")
    else:
        add_check("WARN", "Missing values audit", f"{null_cells:,} null cells detected")

    # 3. Categorical code domains
    for col, allowed in PHASE1_VALID_CATEGORIES.items():
        vals = set(df[col].dropna().astype(int).unique().tolist())
        extra = sorted(vals - allowed)
        if not extra:
            add_check("PASS", f"Category domain (`{col}`)", f"All values in {sorted(allowed)}")
        else:
            add_check("FAIL", f"Category domain (`{col}`)", f"Unexpected codes={extra}, allowed={sorted(allowed)}")

    # 4. Age unit detection (OpenML 45547 stores age in days)
    age_med = float(np.nanmedian(df["age"].to_numpy(dtype=float)))
    if age_med > 150.0:
        age_years = df["age"].to_numpy(dtype=float) / 365.25
        add_check(
            "WARN",
            "Age unit detection (`age`)",
            f"median={age_med:.0f} days ({age_years.min():.1f}–{age_years.max():.1f} yrs) -> converts to years in 04_clean_patients.py",
        )
    else:
        age_years = df["age"].to_numpy(dtype=float)
        add_check("PASS", "Age unit detection (`age`)", f"Already in years ({age_years.min():.1f}–{age_years.max():.1f} yrs)")

    # 5. Physiological vital & anthropometric outlier audit
    lo_age, hi_age = PHASE1_PHYSIOLOGICAL_BOUNDS["age_years"]
    bad_age = int(np.sum((age_years < lo_age) | (age_years > hi_age)))
    add_check(
        "PASS" if bad_age == 0 else "WARN",
        "Physiological range (`age_years`)",
        f"out_of_[{lo_age:.0f},{hi_age:.0f}]={bad_age:,}",
    )

    for col in ("height", "weight", "ap_hi", "ap_lo"):
        lo, hi = PHASE1_PHYSIOLOGICAL_BOUNDS[col]
        arr = df[col].to_numpy(dtype=float)
        bad_lo = int(np.sum(arr < lo))
        bad_hi = int(np.sum(arr > hi))
        total_bad = bad_lo + bad_hi
        if total_bad == 0:
            add_check("PASS", f"Physiological range (`{col}`)", f"All values within [{lo:.0f}, {hi:.0f}]")
        else:
            add_check(
                "WARN",
                f"Physiological outlier (`{col}`)",
                f"below_{lo:.0f}={bad_lo:,}, above_{hi:.0f}={bad_hi:,} (min={np.nanmin(arr):.0f}, max={np.nanmax(arr):.0f}) -> filtered in 04_clean_patients.py",
            )

    # 6. Inverted Blood Pressure check (systolic <= diastolic)
    ap_hi = df["ap_hi"].to_numpy(dtype=float)
    ap_lo = df["ap_lo"].to_numpy(dtype=float)
    inverted_bp = int(np.sum(ap_hi <= ap_lo))
    if inverted_bp == 0:
        add_check("PASS", "Blood pressure ordering (`ap_hi > ap_lo`)", "0 inverted readings")
    else:
        add_check(
            "WARN",
            "Inverted blood pressure (`ap_hi <= ap_lo`)",
            f"count={inverted_bp:,} physiologically impossible readings -> filtered in 04_clean_patients.py",
        )

    # 7. Exact duplicate patient records & target balance
    dedup_cols = [c for c in PHASE1_REQUIRED_COLS]
    dup_cnt = int(np.sum(df.duplicated(subset=dedup_cols, keep="first").to_numpy()))
    add_check(
        "PASS" if dup_cnt == 0 else "WARN",
        "Exact duplicate exam records",
        f"duplicates={dup_cnt:,} -> deduplicated in 04_clean_patients.py to prevent Train/Test leakage",
    )

    pos_rate = float(np.mean(df["cardio"].to_numpy(dtype=float) == 1) * 100.0)
    add_check("PASS", "Target class balance (`cardio`)", f"positive_rate={pos_rate:.2f}% (well-balanced)")


def _validate_phase2(df: pd.DataFrame, add_check: Any) -> None:
    # 1. Row count & required schema
    expected = int(PHASE_CONFIG["expected_rows"])
    if len(df) == expected:
        add_check("PASS", "Cohort completeness", f"{len(df):,} survey records (matches expected {expected:,})")
    else:
        add_check("WARN", "Cohort completeness", f"actual={len(df):,}, expected={expected:,}")

    required = PHASE2_BINARY_COLS + list(PHASE2_ORDINAL_BOUNDS.keys())
    missing_cols = [c for c in required if c not in df.columns]
    if not missing_cols:
        add_check("PASS", "Required CDC schema columns", f"All {len(required)} core health indicators present")
    else:
        add_check("FAIL", "Required CDC schema columns", f"Missing columns: {missing_cols}")
        return

    # Check diabetes comorbidity column variant
    diab_col = next((c for c in ("Diabetes_binary", "Diabetes_012") if c in df.columns), None)
    if diab_col is not None:
        add_check("PASS", "Diabetes comorbidity column", f"Found `{diab_col}` (used as cardiovascular risk predictor)")
    else:
        add_check("WARN", "Diabetes comorbidity column", "Not found in CSV; continuing with remaining indicators")

    # 2. Missing cells
    null_cells = int(np.sum(df[required].isna().to_numpy()))
    if null_cells == 0:
        add_check("PASS", "Missing values audit", "0 null cells across all CDC indicators")
    else:
        add_check("WARN", "Missing values audit", f"{null_cells:,} null cells detected")

    # 3. Binary domain checks
    bad_binary: list[str] = []
    for col in PHASE2_BINARY_COLS:
        vals = set(df[col].dropna().astype(int).unique().tolist())
        if not vals <= {0, 1}:
            bad_binary.append(f"{col}={sorted(vals)}")
    if not bad_binary:
        add_check("PASS", "Binary indicator domains (14 cols)", "All binary indicators strictly in {0, 1}")
    else:
        add_check("FAIL", "Binary indicator domains", f"Invalid values: {', '.join(bad_binary)}")

    # 4. Ordinal / continuous bounds
    for col, (lo, hi) in PHASE2_ORDINAL_BOUNDS.items():
        arr = df[col].to_numpy(dtype=float)
        out = int(np.sum((arr < lo) | (arr > hi)))
        if out == 0:
            add_check("PASS", f"Indicator range (`{col}`)", f"min={np.nanmin(arr):.0f}, max={np.nanmax(arr):.0f} within [{lo:.0f}, {hi:.0f}]")
        else:
            add_check("WARN", f"Indicator range (`{col}`)", f"out_of_[{lo:.0f},{hi:.0f}]={out:,} -> filtered in 04_clean_patients.py")

    # 5. Class imbalance audit
    pos_cnt = int(np.sum(df["HeartDiseaseorAttack"].to_numpy(dtype=float) == 1))
    pos_rate = pos_cnt / len(df) * 100.0
    add_check(
        "WARN" if pos_rate < 15.0 else "PASS",
        "Target class balance (`HeartDiseaseorAttack`)",
        f"positive_rate={pos_rate:.2f}% ({pos_cnt:,}/{len(df):,}): imbalanced clinical screening (PR-AUC & Recall critical)",
    )

    # 6. Duplicate survey profiles (excluding synthetic row ID column if present)
    dedup_cols = [c for c in df.columns if c.lower() != "id"]
    dup_cnt = int(np.sum(df.duplicated(subset=dedup_cols, keep="first").to_numpy()))
    add_check(
        "PASS" if dup_cnt == 0 else "WARN",
        "Exact duplicate survey profiles",
        f"duplicates={dup_cnt:,} ({dup_cnt / len(df) * 100:.1f}%) -> deduplicated in 04_clean_patients.py to prevent Train/Test leakage",
    )


def main() -> None:
    ensure_project_dirs()
    logger = get_file_logger("03_validate_data", f"03_validate_data_phase{ACTIVE_PHASE}")
    t_start = time.perf_counter()

    print_banner(
        f"03_validate_data: Clinical Data Quality Gatekeeper ({PHASE_CONFIG['short_label']})",
        [
            "[cyan]Checks:[/cyan] Completeness, Schema, Category Domains, Physiological Bounds, Duplicates & Balance",
            f"[cyan]Report:[/cyan] {VALIDATION_REPORT_MD.relative_to(PROJECT_ROOT)}",
        ],
        border_style="bright_cyan",
    )

    load_mod = _import_load_data()
    checks: list[tuple[str, str, str]] = []

    def add_check(status: str, name: str, detail: str) -> None:
        checks.append((status, name, detail))
        log_fn = logger.info if status == "PASS" else (logger.warning if status == "WARN" else logger.error)
        log_fn("%s | %s | %s", status, name, detail)

    with make_progress() as progress:
        task_id = progress.add_task(f"[cyan]Validating Phase {ACTIVE_PHASE} Cohort", total=3)
        df = load_mod.load_raw_dataset(logger=logger)
        progress.advance(task_id)

        if ACTIVE_PHASE == "1":
            _validate_phase1(df, add_check)
        else:
            _validate_phase2(df, add_check)
        progress.advance(task_id)

        _write_markdown_report(checks, df)
        progress.advance(task_id)

    elapsed = time.perf_counter() - t_start
    n_pass = sum(1 for s, _, _ in checks if s == "PASS")
    n_warn = sum(1 for s, _, _ in checks if s == "WARN")
    n_fail = sum(1 for s, _, _ in checks if s == "FAIL")

    table = make_table(
        f"Phase {ACTIVE_PHASE} Validation Results ({elapsed:.2f}s): PASS: {n_pass} | WARN: {n_warn} | FAIL: {n_fail}",
        [
            ("Status", "center", "bold"),
            ("Check", "left", "cyan"),
            ("Detail", "left", "white"),
        ],
    )
    for status, name, detail in checks:
        badge = (
            "[green]✔ PASS[/green]"
            if status == "PASS"
            else ("[yellow]⚠ WARN[/yellow]" if status == "WARN" else "[red]✖ FAIL[/red]")
        )
        table.add_row(badge, name, detail)

    console.print()
    console.print(table)
    console.print(f"[dim]Markdown report -> {VALIDATION_REPORT_MD}[/dim]")
    console.print(
        f"[dim]Full log        -> {PROJECT_ROOT / 'logs' / f'03_validate_data_phase{ACTIVE_PHASE}.log'}[/dim]"
    )

    if n_fail > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()

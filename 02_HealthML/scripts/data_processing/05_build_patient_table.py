# ==============================================================================
# FILE: scripts/data_processing/05_build_patient_table.py
# PURPOSE: Build, assert integrity, and export the phase-scoped canonical
#          patient table (data/processed/patients_clean_phase{1|2}.parquet/.csv)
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
    CLEAN_PATIENTS_CSV,
    CLEAN_PATIENTS_PARQUET,
    PATIENT_ID_COL,
    PHASE_CONFIG,
    SEX_COL,
    TARGET_COL,
    ensure_project_dirs,
)
from scripts.utils.logging_setup import log_dataframe_summary
from scripts.utils.terminal_ui import console, get_file_logger, make_progress, make_table, print_banner


def _import_sibling(filename: str, module_name: str) -> Any:
    module_path = Path(__file__).resolve().parent / filename
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {module_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run_export_assertions(df: pd.DataFrame) -> list[tuple[str, str]]:
    """Run non-negotiable integrity assertions before exporting processed files."""
    checks: list[tuple[str, str]] = []

    assert df[PATIENT_ID_COL].is_unique, "Duplicate patient_id detected!"
    checks.append(("Unique patient_id", f"{len(df):,} unique IDs"))

    total_nulls = int(np.sum(df.isna().to_numpy()))
    assert total_nulls == 0, f"Unexpected nulls in exported clean table: {total_nulls}"
    checks.append(("Zero null cells", "0 nulls across all columns"))

    target_vals = set(df[TARGET_COL].unique().tolist())
    assert target_vals == {0, 1}, f"Target must contain binary {{0, 1}}, found {target_vals}"
    pos_cnt = int(np.sum(df[TARGET_COL].to_numpy() == 1))
    pos_rate = pos_cnt / len(df) * 100.0
    checks.append(("Binary target (`heart_disease`)", f"{pos_cnt:,} positive ({pos_rate:.2f}%)"))

    sex_vals = set(df[SEX_COL].unique().tolist())
    assert sex_vals <= {0, 1}, f"Canonical sex must be {{0, 1}}, found {sex_vals}"
    checks.append(("Canonical subgroup keys (`sex`, `age_group`)", f"{df[AGE_GROUP_COL].nunique()} age brackets, binary sex"))

    if ACTIVE_PHASE == "1":
        bad_bp = int(np.sum(df["ap_hi"].to_numpy() <= df["ap_lo"].to_numpy()))
        assert bad_bp == 0, f"Inverted BP still present: {bad_bp}"
        checks.append(("BP ordering (`ap_hi > ap_lo`)", "0 inverted blood pressure readings"))

    feature_cols = [c for c in df.columns if c not in (PATIENT_ID_COL, AGE_GROUP_COL)]
    dups = int(np.sum(df.duplicated(subset=feature_cols).to_numpy()))
    assert dups == 0, f"Exact duplicate profiles still present: {dups}"
    checks.append(("Zero exact duplicate records", "0 duplicates"))

    return checks


def main() -> None:
    ensure_project_dirs()
    logger = get_file_logger("05_build_patient_table", f"05_build_patient_table_phase{ACTIVE_PHASE}")
    t_start = time.perf_counter()

    print_banner(
        f"05_build_patient_table — Unified Patient Table Builder ({PHASE_CONFIG['short_label']})",
        [
            f"[cyan]Dataset:[/cyan] {PHASE_CONFIG['dataset_name']}",
            f"[cyan]Output:[/cyan] {CLEAN_PATIENTS_PARQUET.relative_to(PROJECT_ROOT)} & .csv",
        ],
        border_style="bright_cyan",
    )

    load_mod = _import_sibling("02_load_data.py", "health_load_data")
    clean_mod = _import_sibling("04_clean_patients.py", "health_clean_patients")

    with make_progress() as progress:
        task_id = progress.add_task(f"[cyan]Building Phase {ACTIVE_PHASE} Clean Table", total=4)

        df_raw = load_mod.load_raw_dataset(logger=logger)
        progress.advance(task_id)

        cleaned, _ = clean_mod.clean_active_phase(df_raw, logger=logger)
        progress.advance(task_id)

        checks = _run_export_assertions(cleaned)
        log_dataframe_summary(logger, cleaned, f"patients_clean_phase{ACTIVE_PHASE}")
        progress.advance(task_id)

        cleaned.to_parquet(CLEAN_PATIENTS_PARQUET, index=False)
        cleaned.to_csv(CLEAN_PATIENTS_CSV, index=False)
        logger.info("Exported parquet=%s | csv=%s", CLEAN_PATIENTS_PARQUET, CLEAN_PATIENTS_CSV)
        progress.advance(task_id)

    elapsed = time.perf_counter() - t_start
    table = make_table(
        f"Phase {ACTIVE_PHASE} Clean Table Build Summary ({elapsed:.2f}s)",
        [
            ("Integrity Check", "left", "cyan"),
            ("Result", "left", "white"),
            ("Status", "center", "green"),
        ],
    )
    for name, detail in checks:
        table.add_row(name, detail, "[green]✔ OK[/green]")

    console.print()
    console.print(table)
    pos_rate = float(np.mean(cleaned[TARGET_COL].to_numpy(dtype=float) == 1) * 100.0)
    console.print(
        f"[bold green]✔ Exported:[/bold green] {CLEAN_PATIENTS_PARQUET} "
        f"({len(cleaned):,} rows × {cleaned.shape[1]} cols | positive rate={pos_rate:.2f}%)"
    )
    console.print(f"[dim]CSV copy -> {CLEAN_PATIENTS_CSV}[/dim]")
    console.print(
        f"[dim]Full log -> {PROJECT_ROOT / 'logs' / f'05_build_patient_table_phase{ACTIVE_PHASE}.log'}[/dim]"
    )


if __name__ == "__main__":
    main()

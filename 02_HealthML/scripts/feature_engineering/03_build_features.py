# ==============================================================================
# FILE: scripts/feature_engineering/03_build_features.py
# PURPOSE: Assemble phase-scoped feature table (patients_features_phase{1|2})
#          with automated data-leakage audit and feature-schema manifest export
# ==============================================================================

from __future__ import annotations

import importlib.util
import json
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
    AGE_GROUP_COL,
    CLEAN_PATIENTS_PARQUET,
    FEATURES_CSV,
    FEATURES_PARQUET,
    PATIENT_ID_COL,
    PHASE_CONFIG,
    TARGET_COL,
    ensure_project_dirs,
    phase_log_stem,
    phase_report_path,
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


def build_feature_frame(df_clean: pd.DataFrame, phase: str | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Apply all leak-free feature engineering modules and return (df_features, feature_cols)."""
    idx_mod = _import_sibling("01_clinical_indices.py", "health_clinical_indices")
    int_mod = _import_sibling("02_interactions.py", "health_clinical_interactions")

    df_feat = idx_mod.add_clinical_indices(df_clean, phase=phase)
    df_feat = int_mod.add_clinical_interactions(df_feat, phase=phase)

    metadata_cols = [PATIENT_ID_COL, AGE_GROUP_COL]
    feature_cols = [c for c in df_feat.columns if c not in (*metadata_cols, TARGET_COL)]
    ordered = metadata_cols + feature_cols + [TARGET_COL]
    df_feat = df_feat.loc[:, ordered].copy()
    return df_feat, feature_cols


def _run_leakage_audit(
    df_clean: pd.DataFrame,
    df_feat: pd.DataFrame,
    feature_cols: list[str],
) -> list[tuple[str, str, str]]:
    """Run 5 automated checks guarding against target leakage, NaNs, infs, and dead features."""
    checks: list[tuple[str, str, str]] = []

    # 1. Row-count preservation
    if len(df_feat) == len(df_clean):
        checks.append(("PASS", "Row-count preservation", f"{len(df_feat):,} rows preserved identically"))
    else:
        checks.append(("FAIL", "Row-count preservation", f"clean={len(df_clean):,}, feat={len(df_feat):,}"))

    # 2. Target integrity
    same_target = bool(np.array_equal(df_clean[TARGET_COL].to_numpy(), df_feat[TARGET_COL].to_numpy()))
    checks.append((
        "PASS" if same_target else "FAIL",
        "Target column integrity",
        "Binary `heart_disease` bit-for-bit identical to clean table" if same_target else "Target mismatch!",
    ))

    # 3. Leakage name, stray row-ID & near-perfect correlation guard
    forbidden_exact = {
        "id",
        "patient_id",
        "index",
        "unnamed: 0",
        "target",
        "cardio",
        "heart_disease",
        "heartdiseaseorattack",
        "label",
        "num",
    }
    suspect_names = [c for c in feature_cols if c.strip().lower() in forbidden_exact]
    y = df_feat[TARGET_COL].to_numpy(dtype=float)
    max_corr = 0.0
    max_corr_col = ""
    for col in feature_cols:
        x = df_feat[col].to_numpy(dtype=float)
        if np.std(x) > 0:
            r = abs(float(np.corrcoef(x, y)[0, 1]))
            if r > max_corr:
                max_corr = r
                max_corr_col = col
    if not suspect_names and max_corr < 0.95:
        checks.append((
            "PASS",
            "Target-leakage correlation guard",
            f"0 forbidden names; max |r|={max_corr:.3f} (`{max_corr_col}` < 0.95)",
        ))
    else:
        checks.append((
            "FAIL",
            "Target-leakage correlation guard",
            f"suspect_names={suspect_names}, max |r|={max_corr:.3f} (`{max_corr_col}`)",
        ))

    # 4. NaN / Inf check across all model features
    feat_matrix = df_feat[feature_cols].to_numpy(dtype=float)
    n_nan = int(np.sum(np.isnan(feat_matrix)))
    n_inf = int(np.sum(np.isinf(feat_matrix)))
    checks.append((
        "PASS" if (n_nan == 0 and n_inf == 0) else "FAIL",
        "Finite feature matrix (no NaN / Inf)",
        f"nan={n_nan}, inf={n_inf} across {len(feature_cols)} features",
    ))

    # 5. Zero-variance feature check
    zero_var = [c for c in feature_cols if float(np.std(df_feat[c].to_numpy(dtype=float))) == 0.0]
    checks.append((
        "PASS" if not zero_var else "FAIL",
        "Non-degenerate variance check",
        f"All {len(feature_cols)} features have positive variance" if not zero_var else f"Zero-variance: {zero_var}",
    ))

    return checks


def main() -> None:
    ensure_project_dirs()
    log_name = phase_log_stem("03_build_features")
    logger = get_file_logger("03_build_features", log_name)
    t_start = time.perf_counter()

    print_banner(
        f"03_build_features: Clinical Feature Table & Leakage Audit ({PHASE_CONFIG['short_label']})",
        [
            f"[cyan]Input:[/cyan]  {CLEAN_PATIENTS_PARQUET.relative_to(PROJECT_ROOT)}",
            f"[cyan]Output:[/cyan] {FEATURES_PARQUET.relative_to(PROJECT_ROOT)} & .csv",
        ],
        border_style="bright_cyan",
    )

    if not CLEAN_PATIENTS_PARQUET.exists():
        raise FileNotFoundError(
            f"Missing cleaned dataset: {CLEAN_PATIENTS_PARQUET}. "
            "Run scripts/data_processing/01..05 first."
        )

    with make_progress() as progress:
        task_id = progress.add_task(f"[cyan]Building Phase {ACTIVE_PHASE} Features", total=4)

        df_clean = pd.read_parquet(CLEAN_PATIENTS_PARQUET)
        progress.advance(task_id)

        df_feat, feature_cols = build_feature_frame(df_clean, phase=ACTIVE_PHASE)
        progress.advance(task_id)

        checks = _run_leakage_audit(df_clean, df_feat, feature_cols)
        log_dataframe_summary(logger, df_feat, f"patients_features_phase{ACTIVE_PHASE}")
        progress.advance(task_id)

        df_feat.to_parquet(FEATURES_PARQUET, index=False)
        df_feat.to_csv(FEATURES_CSV, index=False)

        schema_path = phase_report_path("feature_schema", ext="json")
        binary_features = [
            c for c in feature_cols if set(df_feat[c].unique().tolist()) <= {0, 1}
        ]
        numeric_features = [c for c in feature_cols if c not in binary_features]
        schema = {
            "phase": ACTIVE_PHASE,
            "phase_name": PHASE_CONFIG["name"],
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "n_rows": len(df_feat),
            "n_features": len(feature_cols),
            "metadata_cols": [PATIENT_ID_COL, AGE_GROUP_COL],
            "target_col": TARGET_COL,
            "all_features": feature_cols,
            "numeric_or_ordinal_features": numeric_features,
            "binary_features": binary_features,
        }
        schema_path.write_text(json.dumps(schema, indent=2), encoding="utf-8")
        logger.info("Exported features=%s | schema=%s", FEATURES_PARQUET, schema_path)
        progress.advance(task_id)

    elapsed = time.perf_counter() - t_start
    table = make_table(
        f"Phase {ACTIVE_PHASE} Automated Leakage & Quality Audit ({elapsed:.2f}s)",
        [
            ("Status", "center", "bold"),
            ("Check", "left", "cyan"),
            ("Detail", "left", "white"),
        ],
    )
    n_fail = 0
    for status, name, detail in checks:
        if status == "FAIL":
            n_fail += 1
        badge = "[green]✔ PASS[/green]" if status == "PASS" else "[red]✖ FAIL[/red]"
        table.add_row(badge, name, detail)

    raw_feat_count = len([c for c in df_clean.columns if c not in (PATIENT_ID_COL, AGE_GROUP_COL, TARGET_COL)])
    added_count = len(feature_cols) - raw_feat_count

    console.print()
    console.print(table)
    console.print(
        f"[bold green]✔ Exported:[/bold green] {FEATURES_PARQUET} "
        f"({len(df_feat):,} rows × {len(feature_cols)} model features "
        f"[{raw_feat_count} raw + {added_count} engineered])"
    )
    console.print(f"[dim]Feature schema -> {schema_path}[/dim]")
    console.print(f"[dim]Full log       -> {PROJECT_ROOT / 'logs' / f'{log_name}.log'}[/dim]")

    if n_fail > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()

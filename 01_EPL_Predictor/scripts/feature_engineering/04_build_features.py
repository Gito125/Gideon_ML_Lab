# ==============================================================================
# FILE: scripts/feature_engineering/04_build_features.py
# PURPOSE: Assemble final matches_features.parquet and run automated leakage audit
# ==============================================================================

import importlib.util
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for path in (PROJECT_ROOT, SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.config import (
    DATA_PROCESSED_DIR,
    LOGS_DIR,
    REPORTS_DIR,
    TEST_SEASONS,
    TRAIN_SEASONS,
    VAL_SEASONS,
)
from scripts.utils.logging_setup import get_logger, log_dataframe_summary, log_row_count_diff
from scripts.utils.terminal_ui import console, get_file_logger, make_progress, make_table, print_banner

FORBIDDEN_POST_MATCH_COLS = {
    "home_goals", "away_goals", "ht_home_goals", "ht_away_goals",
    "home_shots", "away_shots", "home_sot", "away_sot",
    "home_corners", "away_corners", "home_fouls", "away_fouls",
    "home_yellow", "away_yellow", "home_red", "away_red",
    "home_xg", "away_xg", "home_npxg", "away_npxg",
    "home_ppda", "away_ppda", "home_deep", "away_deep",
    "result", "target",
}

METADATA_COLS = [
    "match_id", "season", "matchday", "date", "home_team", "away_team",
    "home_goals", "away_goals", "result", "target",
]

BENCHMARK_ODDS_COLS = ["odds_avg_h", "odds_avg_d", "odds_avg_a"]


def _import_sibling(module_filename: str):
    module_path = Path(__file__).resolve().parent / module_filename
    spec = importlib.util.spec_from_file_location(module_path.stem, module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_leakage_audit(df: pd.DataFrame, feature_cols: list[str], logger) -> list[dict]:
    """Run 4 mandatory pre-match leakage and sanity checks."""
    checks = []

    # Check A: Forbidden post-match column guard
    overlap = sorted(set(feature_cols) & FORBIDDEN_POST_MATCH_COLS)
    checks.append({
        "status": "PASS" if not overlap else "FAIL",
        "check": "Forbidden post-match column guard",
        "detail": "0 post-match columns in FEATURE_COLS" if not overlap else f"LEAKAGE: {overlap}",
    })

    # Check B: Correlation red-flag guard on Train (real pre-match football features have |r| < 0.65)
    train_df = df[df["season"].isin(TRAIN_SEASONS)]
    gd = (train_df["home_goals"] - train_df["away_goals"]).astype(float)
    corrs = {}
    for col in feature_cols:
        if pd.api.types.is_numeric_dtype(train_df[col]):
            series = train_df[col].astype(float)
            if series.notna().sum() >= 30 and series.std() > 0:
                corrs[col] = abs(float(series.corr(gd)))
    flagged = {k: round(v, 3) for k, v in corrs.items() if v > 0.65}
    top_col, top_r = max(corrs.items(), key=lambda kv: kv[1]) if corrs else ("none", 0.0)
    checks.append({
        "status": "PASS" if not flagged else "FAIL",
        "check": "Train correlation red-flag guard (|r| <= 0.65)",
        "detail": f"Max |r|={top_r:.3f} ({top_col})" if not flagged else f"Suspicious |r|>0.65: {flagged}",
    })

    # Check C: Matchday 1 cold-start guard (first match of 2021-22 must have NaN rolling goals)
    first_row = df.iloc[0]
    md1_ok = pd.isna(first_row.get("home_roll3_gf", np.nan)) and pd.isna(first_row.get("away_roll3_gf", np.nan))
    checks.append({
        "status": "PASS" if md1_ok else "FAIL",
        "check": "Matchday 1 cold-start shift(1) guard",
        "detail": f"First match ({first_row['date'].date()}) rolling goals are NaN"
        if md1_ok else "First match rolling goals populated — shift(1) bug!",
    })

    # Check D: Finite values guard (0 inf / -inf)
    num_df = df[feature_cols].select_dtypes(include=[np.number])
    inf_count = int(np.isinf(num_df.to_numpy(dtype=float)).sum())
    checks.append({
        "status": "PASS" if inf_count == 0 else "FAIL",
        "check": "Finite values guard (no inf / -inf)",
        "detail": "0 infinite values across all features" if inf_count == 0 else f"Found {inf_count} inf values",
    })

    for c in checks:
        log_fn = logger.info if c["status"] == "PASS" else logger.error
        log_fn("[%s] %s — %s", c["status"], c["check"], c["detail"])
    return checks


def build_features(logger=None, show_ui: bool = False) -> pd.DataFrame:
    started = time.monotonic()
    logger = logger or (
        get_file_logger("04_build_features", "04_build_features")
        if show_ui
        else get_logger("04_build_features", "04_build_features")
    )

    elo_mod = _import_sibling("01_elo.py")
    roll_mod = _import_sibling("02_rolling_form.py")
    str_mod = _import_sibling("03_team_strength.py")

    if show_ui:
        print_banner(
            "04_build_features — Pre-Match Feature Table & Leakage Audit",
            ["[cyan]Assembling Elo + Rolling Form + Team Strength -> matches_features.parquet[/cyan]"],
            border_style="bright_green",
        )

    def _run(progress=None, task=None):
        matches = pd.read_parquet(DATA_PROCESSED_DIR / "matches_clean.parquet")
        matches = matches.sort_values(["date", "season", "home_team"], kind="mergesort").reset_index(drop=True)
        priors_path = DATA_PROCESSED_DIR / "championship_priors.parquet"
        priors = pd.read_parquet(priors_path) if priors_path.exists() else None
        if progress:
            progress.advance(task)

        elo_df = elo_mod.compute_elo_features(matches, priors_df=priors, logger=logger)
        if progress:
            progress.advance(task)

        roll_df = roll_mod.compute_rolling_form_features(matches, logger=logger)
        if progress:
            progress.advance(task)

        str_df = str_mod.compute_team_strength_features(matches, priors_df=priors, logger=logger)
        if progress:
            progress.advance(task)

        # Assemble strictly metadata + benchmark odds + engineered pre-match features
        keep_base = [c for c in METADATA_COLS + BENCHMARK_ODDS_COLS if c in matches.columns]
        df = matches[keep_base].copy()
        before = len(df)

        for name, block in (("elo", elo_df), ("rolling_form", roll_df.drop(columns=["matchday"], errors="ignore")), ("team_strength", str_df)):
            df = df.merge(block, on="match_id", how="inner", validate="one_to_one")
            log_row_count_diff(logger, before, len(df), f"merge_{name}")

        df = df.sort_values(["date", "season", "home_team"], kind="mergesort").reset_index(drop=True)

        non_feature = set(METADATA_COLS) | set(BENCHMARK_ODDS_COLS)
        feature_cols = [c for c in df.columns if c not in non_feature]
        # Drop features that are 100% NaN (e.g. optional xG/ClubElo if not downloaded)
        non_empty_features = [c for c in feature_cols if df[c].notna().any()]
        dropped_empty = sorted(set(feature_cols) - set(non_empty_features))
        if dropped_empty:
            logger.info("Dropped %d all-NaN optional features: %s", len(dropped_empty), dropped_empty)
            df = df.drop(columns=dropped_empty)
        feature_cols = non_empty_features

        audit_results = run_leakage_audit(df, feature_cols, logger)
        if progress:
            progress.advance(task)

        # Export parquet + schema summary JSON
        DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        out_parquet = DATA_PROCESSED_DIR / "matches_features.parquet"
        df.to_parquet(out_parquet, index=False)

        split_nulls = {}
        for split_name, seasons in (("train", TRAIN_SEASONS), ("val", VAL_SEASONS), ("test", TEST_SEASONS)):
            sub = df[df["season"].isin(seasons)][feature_cols]
            split_nulls[split_name] = {
                "rows": int(len(sub)),
                "avg_null_pct": round(float(sub.isna().mean().mean() * 100), 2),
                "max_null_col": str(sub.isna().mean().idxmax()),
                "max_null_pct": round(float(sub.isna().mean().max() * 100), 2),
            }

        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        schema_path = REPORTS_DIR / "feature_schema_summary.json"
        schema_payload = {
            "generated_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "rows": int(len(df)),
            "num_features": len(feature_cols),
            "feature_cols": feature_cols,
            "metadata_cols": [c for c in METADATA_COLS if c in df.columns],
            "benchmark_odds_cols": [c for c in BENCHMARK_ODDS_COLS if c in df.columns],
            "split_summary": split_nulls,
            "leakage_audit": audit_results,
        }
        schema_path.write_text(json.dumps(schema_payload, indent=2), encoding="utf-8")
        log_dataframe_summary(logger, df, "matches_features")
        if progress:
            progress.advance(task)
        return df, feature_cols, audit_results, split_nulls, out_parquet, schema_path

    if show_ui:
        with make_progress() as progress:
            task = progress.add_task("[bold green]Building Feature Table[/bold green]", total=6)
            df, feature_cols, audit_results, split_nulls, out_parquet, schema_path = _run(progress, task)
    else:
        df, feature_cols, audit_results, split_nulls, out_parquet, schema_path = _run()

    if show_ui:
        audit_table = make_table(
            f"Automated Data Leakage Audit ({time.monotonic() - started:.2f}s)",
            [("Status", "center", "bold"), ("Check", "left", "white"), ("Detail", "left", "dim")],
        )
        for c in audit_results:
            badge = "[bold green]✔ PASS[/bold green]" if c["status"] == "PASS" else "[bold red]✖ FAIL[/bold red]"
            audit_table.add_row(badge, c["check"], c["detail"])

        split_table = make_table(
            f"Feature Table Splits — {len(feature_cols)} Pre-Match Features",
            [("Split", "left", "bold cyan"), ("Rows", "right", "white"), ("Avg Null %", "right", "yellow"), ("Highest Null Feature", "left", "dim")],
        )
        for s_name, info in split_nulls.items():
            split_table.add_row(
                s_name.upper(),
                f"{info['rows']:,}",
                f"{info['avg_null_pct']:.2f}%",
                f"{info['max_null_col']} ({info['max_null_pct']:.1f}%)",
            )

        console.print()
        console.print(audit_table)
        console.print()
        console.print(split_table)
        console.print(f"[bold green]✔ Exported:[/bold green] {out_parquet} [dim]({len(df):,} rows × {df.shape[1]} cols)[/dim]")
        console.print(f"[dim]Schema JSON -> {schema_path}[/dim]")
        console.print(f"[dim]Full log    -> {LOGS_DIR / '04_build_features.log'}[/dim]\n")

    failed = [c for c in audit_results if c["status"] != "PASS"]
    if failed:
        raise RuntimeError(f"Leakage audit failed: {failed}")

    return df


if __name__ == "__main__":
    build_features(show_ui=True)

# ==============================================================================
# FILE: scripts/evaluation/splits.py
# PURPOSE: Chronological Train / Validation / Test splits for Phase 1 (5 Seasons)
# ==============================================================================

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for path in (PROJECT_ROOT, SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.config import (
    CLASS_NAMES,
    DATA_PROCESSED_DIR,
    LOGS_DIR,
    REPORTS_DIR,
    TEST_SEASONS,
    TRAIN_SEASONS,
    VAL_SEASONS,
)
from scripts.utils.logging_setup import get_logger
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner

META_COLS = [
    "match_id", "season", "matchday", "date", "home_team", "away_team",
    "home_goals", "away_goals", "result", "target",
    "odds_avg_h", "odds_avg_d", "odds_avg_a",
]


@dataclass
class Phase1Split:
    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame | None
    y_test: pd.Series | None
    meta_train: pd.DataFrame
    meta_val: pd.DataFrame
    meta_test: pd.DataFrame | None
    feature_cols: list[str]


def load_feature_dataset() -> tuple[pd.DataFrame, list[str]]:
    """Load matches_features.parquet and its verified FEATURE_COLS list."""
    parquet_path = DATA_PROCESSED_DIR / "matches_features.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(
            f"Missing {parquet_path} — run scripts/feature_engineering/04_build_features.py first."
        )
    df = pd.read_parquet(parquet_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "season", "home_team"], kind="mergesort").reset_index(drop=True)

    schema_path = REPORTS_DIR / "feature_schema_summary.json"
    if schema_path.exists():
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        feature_cols = [c for c in schema.get("feature_cols", []) if c in df.columns]
    else:
        non_feature = set(META_COLS)
        feature_cols = [c for c in df.columns if c not in non_feature]

    return df, feature_cols


def get_phase1_splits(
    df: pd.DataFrame | None = None,
    feature_cols: list[str] | None = None,
    allow_test: bool = False,
    logger=None,
) -> Phase1Split:
    """Return strictly chronological Train / Val / (optional) Test splits with leakage assertions."""
    logger = logger or get_logger("splits", "splits")
    if df is None or feature_cols is None:
        loaded_df, loaded_cols = load_feature_dataset()
        df = loaded_df if df is None else df
        feature_cols = loaded_cols if feature_cols is None else feature_cols

    train_df = df[df["season"].isin(TRAIN_SEASONS)].copy()
    val_df = df[df["season"].isin(VAL_SEASONS)].copy()
    test_df = df[df["season"].isin(TEST_SEASONS)].copy()

    # Mandatory temporal integrity assertions
    assert not train_df.empty and not val_df.empty and not test_df.empty, "One or more splits is empty!"
    assert train_df["date"].max() < val_df["date"].min(), "Temporal leakage: Train overlaps Validation!"
    assert val_df["date"].max() < test_df["date"].min(), "Temporal leakage: Validation overlaps Test!"
    assert len(train_df) + len(val_df) + len(test_df) == len(df), "Row count mismatch across splits!"

    train_ids = set(train_df["match_id"])
    val_ids = set(val_df["match_id"])
    test_ids = set(test_df["match_id"])
    assert train_ids.isdisjoint(val_ids) and val_ids.isdisjoint(test_ids) and train_ids.isdisjoint(test_ids), (
        "Duplicate match_id detected across splits!"
    )
    assert df["target"].notna().all(), "Null targets found in dataset!"

    meta_keep = [c for c in META_COLS if c in df.columns]

    for name, sub in (("train", train_df), ("val", val_df), ("test", test_df)):
        dist = (sub["result"].value_counts(normalize=True).reindex(["H", "D", "A"], fill_value=0) * 100).to_dict()
        logger.info(
            "split=%s | rows=%d | dates=%s..%s | H=%.1f%% D=%.1f%% A=%.1f%%",
            name, len(sub), sub["date"].min().date(), sub["date"].max().date(),
            dist["H"], dist["D"], dist["A"],
        )

    if allow_test:
        logger.warning(
            "TEST SPLIT UNLOCKED (%s) — only use for final evaluation after all tuning is locked!",
            ", ".join(TEST_SEASONS),
        )
        X_test = test_df[feature_cols].reset_index(drop=True)
        y_test = test_df["target"].astype(int).reset_index(drop=True)
        meta_test = test_df[meta_keep].reset_index(drop=True)
    else:
        X_test = y_test = meta_test = None

    return Phase1Split(
        X_train=train_df[feature_cols].reset_index(drop=True),
        y_train=train_df["target"].astype(int).reset_index(drop=True),
        X_val=val_df[feature_cols].reset_index(drop=True),
        y_val=val_df["target"].astype(int).reset_index(drop=True),
        X_test=X_test,
        y_test=y_test,
        meta_train=train_df[meta_keep].reset_index(drop=True),
        meta_val=val_df[meta_keep].reset_index(drop=True),
        meta_test=meta_test,
        feature_cols=list(feature_cols),
    )


def get_expanding_season_folds(
    df: pd.DataFrame | None = None,
    feature_cols: list[str] | None = None,
    include_val_as_last_fold: bool = True,
) -> list[dict]:
    """Generate strictly chronological expanding-window season folds (NEVER includes Test 2025-26)."""
    if df is None or feature_cols is None:
        loaded_df, loaded_cols = load_feature_dataset()
        df = loaded_df if df is None else df
        feature_cols = loaded_cols if feature_cols is None else feature_cols

    dev_seasons = list(TRAIN_SEASONS) + (list(VAL_SEASONS) if include_val_as_last_fold else [])
    folds = []
    for i in range(1, len(dev_seasons)):
        tr_seasons = dev_seasons[:i]
        va_season = dev_seasons[i]
        tr = df[df["season"].isin(tr_seasons)]
        va = df[df["season"] == va_season]
        assert tr["date"].max() < va["date"].min(), f"Temporal leak in fold {i}!"
        folds.append({
            "fold": i,
            "train_seasons": tr_seasons,
            "val_season": va_season,
            "X_train": tr[feature_cols].reset_index(drop=True),
            "y_train": tr["target"].astype(int).reset_index(drop=True),
            "X_val": va[feature_cols].reset_index(drop=True),
            "y_val": va["target"].astype(int).reset_index(drop=True),
        })
    return folds


def main():
    started = time.monotonic()
    logger = get_file_logger("splits", "splits")
    print_banner(
        "splits.py — Phase 1 Chronological Split & Temporal Integrity Check",
        [f"[cyan]Train={TRAIN_SEASONS} | Val={VAL_SEASONS} | Test={TEST_SEASONS}[/cyan]"],
        border_style="cyan",
    )

    df, feature_cols = load_feature_dataset()
    split = get_phase1_splits(df, feature_cols, allow_test=True, logger=logger)
    folds = get_expanding_season_folds(df, feature_cols, include_val_as_last_fold=True)

    table = make_table(
        f"Phase 1 Chronological Splits — {len(feature_cols)} Features ({time.monotonic() - started:.2f}s)",
        [
            ("Split", "left", "bold cyan"),
            ("Seasons", "left", "white"),
            ("Rows", "right", "white"),
            ("Date Range", "center", "dim"),
            ("Home %", "right", "blue"),
            ("Draw %", "right", "yellow"),
            ("Away %", "right", "red"),
        ],
    )
    for name, seasons, meta in (
        ("TRAIN", ", ".join(TRAIN_SEASONS), split.meta_train),
        ("VAL", ", ".join(VAL_SEASONS), split.meta_val),
        ("TEST (locked)", ", ".join(TEST_SEASONS), split.meta_test),
    ):
        dist = meta["result"].value_counts(normalize=True).reindex(["H", "D", "A"], fill_value=0) * 100
        table.add_row(
            name,
            seasons,
            f"{len(meta):,}",
            f"{meta['date'].min().date()} → {meta['date'].max().date()}",
            f"{dist['H']:.1f}%",
            f"{dist['D']:.1f}%",
            f"{dist['A']:.1f}%",
        )

    fold_table = make_table(
        "Expanding-Window CV Folds (Development Only — Test Never Touched)",
        [("Fold", "right", "dim"), ("Train Seasons", "left", "white"), ("Val Season", "left", "yellow"), ("Train / Val Rows", "right", "cyan")],
    )
    for f in folds:
        fold_table.add_row(
            str(f["fold"]),
            ", ".join(f["train_seasons"]),
            f["val_season"],
            f"{len(f['X_train']):,} / {len(f['X_val']):,}",
        )

    console.print()
    console.print(table)
    console.print()
    console.print(fold_table)
    console.print(f"[bold green]✔ All temporal leakage assertions passed![/bold green] [dim](Class order: {CLASS_NAMES})[/dim]")
    console.print(f"[dim]Full log -> {LOGS_DIR / 'splits.log'}[/dim]\n")


if __name__ == "__main__":
    main()

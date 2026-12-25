# ==============================================================================
# FILE: scripts/evaluation/splits.py
# PURPOSE: Chronological Train / Validation / Test splits for Phase 1 (5 Seasons)
# ==============================================================================

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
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


class WarmExpandingSplit:
    """Chronological expanding CV splitter (lives in shared module so joblib pickles cleanly)."""

    def __init__(self, n_splits: int = 3) -> None:
        self.n_splits = n_splits

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        return self.n_splits

    def split(self, X: Any, y: Any = None, groups: Any = None):
        n = len(X)
        warm = max(120, n // 3)
        step = max(1, (n - warm) // self.n_splits)
        for i in range(self.n_splits):
            tr_end = warm + i * step
            va_end = n if i == self.n_splits - 1 else tr_end + step
            yield np.arange(0, tr_end), np.arange(tr_end, va_end)


def compute_recency_weights(meta_df: pd.DataFrame, decay_per_season: float = 0.0) -> np.ndarray:
    """Compute exponential recency sample weights by season age (0.0 = uniform weights; useful in Phase 2/3)."""
    if decay_per_season <= 0.0:
        return np.ones(len(meta_df), dtype=np.float64)
    start_years = np.array([int(str(s).split("-")[0]) for s in meta_df["season"].tolist()], dtype=np.float64)
    max_year = float(start_years.max())
    ages = max_year - start_years
    weights = np.exp(-float(decay_per_season) * ages)
    # Normalize mean weight to 1.0 so regularization scales (like alpha) stay invariant!
    return np.asarray(weights / np.mean(weights), dtype=np.float64)


def _slice_df(frame: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return pd.DataFrame(frame.loc[:, cols]).reset_index(drop=True)


def _date_bounds(frame: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    vals = pd.to_datetime(frame["date"]).tolist()
    low, high = pd.Timestamp(min(vals)), pd.Timestamp(max(vals))
    assert isinstance(low, pd.Timestamp) and isinstance(high, pd.Timestamp)
    return low, high


def _slice_target(frame: pd.DataFrame) -> pd.Series:
    return pd.Series(frame["target"].to_numpy(dtype=int), name="target")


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
        feature_cols = [str(c) for c in schema.get("feature_cols", []) if c in df.columns]
    else:
        non_feature = set(META_COLS)
        feature_cols = [str(c) for c in df.columns if c not in non_feature]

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

    train_df = pd.DataFrame(df.loc[df["season"].isin(TRAIN_SEASONS)]).copy()
    val_df = pd.DataFrame(df.loc[df["season"].isin(VAL_SEASONS)]).copy()
    test_df = pd.DataFrame(df.loc[df["season"].isin(TEST_SEASONS)]).copy()

    tr_min, tr_max = _date_bounds(train_df)
    va_min, va_max = _date_bounds(val_df)
    te_min, _ = _date_bounds(test_df)

    assert not train_df.empty and not val_df.empty and not test_df.empty, "One or more splits is empty!"
    assert tr_max < va_min, "Temporal leakage: Train overlaps Validation!"
    assert va_max < te_min, "Temporal leakage: Validation overlaps Test!"
    assert len(train_df) + len(val_df) + len(test_df) == len(df), "Row count mismatch across splits!"

    train_ids = set(train_df["match_id"].tolist())
    val_ids = set(val_df["match_id"].tolist())
    test_ids = set(test_df["match_id"].tolist())
    assert train_ids.isdisjoint(val_ids) and val_ids.isdisjoint(test_ids) and train_ids.isdisjoint(test_ids), (
        "Duplicate match_id detected across splits!"
    )
    assert bool(df["target"].notna().all()), "Null targets found in dataset!"

    meta_keep = [c for c in META_COLS if c in df.columns]

    for name, sub in (("train", train_df), ("val", val_df), ("test", test_df)):
        s_min, s_max = _date_bounds(sub)
        res_vals = [str(v) for v in sub["result"].tolist()]
        n_sub = max(len(res_vals), 1)
        h_pct = sum(1 for v in res_vals if v == "H") / n_sub * 100.0
        d_pct = sum(1 for v in res_vals if v == "D") / n_sub * 100.0
        a_pct = sum(1 for v in res_vals if v == "A") / n_sub * 100.0
        logger.info(
            "split=%s | rows=%d | dates=%s..%s | H=%.1f%% D=%.1f%% A=%.1f%%",
            name, len(sub), s_min.date(), s_max.date(), h_pct, d_pct, a_pct,
        )

    X_test: pd.DataFrame | None = None
    y_test: pd.Series | None = None
    meta_test: pd.DataFrame | None = None
    if allow_test:
        logger.warning(
            "TEST SPLIT UNLOCKED (%s) — only use for final evaluation after all tuning is locked!",
            ", ".join(TEST_SEASONS),
        )
        X_test = _slice_df(test_df, feature_cols)
        y_test = _slice_target(test_df)
        meta_test = _slice_df(test_df, meta_keep)

    return Phase1Split(
        X_train=_slice_df(train_df, feature_cols),
        y_train=_slice_target(train_df),
        X_val=_slice_df(val_df, feature_cols),
        y_val=_slice_target(val_df),
        X_test=X_test,
        y_test=y_test,
        meta_train=_slice_df(train_df, meta_keep),
        meta_val=_slice_df(val_df, meta_keep),
        meta_test=meta_test,
        feature_cols=list(feature_cols),
    )


def get_expanding_season_folds(
    df: pd.DataFrame | None = None,
    feature_cols: list[str] | None = None,
    include_val_as_last_fold: bool = True,
) -> list[dict[str, Any]]:
    """Generate strictly chronological expanding-window season folds (NEVER includes Test 2025-26)."""
    if df is None or feature_cols is None:
        loaded_df, loaded_cols = load_feature_dataset()
        df = loaded_df if df is None else df
        feature_cols = loaded_cols if feature_cols is None else feature_cols

    dev_seasons = list(TRAIN_SEASONS) + (list(VAL_SEASONS) if include_val_as_last_fold else [])
    folds: list[dict[str, Any]] = []
    for i in range(1, len(dev_seasons)):
        tr_seasons = dev_seasons[:i]
        va_season = dev_seasons[i]
        tr = pd.DataFrame(df.loc[df["season"].isin(tr_seasons)])
        va = pd.DataFrame(df.loc[df["season"] == va_season])
        _, tr_max_f = _date_bounds(tr)
        va_min_f, _ = _date_bounds(va)
        assert tr_max_f < va_min_f, f"Temporal leak in fold {i}!"
        folds.append({
            "fold": i,
            "train_seasons": tr_seasons,
            "val_season": va_season,
            "X_train": _slice_df(tr, feature_cols),
            "y_train": _slice_target(tr),
            "X_val": _slice_df(va, feature_cols),
            "y_val": _slice_target(va),
        })
    return folds


def main() -> None:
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
    assert split.meta_test is not None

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
        m_min, m_max = _date_bounds(meta)
        res_vals = [str(v) for v in meta["result"].tolist()]
        n_m = max(len(res_vals), 1)
        table.add_row(
            name,
            seasons,
            f"{len(meta):,}",
            f"{m_min.date()} → {m_max.date()}",
            f"{sum(1 for v in res_vals if v == 'H') / n_m * 100.0:.1f}%",
            f"{sum(1 for v in res_vals if v == 'D') / n_m * 100.0:.1f}%",
            f"{sum(1 for v in res_vals if v == 'A') / n_m * 100.0:.1f}%",
        )

    fold_table = make_table(
        "Expanding-Window CV Folds (Development Only — Test Never Touched)",
        [("Fold", "right", "dim"), ("Train Seasons", "left", "white"), ("Val Season", "left", "yellow"), ("Train / Val Rows", "right", "cyan")],
    )
    for f in folds:
        fold_table.add_row(
            str(f["fold"]),
            ", ".join(f["train_seasons"]),
            str(f["val_season"]),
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

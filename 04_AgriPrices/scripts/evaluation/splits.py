# ==============================================================================
# FILE: scripts/evaluation/splits.py
# PURPOSE: Strict chronological Train / Validation / Test splits and expanding-
#          window walk-forward CV folds with explicit leakage assertions.
# ==============================================================================

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from scripts.config import (
    DATE_COL,
    TARGET_DATE_COL,
    TEST_START_DATE,
    TRAIN_END_DATE,
    VAL_END_DATE,
    VAL_START_DATE,
    WALK_FORWARD_FOLDS,
)


@dataclass(frozen=True)
class TemporalSplits:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def make_temporal_splits(
    df: pd.DataFrame,
    train_end: str = TRAIN_END_DATE,
    val_start: str = VAL_START_DATE,
    val_end: str = VAL_END_DATE,
    test_start: str = TEST_START_DATE,
) -> TemporalSplits:
    """Split feature table strictly by target_date (with origin_date <= cutoff safety)."""
    td = pd.to_datetime(df[TARGET_DATE_COL])
    t_end = pd.Timestamp(train_end)
    v_start = pd.Timestamp(val_start)
    v_end = pd.Timestamp(val_end)
    te_start = pd.Timestamp(test_start)

    train = df[td <= t_end].copy().reset_index(drop=True)
    val = df[(td >= v_start) & (td <= v_end)].copy().reset_index(drop=True)
    test = df[td >= te_start].copy().reset_index(drop=True)

    # Leakage sanity assertions
    if not train.empty and not val.empty:
        assert train[TARGET_DATE_COL].max() < val[TARGET_DATE_COL].min(), "Train/Val temporal overlap detected!"
    if not val.empty and not test.empty:
        assert val[TARGET_DATE_COL].max() < test[TARGET_DATE_COL].min(), "Val/Test temporal overlap detected!"
    if not train.empty and not test.empty:
        assert train[DATE_COL].max() <= test[TARGET_DATE_COL].min(), "Origin/Test leakage detected!"

    return TemporalSplits(train=train, val=val, test=test)


def iter_walk_forward_folds(
    train_df: pd.DataFrame,
    folds: list[tuple[str, str, str]] = WALK_FORWARD_FOLDS,
) -> list[tuple[str, pd.DataFrame, pd.DataFrame]]:
    """Yield (fold_name, fold_train, fold_val) strictly expanding in chronological order."""
    td = pd.to_datetime(train_df[TARGET_DATE_COL])
    out: list[tuple[str, pd.DataFrame, pd.DataFrame]] = []
    for name, f_start, f_end in folds:
        fs = pd.Timestamp(f_start)
        fe = pd.Timestamp(f_end)
        f_tr = train_df[td < fs].copy()
        f_va = train_df[(td >= fs) & (td <= fe)].copy()
        if len(f_tr) >= 100 and len(f_va) >= 30:
            out.append((name, f_tr, f_va))

    # Fallback for compact synthetic test frames
    if not out and len(train_df) >= 60:
        ordered = train_df.sort_values(TARGET_DATE_COL).reset_index(drop=True)
        n = len(ordered)
        for idx, frac in enumerate((0.6, 0.75, 0.85), start=1):
            cut = int(n * frac)
            nxt = int(n * min(frac + 0.12, 1.0))
            if cut >= 20 and nxt > cut:
                out.append((f"fold{idx}", ordered.iloc[:cut].copy(), ordered.iloc[cut:nxt].copy()))
    return out

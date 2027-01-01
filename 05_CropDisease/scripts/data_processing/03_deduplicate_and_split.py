# ==============================================================================
# FILE: scripts/data_processing/03_deduplicate_and_split.py
# PURPOSE: Group identical / near-duplicate perceptual-hash (phash) images into
#          clusters BEFORE creating Stratified 70% Train / 15% Val / 15% Test
#          splits so duplicate burst photos never leak across splits.
# ==============================================================================

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    PHASE_CONFIG,
    PROJECT_NAME,
    RANDOM_SEED,
    phase_log_stem,
    profile_manifest_path,
    splits_manifest_path,
)
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner


def build_leak_free_splits(
    prof_df: pd.DataFrame,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Create 70/15/15 stratified group splits grouped by exact phash cluster."""
    df = prof_df.sort_values("image_id").reset_index(drop=True).copy()
    df["phash_group"] = df["phash"].astype(str)

    # Use 20-fold StratifiedGroupKFold: 3 folds (15%) -> test, 3 folds (15%) -> val, 14 folds (70%) -> train
    n_splits = 20 if df["label"].value_counts().min() >= 20 else max(5, int(df["label"].value_counts().min()))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    fold_ids = np.zeros(len(df), dtype=int)
    for fold_i, (_, val_idx) in enumerate(sgkf.split(df, df["label"], df["phash_group"])):
        fold_ids[val_idx] = fold_i

    n_eval_folds = max(1, round(0.15 * n_splits))
    splits = np.full(len(df), "train", dtype=object)
    splits[np.isin(fold_ids, list(range(0, n_eval_folds)))] = "test"
    splits[np.isin(fold_ids, list(range(n_eval_folds, 2 * n_eval_folds)))] = "val"
    df["split"] = splits

    # Verify strict zero phash overlap across splits
    tr_h = set(df[df["split"] == "train"]["phash_group"])
    va_h = set(df[df["split"] == "val"]["phash_group"])
    te_h = set(df[df["split"] == "test"]["phash_group"])
    assert not (tr_h & va_h), "phash leakage between train and val!"
    assert not (tr_h & te_h), "phash leakage between train and test!"
    assert not (va_h & te_h), "phash leakage between val and test!"

    return df


def main() -> None:
    logger = get_file_logger(__name__, phase_log_stem("03_deduplicate_and_split"))
    print_banner(
        f"{PROJECT_NAME} - Step 03: Perceptual-Hash Deduplication & Stratified Splits",
        [f"Active Phase : [bold cyan]{PHASE_CONFIG['name']}[/bold cyan]"],
    )

    p_path = profile_manifest_path()
    if not p_path.exists():
        raise FileNotFoundError(f"Profile manifest missing: {p_path}. Run 02_verify_and_profile.py first.")

    prof_df = pd.read_parquet(p_path)
    split_df = build_leak_free_splits(prof_df)

    out_pq = splits_manifest_path(ext="parquet")
    out_csv = splits_manifest_path(ext="csv")
    split_df.to_parquet(out_pq, index=False)
    split_df.to_csv(out_csv, index=False)

    n_dup = int(len(split_df) - split_df["phash_group"].nunique())
    logger.info("total=%d | unique_phash=%d | exact_phash_dups=%d", len(split_df), split_df["phash_group"].nunique(), n_dup)

    table = make_table(
        f"Leak-Free Split Summary (Phase {ACTIVE_PHASE} | Grouped Duplicate Hashes: {n_dup})",
        [
            ("Split", "left", "bold cyan"),
            ("Images", "right", "white"),
            ("Share %", "right", "yellow"),
            ("Unique Hashes", "right", "green"),
            ("Classes Present", "right", "magenta"),
        ],
    )
    for sp in ("train", "val", "test"):
        sub = split_df[split_df["split"] == sp]
        table.add_row(
            sp,
            f"{len(sub):,}",
            f"{len(sub) / max(len(split_df), 1) * 100.0:.1f}%",
            f"{sub['phash_group'].nunique():,}",
            str(sub["label"].nunique()),
        )
    console.print(table)
    console.print(f"[green]Splits saved:[/green] {out_pq}")


if __name__ == "__main__":
    main()

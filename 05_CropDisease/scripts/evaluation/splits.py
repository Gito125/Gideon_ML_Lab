# ==============================================================================
# FILE: scripts/evaluation/splits.py
# PURPOSE: Load verified phash-deduplicated Train / Val / Test split manifest.
# ==============================================================================

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from scripts.config import ACTIVE_PHASE, splits_manifest_path


@dataclass(frozen=True)
class VisionSplits:
    full: pd.DataFrame
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def load_vision_splits(phase: str = ACTIVE_PHASE) -> VisionSplits:
    path = splits_manifest_path(phase=phase, ext="parquet")
    if not path.exists():
        raise FileNotFoundError(
            f"Splits manifest missing: {path}. Run scripts/data_processing/03_deduplicate_and_split.py first."
        )
    df = pd.read_parquet(path)
    tr = df[df["split"] == "train"].reset_index(drop=True)
    va = df[df["split"] == "val"].reset_index(drop=True)
    te = df[df["split"] == "test"].reset_index(drop=True)
    return VisionSplits(full=df, train=tr, val=va, test=te)

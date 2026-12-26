# ==============================================================================
# FILE: scripts/evaluation/splits.py
# PURPOSE: Leakage-free stratified Train/Val/Test splitting (jointly stratified
#          by heart_disease x sex x age_group) + Stratified K-Fold CV +
#          20%->100% Learning Curve index generator
# ==============================================================================

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from scripts.config import (
    AGE_GROUP_COL,
    LEARNING_CURVE_FRACTIONS,
    PATIENT_ID_COL,
    RANDOM_SEED,
    SEX_COL,
    TARGET_COL,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)


@dataclass
class ClinicalSplit:
    """Container holding stratified Train, Validation, and Locked Test partitions."""

    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    feature_cols: list[str]
    target_col: str

    @property
    def X_train(self) -> pd.DataFrame:
        return self.train_df.loc[:, self.feature_cols]

    @property
    def y_train(self) -> np.ndarray:
        return self.train_df[self.target_col].to_numpy(dtype=np.int64)

    @property
    def X_val(self) -> pd.DataFrame:
        return self.val_df.loc[:, self.feature_cols]

    @property
    def y_val(self) -> np.ndarray:
        return self.val_df[self.target_col].to_numpy(dtype=np.int64)

    @property
    def X_test(self) -> pd.DataFrame:
        return self.test_df.loc[:, self.feature_cols]

    @property
    def y_test(self) -> np.ndarray:
        return self.test_df[self.target_col].to_numpy(dtype=np.int64)


def _build_stratify_key(df: pd.DataFrame) -> np.ndarray:
    """Build a joint stratification key (target x sex x age_group), falling back to target if sparse."""
    if SEX_COL in df.columns and AGE_GROUP_COL in df.columns:
        joint = (
            df[TARGET_COL].astype(str)
            + "_"
            + df[SEX_COL].astype(str)
            + "_"
            + df[AGE_GROUP_COL].astype(str)
        )
        counts = joint.value_counts()
        if int(counts.min()) >= 6:
            return joint.to_numpy()
    return df[TARGET_COL].astype(str).to_numpy()


def get_stratified_splits(
    df: pd.DataFrame,
    random_state: int = RANDOM_SEED,
) -> ClinicalSplit:
    """Split feature table into deterministic 60% Train / 20% Val / 20% Locked Test."""
    assert abs((TRAIN_RATIO + VAL_RATIO + TEST_RATIO) - 1.0) < 1e-9, "Split ratios must sum to 1.0"

    metadata_cols = {PATIENT_ID_COL, AGE_GROUP_COL, TARGET_COL}
    feature_cols = [c for c in df.columns if c not in metadata_cols]

    strat_key = _build_stratify_key(df)
    train_val_idx, test_idx = train_test_split(
        np.arange(len(df)),
        test_size=TEST_RATIO,
        random_state=random_state,
        stratify=strat_key,
    )

    train_val_df = df.iloc[train_val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    val_relative = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)
    strat_tv = _build_stratify_key(train_val_df)
    train_idx, val_idx = train_test_split(
        np.arange(len(train_val_df)),
        test_size=val_relative,
        random_state=random_state,
        stratify=strat_tv,
    )

    train_df = train_val_df.iloc[train_idx].reset_index(drop=True)
    val_df = train_val_df.iloc[val_idx].reset_index(drop=True)

    # Assert strictly disjoint patient IDs across all three splits
    ids_tr = set(train_df[PATIENT_ID_COL].tolist())
    ids_va = set(val_df[PATIENT_ID_COL].tolist())
    ids_te = set(test_df[PATIENT_ID_COL].tolist())
    assert ids_tr.isdisjoint(ids_va) and ids_tr.isdisjoint(ids_te) and ids_va.isdisjoint(ids_te), (
        "Data leakage detected: overlapping patient_id across splits!"
    )

    return ClinicalSplit(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        feature_cols=feature_cols,
        target_col=TARGET_COL,
    )


def get_cv_splitter(n_splits: int = 5, random_state: int = RANDOM_SEED) -> StratifiedKFold:
    """Return a deterministic StratifiedKFold splitter for OOF predictions & CV tuning."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def get_learning_curve_indices(
    y_train: np.ndarray,
    fractions: tuple[float, ...] = LEARNING_CURVE_FRACTIONS,
    random_state: int = RANDOM_SEED,
) -> dict[float, np.ndarray]:
    """Return deterministic stratified training sub-indices for each data-size fraction."""
    n_total = len(y_train)
    all_idx = np.arange(n_total)
    result: dict[float, np.ndarray] = {}

    for frac in fractions:
        if frac >= 0.999:
            result[float(frac)] = all_idx.copy()
        else:
            sub_idx, _ = train_test_split(
                all_idx,
                train_size=float(frac),
                random_state=random_state,
                stratify=y_train,
            )
            result[float(frac)] = np.sort(sub_idx)
    return result

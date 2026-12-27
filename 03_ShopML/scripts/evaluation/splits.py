# ==============================================================================
# FILE: scripts/evaluation/splits.py
# PURPOSE: Strict chronological Train / Validation / Locked Test timestamp
#          splitting, Warm/Cold user & Head/Tail item tagging, and leak-free
#          ground-truth target builders
# ==============================================================================

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import pandas as pd

from scripts.config import (
    INTERACTIONS_CLEAN_PARQUET,
    ITEM_IDX_COL,
    ITEMS_CLEAN_PARQUET,
    MAX_EVAL_USERS,
    PHASE_CONFIG,
    RANDOM_SEED,
    TIMESTAMP_COL,
    USER_IDX_COL,
    USERS_CLEAN_PARQUET,
)


@dataclass
class GroundTruthWindow:
    """Ground-truth evaluation targets and historical masks for a temporal window."""

    window_name: str
    user_seen_items: dict[int, set[int]]
    discovery_targets: dict[int, set[int]]
    all_targets: dict[int, set[int]]
    eval_users_discovery: np.ndarray
    eval_users_all: np.ndarray
    eval_users_cold_zero_hist: np.ndarray
    cold_user_targets: dict[int, set[int]]
    user_history_counts: np.ndarray
    item_history_counts: np.ndarray


@dataclass
class TemporalRecSplit:
    """Complete chronological split container for the active SHOP_PHASE."""

    phase: str
    users_df: pd.DataFrame
    items_df: pd.DataFrame
    interactions_df: pd.DataFrame
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    train_val_df: pd.DataFrame
    train_cutoff_utc: pd.Timestamp
    val_cutoff_utc: pd.Timestamp
    n_users: int
    n_items: int


def build_ground_truth_window(
    history_df: pd.DataFrame,
    target_df: pd.DataFrame,
    n_users: int,
    n_items: int,
    window_name: str = "val",
    max_eval_users: int = MAX_EVAL_USERS,
    seed: int = RANDOM_SEED,
) -> GroundTruthWindow:
    """
    Build historical seen-item sets and future target sets (both New-Item Discovery
    and Repeat-Inclusive) without leaking any timestamps beyond history_df.
    """
    user_seen_items: dict[int, set[int]] = {}
    for u_idx, grp in history_df.groupby(USER_IDX_COL, sort=False)[ITEM_IDX_COL]:
        user_seen_items[int(cast(Any, u_idx))] = {int(x) for x in grp.to_numpy()}

    user_hist_counts = np.zeros(n_users, dtype=np.int32)
    u_vc = history_df[USER_IDX_COL].value_counts()
    if not u_vc.empty:
        user_hist_counts[u_vc.index.to_numpy(dtype=np.int32)] = u_vc.to_numpy(dtype=np.int32)

    item_hist_counts = np.zeros(n_items, dtype=np.int32)
    i_vc = history_df[ITEM_IDX_COL].value_counts()
    if not i_vc.empty:
        item_hist_counts[i_vc.index.to_numpy(dtype=np.int32)] = i_vc.to_numpy(dtype=np.int32)

    all_targets: dict[int, set[int]] = {}
    discovery_targets: dict[int, set[int]] = {}
    cold_user_targets: dict[int, set[int]] = {}

    for u_raw, grp in target_df.groupby(USER_IDX_COL, sort=False)[ITEM_IDX_COL]:
        u = int(cast(Any, u_raw))
        tgt_items = {int(x) for x in grp.to_numpy()}
        if not tgt_items:
            continue
        seen = user_seen_items.get(u, set())
        if len(seen) == 0:
            cold_user_targets[u] = tgt_items
            continue
        all_targets[u] = tgt_items
        novel = tgt_items - seen
        if novel:
            discovery_targets[u] = novel

    rng = np.random.default_rng(seed)

    disc_users = np.array(sorted(discovery_targets.keys()), dtype=np.int32)
    if len(disc_users) > max_eval_users:
        disc_users = np.sort(rng.choice(disc_users, size=max_eval_users, replace=False))

    all_users = np.array(sorted(all_targets.keys()), dtype=np.int32)
    if len(all_users) > max_eval_users:
        all_users = np.sort(rng.choice(all_users, size=max_eval_users, replace=False))

    cold_users = np.array(sorted(cold_user_targets.keys()), dtype=np.int32)
    if len(cold_users) > max_eval_users:
        cold_users = np.sort(rng.choice(cold_users, size=max_eval_users, replace=False))

    return GroundTruthWindow(
        window_name=window_name,
        user_seen_items=user_seen_items,
        discovery_targets=discovery_targets,
        all_targets=all_targets,
        eval_users_discovery=disc_users,
        eval_users_all=all_users,
        eval_users_cold_zero_hist=cold_users,
        cold_user_targets=cold_user_targets,
        user_history_counts=user_hist_counts,
        item_history_counts=item_hist_counts,
    )


def load_temporal_split() -> TemporalRecSplit:
    """Load canonical tables and split chronologically into Train (70%), Val (15%), Test (15%)."""
    for p in (USERS_CLEAN_PARQUET, ITEMS_CLEAN_PARQUET, INTERACTIONS_CLEAN_PARQUET):
        if not p.exists():
            raise FileNotFoundError(
                f"Missing canonical table {p}. Run scripts/data_processing/05_build_interaction_tables.py first."
            )

    users_df = pd.read_parquet(USERS_CLEAN_PARQUET)
    items_df = pd.read_parquet(ITEMS_CLEAN_PARQUET)
    inter_df = pd.read_parquet(INTERACTIONS_CLEAN_PARQUET)
    inter_df = inter_df.sort_values(
        [TIMESTAMP_COL, "interaction_id"],
        kind="mergesort",
    ).reset_index(drop=True)

    n_total = len(inter_df)
    train_frac = float(PHASE_CONFIG["train_frac"])
    val_frac = float(PHASE_CONFIG["val_frac"])

    train_end_idx = round(n_total * train_frac) - 1
    val_end_idx = round(n_total * (train_frac + val_frac)) - 1

    train_cutoff = cast(pd.Timestamp, pd.Timestamp(cast(Any, inter_df.iloc[train_end_idx][TIMESTAMP_COL])))
    val_cutoff = cast(pd.Timestamp, pd.Timestamp(cast(Any, inter_df.iloc[val_end_idx][TIMESTAMP_COL])))

    train_df = inter_df.loc[inter_df[TIMESTAMP_COL] <= train_cutoff].copy()
    val_df = inter_df.loc[
        (inter_df[TIMESTAMP_COL] > train_cutoff) & (inter_df[TIMESTAMP_COL] <= val_cutoff)
    ].copy()
    test_df = inter_df.loc[inter_df[TIMESTAMP_COL] > val_cutoff].copy()
    train_val_df = inter_df.loc[inter_df[TIMESTAMP_COL] <= val_cutoff].copy()

    # Strict temporal ordering assertion
    assert train_df[TIMESTAMP_COL].max() < val_df[TIMESTAMP_COL].min(), "Temporal leak between Train and Val!"
    assert val_df[TIMESTAMP_COL].max() < test_df[TIMESTAMP_COL].min(), "Temporal leak between Val and Test!"

    return TemporalRecSplit(
        phase=str(PHASE_CONFIG["phase"]),
        users_df=users_df,
        items_df=items_df,
        interactions_df=inter_df,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        train_val_df=train_val_df,
        train_cutoff_utc=train_cutoff,
        val_cutoff_utc=val_cutoff,
        n_users=len(users_df),
        n_items=len(items_df),
    )


def split_train_for_ltr(train_df: pd.DataFrame, base_frac: float = 0.82) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Chronologically split Train into Train_Base (82%) and Train_LTR (18%) so
    Two-Stage XGBoost Hybrid Re-Ranking fits out-of-time without touching Validation!
    """
    ordered = train_df.sort_values([TIMESTAMP_COL, "interaction_id"], kind="mergesort")
    cut_idx = round(len(ordered) * base_frac) - 1
    cutoff_ts = pd.Timestamp(ordered.iloc[cut_idx][TIMESTAMP_COL])
    base_df = ordered.loc[ordered[TIMESTAMP_COL] <= cutoff_ts].copy()
    ltr_df = ordered.loc[ordered[TIMESTAMP_COL] > cutoff_ts].copy()
    return base_df, ltr_df


def classify_user_activity_tier(prior_count: int) -> str:
    """Categorize a shopper by strictly historical prior event count."""
    if prior_count <= 0:
        return "Cold (0 Prior)"
    if prior_count <= 2:
        return "Light (1-2 Prior)"
    if prior_count <= 9:
        return "Warm (3-9 Prior)"
    return "Heavy (10+ Prior)"


def build_item_popularity_tiers(item_hist_counts: np.ndarray) -> np.ndarray:
    """Classify each item_idx into Cold, Long-Tail, Mid-Tail, or Head based on history counts."""
    n_items = len(item_hist_counts)
    tiers = np.full(n_items, "Zero-History Cold", dtype=object)
    pos_idx = np.flatnonzero(item_hist_counts > 0)
    if pos_idx.size == 0:
        return tiers

    pos_counts = item_hist_counts[pos_idx]
    p50 = float(np.percentile(pos_counts, 50))
    p90 = float(np.percentile(pos_counts, 90))

    for idx in pos_idx:
        c = float(item_hist_counts[idx])
        if c >= p90 and c > p50:
            tiers[idx] = "Head (Top 10%)"
        elif c > p50:
            tiers[idx] = "Mid-Tail (50-90%)"
        else:
            tiers[idx] = "Long-Tail (Bottom 50%)"
    return tiers

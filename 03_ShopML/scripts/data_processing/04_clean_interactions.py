# ==============================================================================
# FILE: scripts/data_processing/04_clean_interactions.py
# PURPOSE: Clean raw e-commerce events, remove returns/admin SKUs/dissatisfied
#          ratings, collapse same-session duplicates, and separate active
#          k-core evaluation shoppers from 1-2 event cold-start shoppers
# ==============================================================================

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    CLEANED_EVENTS_PARQUET,
    COLD_START_INTERACTIONS_PARQUET,
    EVENT_VALUE_COL,
    PHASE_CONFIG,
    RETAIL_NON_PRODUCT_CODES,
    STAGING_INTERACTIONS_PARQUET,
    ensure_project_dirs,
    phase_log_stem,
)
from scripts.utils.logging_setup import log_row_count_diff
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner


def main() -> None:
    t0 = time.perf_counter()
    ensure_project_dirs()
    logger = get_file_logger("04_clean_interactions", phase_log_stem("04_clean_interactions"))

    if not STAGING_INTERACTIONS_PARQUET.exists():
        raise FileNotFoundError(
            f"Missing {STAGING_INTERACTIONS_PARQUET}. Run 02_load_data.py first."
        )

    print_banner(
        "03_ShopML: Interaction Hygiene & Cold-Start Separation",
        [
            f"Active Phase          : {PHASE_CONFIG['name']}",
            f"Min User Interactions : {PHASE_CONFIG['min_user_interactions']}",
            f"Min Item Interactions : {PHASE_CONFIG['min_item_interactions']}",
        ],
    )

    df = pd.read_parquet(STAGING_INTERACTIONS_PARQUET)
    initial_rows = len(df)

    # Step 1: Drop missing product IDs or timestamps
    n0 = len(df)
    df = df.dropna(subset=["raw_item_id", "timestamp"]).copy()
    df["raw_item_id"] = df["raw_item_id"].astype(str).str.strip()
    df = df.loc[df["raw_item_id"] != ""].copy()
    log_row_count_diff(logger, n0, len(df), "drop_missing_item_or_timestamp")

    # Step 2: Phase-specific transaction/review filtering
    if PHASE_CONFIG["interaction_kind"] == "implicit_purchase":
        n1 = len(df)
        cancel_mask = df["invoice_id"].astype(str).str.upper().str.startswith("C")
        df = df.loc[~cancel_mask].copy()
        log_row_count_diff(logger, n1, len(df), "exclude_cancellation_invoices")

        n2 = len(df)
        df = df.loc[
            (df["quantity"].fillna(0) > 0)
            & (df["quantity"].fillna(0) <= 10_000)
            & (df["unit_price"].fillna(0) > 0.01)
            & (df["unit_price"].fillna(0) <= 5_000.0)
        ].copy()
        log_row_count_diff(logger, n2, len(df), "enforce_positive_quantity_and_price")

        n3 = len(df)
        admin_mask = df["raw_item_id"].isin(RETAIL_NON_PRODUCT_CODES) | (
            df["raw_item_id"].str.len() < 2
        )
        df = df.loc[~admin_mask].copy()
        log_row_count_diff(logger, n3, len(df), "remove_admin_and_postage_skus")
    else:
        n1 = len(df)
        # Keep positive/satisfactory ratings (>= 3.0) so recommendations represent positive utility
        df = df.loc[(df["rating"].fillna(0) >= 3.0) & (df["rating"].fillna(0) <= 5.0)].copy()
        log_row_count_diff(logger, n1, len(df), "retain_positive_ratings_ge_3")

    # Step 3: Require identified user_id for user-level tracking
    n_ident = len(df)
    df = df.dropna(subset=["raw_user_id"]).copy()
    df["raw_user_id"] = df["raw_user_id"].astype(str).str.strip()
    df = df.loc[df["raw_user_id"] != ""].copy()
    log_row_count_diff(logger, n_ident, len(df), "require_identified_user_id")

    # Step 4: Collapse same-basket / same-day duplicate line items while preserving distinct repeat dates
    n_dup = len(df)
    df = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    df["event_day"] = df["timestamp"].dt.floor("D")

    if PHASE_CONFIG["interaction_kind"] == "implicit_purchase":
        df = (
            df.groupby(
                ["raw_user_id", "raw_item_id", "invoice_id"],
                as_index=False,
                sort=False,
            )
            .agg(
                {
                    "title": "first",
                    "quantity": "sum",
                    "unit_price": "median",
                    "rating": "first",
                    "verified_purchase": "first",
                    "helpful_vote": "max",
                    "timestamp": "min",
                    "country": "first",
                }
            )
        )
        line_spend = df["quantity"].clip(lower=1.0, upper=250.0) * df["unit_price"].clip(lower=0.05)
        df[EVENT_VALUE_COL] = np.log1p(line_spend).astype(np.float32)
    else:
        df = df.drop_duplicates(
            subset=["raw_user_id", "raw_item_id", "event_day"],
            keep="last",
        ).drop(columns=["event_day"])
        # Rating confidence: 3->1.0, 4->2.0, 5->3.0 plus verified purchase bonus
        rating_w = (df["rating"].astype(float) - 2.0).clip(lower=1.0, upper=3.0)
        ver_bonus = np.where(df["verified_purchase"].fillna(False), 0.35, 0.0)
        df[EVENT_VALUE_COL] = (rating_w + ver_bonus).astype(np.float32)

    df = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    log_row_count_diff(logger, n_dup, len(df), "collapse_same_session_duplicates")

    # Step 5: Iterative active k-core vs. cold-start cohort separation
    min_u = int(PHASE_CONFIG["min_user_interactions"])
    min_i = int(PHASE_CONFIG["min_item_interactions"])

    active_df = df.copy()
    for _pass in range(3):
        i_counts = active_df["raw_item_id"].value_counts()
        valid_items = set(i_counts.loc[i_counts >= min_i].index)
        active_df = active_df.loc[active_df["raw_item_id"].isin(valid_items)]

        u_counts = active_df["raw_user_id"].value_counts()
        valid_users = set(u_counts.loc[u_counts >= min_u].index)
        active_df = active_df.loc[active_df["raw_user_id"].isin(valid_users)]

    active_df = active_df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    active_users_set = set(active_df["raw_user_id"].unique())
    cold_df = df.loc[~df["raw_user_id"].isin(active_users_set)].copy()
    cold_df = cold_df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)

    log_row_count_diff(logger, len(df), len(active_df), "extract_active_evaluation_core")
    logger.info(
        "Cold-start shopper holdout retained %d events across %d light/singleton users",
        len(cold_df),
        cold_df["raw_user_id"].nunique(),
    )

    active_df.to_parquet(CLEANED_EVENTS_PARQUET, index=False)
    cold_df.to_parquet(COLD_START_INTERACTIONS_PARQUET, index=False)

    table = make_table(
        f"Cleaned Interaction Cohorts (Phase {ACTIVE_PHASE})",
        [
            ("Cohort", "left", "bold white"),
            ("Events", "right", "cyan"),
            ("Unique Users", "right", "green"),
            ("Unique Products", "right", "yellow"),
        ],
    )
    table.add_row(
        "Raw Staging Input",
        f"{initial_rows:,}",
        "-",
        "-",
    )
    table.add_row(
        f"Active Core (Users >= {min_u}, Items >= {min_i})",
        f"{len(active_df):,}",
        f"{active_df['raw_user_id'].nunique():,}",
        f"{active_df['raw_item_id'].nunique():,}",
    )
    table.add_row(
        f"Cold-Start Shoppers (1 to {min_u - 1} Events)",
        f"{len(cold_df):,}",
        f"{cold_df['raw_user_id'].nunique():,}",
        f"{cold_df['raw_item_id'].nunique():,}",
    )
    console.print(table)
    console.print(f"[dim]Cleaning completed in {time.perf_counter() - t0:.1f}s.[/dim]")


if __name__ == "__main__":
    main()

# ==============================================================================
# FILE: scripts/data_processing/05_build_interaction_tables.py
# PURPOSE: Build canonical indexed users, items (active + zero-history cold
#          catalog items), and chronological interactions Parquet tables
# ==============================================================================

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, cast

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
    INTERACTIONS_CLEAN_PARQUET,
    ITEM_ID_COL,
    ITEM_IDX_COL,
    ITEMS_CLEAN_PARQUET,
    PHASE_CONFIG,
    RANDOM_SEED,
    RETAIL_NON_PRODUCT_CODES,
    STAGING_ITEMS_PARQUET,
    TIMESTAMP_COL,
    USER_ID_COL,
    USER_IDX_COL,
    USERS_CLEAN_PARQUET,
    ensure_project_dirs,
    phase_log_stem,
)
from scripts.utils.logging_setup import log_dataframe_summary
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner


def main() -> None:
    t0 = time.perf_counter()
    ensure_project_dirs()
    logger = get_file_logger(
        "05_build_interaction_tables",
        phase_log_stem("05_build_interaction_tables"),
    )

    for p in (CLEANED_EVENTS_PARQUET, STAGING_ITEMS_PARQUET):
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}. Run 04_clean_interactions.py first.")

    print_banner(
        "03_ShopML: Canonical Users, Catalog & Interactions Builder",
        [
            f"Active Phase : {PHASE_CONFIG['name']}",
            f"Output Dir   : {INTERACTIONS_CLEAN_PARQUET.parent.relative_to(PROJECT_ROOT)}",
        ],
    )

    active_df = pd.read_parquet(CLEANED_EVENTS_PARQUET)
    staging_items = pd.read_parquet(STAGING_ITEMS_PARQUET).drop_duplicates(
        subset=["raw_item_id"], keep="first"
    )

    # 1. Build canonical USERS table (0 .. N_users - 1)
    user_stats = (
        active_df.groupby("raw_user_id", as_index=False)
        .agg(
            country_or_segment=("country", "first"),
            total_clean_events=("raw_item_id", "count"),
            unique_items_interacted=("raw_item_id", "nunique"),
            first_event_utc=("timestamp", "min"),
            last_event_utc=("timestamp", "max"),
        )
        .sort_values("raw_user_id")
        .reset_index(drop=True)
    )
    user_stats[USER_IDX_COL] = np.arange(len(user_stats), dtype=np.int32)
    user_stats = user_stats.rename(columns={"raw_user_id": USER_ID_COL})
    users_df = user_stats[
        [
            USER_IDX_COL,
            USER_ID_COL,
            "country_or_segment",
            "total_clean_events",
            "unique_items_interacted",
            "first_event_utc",
            "last_event_utc",
        ]
    ].copy()

    # 2. Build canonical ITEMS table: active core items first, followed by cold catalog items
    active_item_ids = sorted(active_df["raw_item_id"].unique().tolist())
    active_item_set = set(active_item_ids)

    active_items_meta = staging_items.loc[staging_items["raw_item_id"].isin(active_item_ids)].copy()

    # Ensure every active item appears even if absent from external metadata file
    missing_from_meta = sorted(active_item_set - set(active_items_meta["raw_item_id"].tolist()))
    if missing_from_meta:
        fallback_titles = (
            active_df.loc[active_df["raw_item_id"].isin(missing_from_meta)]
            .groupby("raw_item_id")["title"]
            .first()
        )
        fallback_prices = (
            active_df.loc[active_df["raw_item_id"].isin(missing_from_meta)]
            .groupby("raw_item_id")["unit_price"]
            .median()
        )
        extra_df = pd.DataFrame({"raw_item_id": missing_from_meta})
        extra_df["title"] = extra_df["raw_item_id"].map(fallback_titles).fillna("Catalog Product")
        extra_df["brand_or_store"] = "Marketplace Seller"
        extra_df["category"] = str(PHASE_CONFIG.get("default_category", "General"))
        extra_df["description_text"] = extra_df["title"]
        extra_df["unit_price"] = extra_df["raw_item_id"].map(fallback_prices)
        extra_df["avg_catalog_rating"] = np.nan
        extra_df["catalog_rating_count"] = 0
        active_items_meta = pd.concat([active_items_meta, extra_df], ignore_index=True)

    active_items_meta = active_items_meta.sort_values("raw_item_id").reset_index(drop=True)
    active_items_meta["is_cold_catalog_item"] = False

    # Sample clean zero-history cold catalog items for new-product cold-start discovery
    cold_candidates = staging_items.loc[
        (~staging_items["raw_item_id"].isin(active_item_ids))
        & (~staging_items["raw_item_id"].isin(list(RETAIL_NON_PRODUCT_CODES)))
        & (staging_items["title"].fillna("").str.len() >= 6)
    ].copy()
    cold_cap = int(PHASE_CONFIG["cold_catalog_sample_cap"])
    if len(cold_candidates) > cold_cap:
        cold_candidates = cold_candidates.sample(
            n=cold_cap,
            random_state=RANDOM_SEED,
        ).sort_values("raw_item_id")
    else:
        cold_candidates = cold_candidates.sort_values("raw_item_id")
    cold_candidates["is_cold_catalog_item"] = True

    items_df = pd.concat([active_items_meta, cold_candidates], ignore_index=True)
    items_df[ITEM_IDX_COL] = np.arange(len(items_df), dtype=np.int32)
    items_df = items_df.rename(columns={"raw_item_id": ITEM_ID_COL})
    items_df["title"] = items_df["title"].fillna("Untitled Product").astype(str)
    items_df["brand_or_store"] = items_df["brand_or_store"].fillna("Unknown Brand").astype(str)
    items_df["category"] = items_df["category"].fillna("General").astype(str)
    items_df["description_text"] = items_df["description_text"].fillna(items_df["title"]).astype(str)

    items_df = items_df[
        [
            ITEM_IDX_COL,
            ITEM_ID_COL,
            "title",
            "brand_or_store",
            "category",
            "description_text",
            "unit_price",
            "avg_catalog_rating",
            "catalog_rating_count",
            "is_cold_catalog_item",
        ]
    ].copy()

    # 3. Map contiguous user_idx and item_idx onto canonical chronological interactions
    user_to_idx = dict(zip(users_df[USER_ID_COL], users_df[USER_IDX_COL]))
    item_to_idx = dict(zip(items_df[ITEM_ID_COL], items_df[ITEM_IDX_COL]))

    inter_df = active_df.rename(
        columns={
            "raw_user_id": USER_ID_COL,
            "raw_item_id": ITEM_ID_COL,
            "invoice_id": "session_or_basket_id",
            "quantity": "raw_quantity",
        }
    ).copy()
    inter_df[USER_IDX_COL] = inter_df[USER_ID_COL].map(cast(Any, user_to_idx)).astype(np.int32)
    inter_df[ITEM_IDX_COL] = inter_df[ITEM_ID_COL].map(cast(Any, item_to_idx)).astype(np.int32)
    inter_df = inter_df.sort_values(
        [TIMESTAMP_COL, USER_IDX_COL, ITEM_IDX_COL],
        kind="mergesort",
    ).reset_index(drop=True)
    inter_df["interaction_id"] = np.arange(len(inter_df), dtype=np.int64)

    inter_df = cast(
        pd.DataFrame,
        inter_df[
            [
                "interaction_id",
                USER_IDX_COL,
                ITEM_IDX_COL,
                USER_ID_COL,
                ITEM_ID_COL,
                "session_or_basket_id",
                TIMESTAMP_COL,
                EVENT_VALUE_COL,
                "raw_quantity",
                "unit_price",
                "rating",
                "verified_purchase",
            ]
        ].copy(),
    )

    # Enrich cold-start user table with mapped item_idx where available
    if COLD_START_INTERACTIONS_PARQUET.exists():
        cold_df = pd.read_parquet(COLD_START_INTERACTIONS_PARQUET)
        cold_df[ITEM_IDX_COL] = cold_df["raw_item_id"].map(cast(Any, item_to_idx)).fillna(-1).astype(np.int32)
        cold_df.to_parquet(COLD_START_INTERACTIONS_PARQUET, index=False)

    users_df.to_parquet(USERS_CLEAN_PARQUET, index=False)
    items_df.to_parquet(ITEMS_CLEAN_PARQUET, index=False)
    inter_df.to_parquet(INTERACTIONS_CLEAN_PARQUET, index=False)

    log_dataframe_summary(logger, users_df, "users_clean")
    log_dataframe_summary(logger, items_df, "items_clean")
    log_dataframe_summary(logger, inter_df, "interactions_clean")

    n_active_items = int(np.sum(~np.asarray(items_df["is_cold_catalog_item"], dtype=bool)))
    n_cold_items = int(np.sum(np.asarray(items_df["is_cold_catalog_item"], dtype=bool)))
    repeat_pairs = len(inter_df) - len(inter_df.drop_duplicates(subset=[USER_IDX_COL, ITEM_IDX_COL]))
    repeat_share_pct = (repeat_pairs / max(1, len(inter_df))) * 100.0

    table = make_table(
        f"Canonical Processed Tables (Phase {ACTIVE_PHASE})",
        [
            ("Table", "left", "bold white"),
            ("Rows", "right", "cyan"),
            ("Key Detail", "left", "green"),
        ],
    )
    table.add_row(
        "users_clean",
        f"{len(users_df):,}",
        f"Median {int(np.median(np.asarray(users_df['total_clean_events'], dtype=np.float64)))} events/user",
    )
    table.add_row(
        "items_clean",
        f"{len(items_df):,}",
        f"{n_active_items:,} active + {n_cold_items:,} cold catalog items",
    )
    table.add_row(
        "interactions_clean",
        f"{len(inter_df):,}",
        f"Repeat user-item share: {repeat_share_pct:.2f}%",
    )
    console.print(table)
    console.print(f"[dim]Canonical tables built in {time.perf_counter() - t0:.1f}s.[/dim]")


if __name__ == "__main__":
    main()

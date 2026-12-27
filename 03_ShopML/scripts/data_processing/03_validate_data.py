# ==============================================================================
# FILE: scripts/data_processing/03_validate_data.py
# PURPOSE: Schema, timestamp, price/quantity, cancellation, duplicate, sparsity,
#          and cold-start audit generating data_validation_report_phase{1|2}.md
# ==============================================================================

from __future__ import annotations

import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    PHASE_CONFIG,
    RETAIL_NON_PRODUCT_CODES,
    STAGING_INTERACTIONS_PARQUET,
    STAGING_ITEMS_PARQUET,
    VALIDATION_AUDIT_JSON,
    VALIDATION_REPORT_MD,
    ensure_project_dirs,
    phase_log_stem,
)
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner


def compute_gini(counts: np.ndarray) -> float:
    """Compute Gini concentration coefficient (0 = uniform, 1 = extreme concentration)."""
    arr = np.asarray(counts, dtype=np.float64)
    arr = arr[arr > 0]
    if arr.size <= 1:
        return 0.0
    arr = np.sort(arr)
    n = arr.size
    cum = np.cumsum(arr)
    return float((n + 1.0 - 2.0 * np.sum(cum) / cum[-1]) / n)


def main() -> None:
    t0 = time.perf_counter()
    ensure_project_dirs()
    logger = get_file_logger("03_validate_data", phase_log_stem("03_validate_data"))

    if not STAGING_INTERACTIONS_PARQUET.exists() or not STAGING_ITEMS_PARQUET.exists():
        raise FileNotFoundError(
            "Missing staging Parquet files. Run scripts/data_processing/02_load_data.py first."
        )

    print_banner(
        "03_ShopML: Data Quality, Sparsity & Cold-Start Audit",
        [
            f"Active Phase : {PHASE_CONFIG['name']}",
            f"Audit Report : {VALIDATION_REPORT_MD.relative_to(PROJECT_ROOT)}",
        ],
    )

    inter_df = pd.read_parquet(STAGING_INTERACTIONS_PARQUET)
    items_df = pd.read_parquet(STAGING_ITEMS_PARQUET)

    total_rows = len(inter_df)
    missing_user_rows = int(np.sum(inter_df["raw_user_id"].isna().to_numpy()))
    missing_item_rows = int(np.sum(inter_df["raw_item_id"].isna().to_numpy()))
    missing_ts_rows = int(np.sum(inter_df["timestamp"].isna().to_numpy()))

    valid_ts = inter_df["timestamp"].dropna()
    ts_min = valid_ts.min().strftime("%Y-%m-%d %H:%M UTC") if len(valid_ts) else "N/A"
    ts_max = valid_ts.max().strftime("%Y-%m-%d %H:%M UTC") if len(valid_ts) else "N/A"

    identified = inter_df.dropna(subset=["raw_user_id", "raw_item_id", "timestamp"])
    n_raw_users = int(pd.Series(identified["raw_user_id"]).nunique())
    n_raw_items_interacted = int(pd.Series(identified["raw_item_id"]).nunique())
    n_catalog_items = int(pd.Series(items_df["raw_item_id"]).nunique())

    # Exact duplicate user-item-timestamp rows
    exact_dups = int(np.sum(identified.duplicated(subset=["raw_user_id", "raw_item_id", "timestamp"]).to_numpy()))

    # Phase-specific anomaly counts
    cancel_rows = int(np.sum(inter_df["invoice_id"].astype(str).str.startswith("C").to_numpy()))
    non_pos_qty_rows = int(np.sum((inter_df["quantity"].fillna(0) <= 0).to_numpy()))
    non_pos_price_rows = int(np.sum((inter_df["unit_price"].fillna(0) <= 0).to_numpy()))
    admin_sku_rows = int(np.sum(inter_df["raw_item_id"].isin(list(RETAIL_NON_PRODUCT_CODES)).to_numpy()))

    low_rating_rows = 0
    verified_share_pct = 100.0
    if PHASE_CONFIG["interaction_kind"] == "explicit_and_implicit_review":
        low_rating_rows = int(np.sum((inter_df["rating"].fillna(0) < 3.0).to_numpy()))
        verified_share_pct = round(float(np.mean(inter_df["verified_purchase"].to_numpy(dtype=float)) * 100.0), 2)

    # Sparsity & cold-start metrics on identified positive events
    user_counts = identified.groupby("raw_user_id")["raw_item_id"].count().to_numpy()
    item_counts = identified.groupby("raw_item_id")["raw_user_id"].count().to_numpy()
    unique_pairs = int(identified.drop_duplicates(subset=["raw_user_id", "raw_item_id"]).shape[0])

    matrix_capacity = max(1, n_raw_users * max(n_raw_items_interacted, n_catalog_items))
    sparsity_pct = (1.0 - (unique_pairs / matrix_capacity)) * 100.0
    singleton_users_pct = (
        float(np.mean(user_counts == 1) * 100.0) if user_counts.size > 0 else 0.0
    )
    under3_users_pct = (
        float(np.mean(user_counts < 3) * 100.0) if user_counts.size > 0 else 0.0
    )
    item_gini = compute_gini(item_counts)

    sorted_items = np.sort(item_counts)[::-1]
    top10_n = max(1, round(0.10 * len(sorted_items)))
    top10_item_share_pct = (
        float(sorted_items[:top10_n].sum() / max(1, sorted_items.sum()) * 100.0)
        if len(sorted_items) > 0
        else 0.0
    )

    catalog_price_coverage_pct = round(float(np.mean(items_df["unit_price"].notna().to_numpy(dtype=float)) * 100.0), 2)
    catalog_text_coverage_pct = round(
        float(np.mean((items_df["description_text"].fillna("").str.len() >= 8).to_numpy(dtype=float)) * 100.0), 2
    )
    zero_history_catalog_items = max(0, n_catalog_items - n_raw_items_interacted)

    audit: dict[str, Any] = {
        "phase": ACTIVE_PHASE,
        "phase_name": PHASE_CONFIG["name"],
        "dataset_name": PHASE_CONFIG["dataset_name"],
        "license": PHASE_CONFIG["license"],
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "total_raw_rows": total_rows,
        "timestamp_min_utc": ts_min,
        "timestamp_max_utc": ts_max,
        "identified_raw_users": n_raw_users,
        "interacted_raw_items": n_raw_items_interacted,
        "catalog_items_total": n_catalog_items,
        "zero_history_catalog_items": zero_history_catalog_items,
        "unique_user_item_pairs": unique_pairs,
        "matrix_sparsity_pct": round(sparsity_pct, 5),
        "missing_user_id_rows": missing_user_rows,
        "missing_item_id_rows": missing_item_rows,
        "missing_timestamp_rows": missing_ts_rows,
        "exact_duplicate_rows": exact_dups,
        "cancellation_invoice_rows": cancel_rows,
        "non_positive_quantity_rows": non_pos_qty_rows,
        "non_positive_or_missing_price_rows": non_pos_price_rows,
        "admin_non_product_sku_rows": admin_sku_rows,
        "dissatisfied_low_rating_rows_lt3": low_rating_rows,
        "verified_purchase_share_pct": verified_share_pct,
        "singleton_1_event_users_pct": round(singleton_users_pct, 2),
        "light_lt3_event_users_pct": round(under3_users_pct, 2),
        "item_popularity_gini": round(item_gini, 4),
        "top_10pct_items_interaction_share_pct": round(top10_item_share_pct, 2),
        "catalog_price_coverage_pct": catalog_price_coverage_pct,
        "catalog_text_coverage_pct": catalog_text_coverage_pct,
    }
    VALIDATION_AUDIT_JSON.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    md_lines = [
        f"# Data Validation and Sparsity Report: {PHASE_CONFIG['name']}",
        "",
        "## 1. Provenance and Scope",
        "",
        f"- Dataset: {PHASE_CONFIG['dataset_name']}",
        f"- License: {PHASE_CONFIG['license']}",
        f"- Observation Window: {ts_min} to {ts_max}",
        f"- Generated UTC: {audit['generated_at_utc']}",
        "",
        "## 2. Raw Scale and Matrix Sparsity",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Raw Interaction Rows | {total_rows:,} |",
        f"| Identified Unique Users | {n_raw_users:,} |",
        f"| Interacted Unique Products | {n_raw_items_interacted:,} |",
        f"| Full Catalog Products | {n_catalog_items:,} |",
        f"| Zero-History Cold Catalog Products | {zero_history_catalog_items:,} |",
        f"| Unique User-Product Pairs | {unique_pairs:,} |",
        f"| User-Product Matrix Sparsity | {sparsity_pct:.4f}% |",
        f"| Item Popularity Gini Concentration | {item_gini:.4f} |",
        f"| Top 10% Products Share of Volume | {top10_item_share_pct:.2f}% |",
        "",
        "## 3. Data Hygiene and Cold-Start Profile",
        "",
        "| Audit Check | Count or Share | Cleaning Policy |",
        "|---|---:|---|",
        f"| Missing User ID (Guest Sessions) | {missing_user_rows:,} | Separate from personalized user ID core |",
        f"| Missing Product ID or Timestamp | {missing_item_rows + missing_ts_rows:,} | Drop incomplete event keys |",
        f"| Exact Duplicate User-Item-Timestamp | {exact_dups:,} | Collapse duplicate event rows |",
        f"| Cancellation Invoices (Prefix C) | {cancel_rows:,} | Exclude returns from positive intent |",
        f"| Non-Positive Quantity Rows | {non_pos_qty_rows:,} | Exclude adjustments and reversals |",
        f"| Administrative Non-Product SKUs | {admin_sku_rows:,} | Exclude postage, fees, and manual adjustments |",
        f"| Low Ratings Below 3 Stars | {low_rating_rows:,} | Exclude dissatisfied reviews from positive targets |",
        f"| Singleton Users (1 Event Only) | {singleton_users_pct:.2f}% | Route to Cold-Start User Audit table |",
        f"| Users With Fewer Than 3 Events | {under3_users_pct:.2f}% | Route to Cold-Start User Audit table |",
        f"| Catalog Text Metadata Coverage | {catalog_text_coverage_pct:.2f}% | Used by TF-IDF and SVD content models |",
        f"| Catalog Price Metadata Coverage | {catalog_price_coverage_pct:.2f}% | Impute missing tier medians on Train only |",
        "",
    ]
    VALIDATION_REPORT_MD.write_text("\n".join(md_lines), encoding="utf-8")
    logger.info("Saved validation report to %s", VALIDATION_REPORT_MD)

    table = make_table(
        f"Data Quality & Sparsity Audit (Phase {ACTIVE_PHASE})",
        [
            ("Check", "left", "bold white"),
            ("Measured Value", "right", "cyan"),
        ],
    )
    table.add_row("Total Raw Rows", f"{total_rows:,}")
    table.add_row("Observation Window", f"{ts_min[:10]} to {ts_max[:10]}")
    table.add_row("Identified Users", f"{n_raw_users:,}")
    table.add_row("Catalog Products", f"{n_catalog_items:,}")
    table.add_row("Matrix Sparsity", f"{sparsity_pct:.4f}%")
    table.add_row("Item Popularity Gini", f"{item_gini:.4f}")
    table.add_row("Top 10% Items Volume Share", f"{top10_item_share_pct:.2f}%")
    table.add_row("Users With <3 Events (Cold Cohort)", f"{under3_users_pct:.2f}%")
    console.print(table)
    console.print(f"[dim]Validation audit completed in {time.perf_counter() - t0:.1f}s.[/dim]")


if __name__ == "__main__":
    main()

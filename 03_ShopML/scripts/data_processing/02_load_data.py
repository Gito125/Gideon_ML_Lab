# ==============================================================================
# FILE: scripts/data_processing/02_load_data.py
# PURPOSE: Parse raw archives (UCI Online Retail II Excel/CSV zip or UCSD Amazon
#          2023 gzipped JSONL) into standardized staging Parquet tables
# ==============================================================================

from __future__ import annotations

import gzip
import json
import re
import sys
import time
import zipfile
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    PHASE_CONFIG,
    RAW_PHASE_DIR,
    STAGING_INTERACTIONS_PARQUET,
    STAGING_ITEMS_PARQUET,
    ensure_project_dirs,
    phase_log_stem,
)
from scripts.utils.logging_setup import log_dataframe_summary
from scripts.utils.terminal_ui import (
    console,
    get_file_logger,
    make_progress,
    make_table,
    print_banner,
)

_PRICE_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)")


def _parse_price(raw_val: Any) -> float:
    """Extract a clean positive float price or NaN from noisy strings/floats."""
    if raw_val is None:
        return float("nan")
    if isinstance(raw_val, (int, float)):
        val = float(raw_val)
        return val if np.isfinite(val) and 0.0 < val < 50_000.0 else float("nan")
    text = str(raw_val).strip().replace(",", "")
    if not text or text.lower() in {"none", "nan", ""}:
        return float("nan")
    match = _PRICE_RE.search(text)
    if not match:
        return float("nan")
    val = float(match.group(1))
    return val if 0.0 < val < 50_000.0 else float("nan")


def _load_phase1_uci_retail(logger: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load UCI Online Retail II zip into standardized staging interactions & items."""
    zip_path = RAW_PHASE_DIR / "online_retail_ii.zip"
    if not zip_path.exists():
        raise FileNotFoundError(
            f"Missing {zip_path}. Run scripts/data_processing/01_download_data.py first."
        )

    frames: list[pd.DataFrame] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        logger.info("Archive %s members: %s", zip_path.name, names)
        xlsx_members = [n for n in names if n.lower().endswith(".xlsx")]
        csv_members = [n for n in names if n.lower().endswith(".csv")]

        if xlsx_members:
            member = xlsx_members[0]
            raw_bytes = zf.read(member)
            workbook = pd.ExcelFile(BytesIO(raw_bytes), engine="openpyxl")
            with make_progress() as progress:
                task_id = progress.add_task(
                    "Reading Retail II sheets",
                    total=len(workbook.sheet_names),
                )
                for sheet_name in workbook.sheet_names:
                    df_sheet = pd.read_excel(workbook, sheet_name=sheet_name)
                    df_sheet["source_sheet"] = str(sheet_name)
                    frames.append(df_sheet)
                    progress.advance(task_id, 1)
        elif csv_members:
            for member in csv_members:
                df_csv = pd.read_csv(BytesIO(zf.read(member)), encoding="latin1")
                df_csv["source_sheet"] = member
                frames.append(df_csv)
        else:
            raise RuntimeError(f"No .xlsx or .csv file found inside {zip_path}: {names}")

    raw_df = pd.concat(frames, ignore_index=True)
    col_map = {
        "Invoice": "invoice_id",
        "InvoiceNo": "invoice_id",
        "StockCode": "raw_item_id",
        "Description": "title",
        "Quantity": "quantity",
        "InvoiceDate": "timestamp",
        "Price": "unit_price",
        "UnitPrice": "unit_price",
        "Customer ID": "raw_user_id",
        "CustomerID": "raw_user_id",
        "Country": "country",
    }
    raw_df = raw_df.rename(columns={k: v for k, v in col_map.items() if k in raw_df.columns})

    # Normalize data types cleanly for Parquet staging
    raw_df["invoice_id"] = raw_df["invoice_id"].astype(str).str.strip()
    raw_df["raw_item_id"] = raw_df["raw_item_id"].astype(str).str.strip().str.upper()
    raw_df["title"] = (
        raw_df["title"]
        .fillna("")
        .astype(str)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    raw_df["quantity"] = pd.to_numeric(raw_df["quantity"], errors="coerce")
    raw_df["unit_price"] = pd.to_numeric(raw_df["unit_price"], errors="coerce")
    raw_df["timestamp"] = pd.to_datetime(raw_df["timestamp"], errors="coerce", utc=True)

    user_num = pd.Series(pd.to_numeric(raw_df["raw_user_id"], errors="coerce"))
    raw_df["raw_user_id"] = np.where(
        user_num.notna().to_numpy(dtype=bool),
        ("CUST-" + user_num.fillna(-1).astype(np.int64).astype(str)).to_numpy(dtype=object),
        np.full(len(raw_df), None, dtype=object),
    )
    raw_df["country"] = raw_df["country"].fillna("Unknown").astype(str).str.strip()
    raw_df["rating"] = np.nan
    raw_df["verified_purchase"] = True
    raw_df["helpful_vote"] = 0

    interactions_df = cast(
        pd.DataFrame,
        raw_df[
            [
                "invoice_id",
                "raw_user_id",
                "raw_item_id",
                "title",
                "quantity",
                "unit_price",
                "rating",
                "verified_purchase",
                "helpful_vote",
                "timestamp",
                "country",
                "source_sheet",
            ]
        ].copy(),
    )

    # Build item catalog summary from valid positive-price descriptions
    pos_mask = interactions_df["unit_price"] > 0
    valid_titles = interactions_df.loc[interactions_df["title"].astype(str).str.len() > 1]
    title_mode = (
        valid_titles.groupby("raw_item_id")["title"]
        .agg(lambda s: s.value_counts().index[0] if len(s) > 0 else "Untitled Retail Item")
    )
    median_price = interactions_df.loc[pos_mask].groupby("raw_item_id")["unit_price"].median()

    all_items = pd.Index(pd.Series(interactions_df["raw_item_id"]).dropna().unique(), name="raw_item_id")
    items_df = pd.DataFrame({"raw_item_id": all_items})
    items_df["title"] = items_df["raw_item_id"].map(title_mode).fillna("Untitled Retail Item")
    items_df["brand_or_store"] = "UK Specialty Giftware"
    # Derive clean department keyword from uppercase retail description tokens
    items_df["category"] = (
        items_df["title"]
        .str.extract(r"\b(BAG|MUG|BOX|HOLDER|LIGHT|HEART|CLOCK|SIGN|CAKE|BOTTLE|FRAME|CARD|TIN|SET|WRAP)\b")[0]
        .fillna("HOMEWARE & GIFTS")
        .str.title()
    )
    items_df["description_text"] = items_df["title"] + " | Category: " + items_df["category"]
    items_df["unit_price"] = items_df["raw_item_id"].map(median_price)
    items_df["avg_catalog_rating"] = np.nan
    items_df["catalog_rating_count"] = 0

    return interactions_df, items_df


def _load_ucsd_amazon_jsonl(logger: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stream UCSD Amazon Reviews 2023 interactions & catalog metadata with optional year window."""
    reviews_name = str(PHASE_CONFIG["reviews_filename"])
    meta_name = str(PHASE_CONFIG["meta_filename"])
    default_cat = str(PHASE_CONFIG.get("default_category", "Marketplace"))
    min_year = PHASE_CONFIG.get("min_year")
    max_year = PHASE_CONFIG.get("max_year")

    min_ms: float | None = (
        datetime(int(min_year), 1, 1, 0, 0, 0, tzinfo=UTC).timestamp() * 1000.0
        if min_year is not None
        else None
    )
    max_ms: float | None = (
        datetime(int(max_year), 12, 31, 23, 59, 59, tzinfo=UTC).timestamp() * 1000.0
        if max_year is not None
        else None
    )

    reviews_gz = RAW_PHASE_DIR / reviews_name
    meta_gz = RAW_PHASE_DIR / meta_name
    for p in (reviews_gz, meta_gz):
        if not p.exists():
            raise FileNotFoundError(
                f"Missing {p}. Run scripts/data_processing/01_download_data.py first."
            )

    review_rows: list[dict[str, Any]] = []
    skipped_window = 0
    total_streamed = 0
    with make_progress() as progress:
        t_rev = progress.add_task(f"Streaming {reviews_name[:22]}", total=None)
        with gzip.open(reviews_gz, "rt", encoding="utf-8", errors="replace") as fh:
            for idx, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                total_streamed += 1
                obj = json.loads(line)
                ts_raw = obj.get("timestamp")
                if ts_raw is not None and (min_ms is not None or max_ms is not None):
                    try:
                        ts_val = float(ts_raw)
                        ts_ms_val = ts_val if ts_val > 1e11 else ts_val * 1000.0
                        if (min_ms is not None and ts_ms_val < min_ms) or (
                            max_ms is not None and ts_ms_val > max_ms
                        ):
                            skipped_window += 1
                            continue
                    except (TypeError, ValueError):
                        pass

                item_id = str(obj.get("parent_asin") or obj.get("asin") or "").strip()
                user_id = str(obj.get("user_id") or "").strip()
                review_rows.append(
                    {
                        "invoice_id": f"REV-{idx:07d}",
                        "raw_user_id": user_id if user_id else None,
                        "raw_item_id": item_id if item_id else None,
                        "title": str(obj.get("title") or "").strip()[:140],
                        "quantity": 1.0,
                        "unit_price": np.nan,
                        "rating": float(obj["rating"]) if obj.get("rating") is not None else np.nan,
                        "verified_purchase": bool(obj.get("verified_purchase", False)),
                        "helpful_vote": int(obj.get("helpful_vote") or 0),
                        "ts_raw": ts_raw,
                        "country": "US Marketplace",
                        "source_sheet": reviews_name,
                    }
                )
                if idx % 100_000 == 0:
                    progress.update(t_rev, completed=idx)

    if skipped_window > 0:
        logger.info(
            "Applied year window [%s..%s]: streamed=%d | kept=%d | skipped_outside_window=%d",
            min_year,
            max_year,
            total_streamed,
            len(review_rows),
            skipped_window,
        )

    interactions_df = pd.DataFrame(review_rows)
    ts_num = pd.Series(pd.to_numeric(interactions_df["ts_raw"], errors="coerce")).to_numpy(dtype=np.float64)
    # UCSD Amazon 2023 timestamps are Unix milliseconds (> 1e11)
    ts_ms = np.where(ts_num > 1e11, ts_num, ts_num * 1000.0)
    interactions_df["timestamp"] = pd.to_datetime(ts_ms, unit="ms", errors="coerce", utc=True)
    interactions_df = interactions_df.drop(columns=["ts_raw"])

    meta_rows: list[dict[str, Any]] = []
    with make_progress() as progress:
        t_meta = progress.add_task(f"Streaming {meta_name[:22]}", total=None)
        with gzip.open(meta_gz, "rt", encoding="utf-8", errors="replace") as fh:
            for idx, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                item_id = str(obj.get("parent_asin") or obj.get("asin") or "").strip()
                if not item_id:
                    continue
                title = str(obj.get("title") or "").strip()
                store = str(obj.get("store") or "").strip()
                cats = obj.get("categories") or []
                cat_label = (
                    str(cats[-1]).strip()
                    if isinstance(cats, list) and len(cats) > 0 and str(cats[-1]).strip()
                    else str(obj.get("main_category") or default_cat).strip()
                )
                feats = obj.get("features") or []
                desc = obj.get("description") or []
                details = obj.get("details") or {}

                detail_bits: list[str] = []
                if isinstance(details, dict):
                    for k in (
                        "Brand",
                        "Manufacturer",
                        "Model Info",
                        "Part Number",
                        "Material",
                        "Color",
                        "Item Form",
                        "Skin Type",
                        "Scent",
                        "Hair Type",
                        "Product Benefits",
                    ):
                        val = details.get(k)
                        if val:
                            detail_bits.append(f"{k}: {val}")
                    if not store and details.get("Brand"):
                        store = str(details["Brand"]).strip()

                text_parts = [
                    title,
                    f"Brand: {store}" if store else "",
                    f"Category: {cat_label}",
                    " ".join(str(x) for x in feats[:4]) if isinstance(feats, list) else "",
                    " ".join(str(x) for x in desc[:2]) if isinstance(desc, list) else "",
                    " | ".join(detail_bits),
                ]
                full_text = re.sub(r"\s+", " ", " ".join(p for p in text_parts if p)).strip()[:640]

                meta_rows.append(
                    {
                        "raw_item_id": item_id,
                        "title": title[:180] if title else f"{default_cat} Product {item_id}",
                        "brand_or_store": store[:80] if store else "Independent Brand",
                        "category": cat_label[:80] if cat_label else default_cat,
                        "description_text": full_text if full_text else title[:180],
                        "unit_price": _parse_price(obj.get("price")),
                        "avg_catalog_rating": (
                            float(obj["average_rating"])
                            if obj.get("average_rating") is not None
                            else np.nan
                        ),
                        "catalog_rating_count": int(obj.get("rating_number") or 0),
                    }
                )
                if idx % 25_000 == 0:
                    progress.update(t_meta, completed=idx)

    items_df = pd.DataFrame(meta_rows).drop_duplicates(subset=["raw_item_id"], keep="first")

    # Backfill item unit_price and product title onto staging interactions for EDA convenience
    price_lookup = dict(zip(items_df["raw_item_id"], items_df["unit_price"]))
    title_lookup = dict(zip(items_df["raw_item_id"], items_df["title"]))
    interactions_df["unit_price"] = interactions_df["raw_item_id"].map(cast(Any, price_lookup))
    interactions_df["title"] = interactions_df["raw_item_id"].map(cast(Any, title_lookup)).fillna(
        interactions_df["title"]
    )
    logger.info(
        "Loaded %d Amazon interactions and %d unique metadata items",
        len(interactions_df),
        len(items_df),
    )
    return interactions_df, items_df


def main() -> None:
    t0 = time.perf_counter()
    ensure_project_dirs()
    logger = get_file_logger("02_load_data", phase_log_stem("02_load_data"))

    print_banner(
        "03_ShopML: Raw Ingestion to Staging Parquet",
        [
            f"Active Phase : {PHASE_CONFIG['name']}",
            f"Source Type  : {PHASE_CONFIG['source_type']}",
        ],
    )

    if PHASE_CONFIG["source_type"] == "uci_retail_zip":
        interactions_df, items_df = _load_phase1_uci_retail(logger)
    elif PHASE_CONFIG["source_type"] == "ucsd_amazon_jsonl_gz":
        interactions_df, items_df = _load_ucsd_amazon_jsonl(logger)
    else:
        raise ValueError(f"Unsupported source_type: {PHASE_CONFIG['source_type']}")

    log_dataframe_summary(logger, interactions_df, "staging_interactions")
    log_dataframe_summary(logger, items_df, "staging_items")

    interactions_df.to_parquet(STAGING_INTERACTIONS_PARQUET, index=False)
    items_df.to_parquet(STAGING_ITEMS_PARQUET, index=False)

    table = make_table(
        f"Staging Tables Created (Phase {ACTIVE_PHASE})",
        [
            ("Staging Table", "left", "bold white"),
            ("Rows", "right", "cyan"),
            ("Columns", "right", "green"),
            ("Artifact Path", "left", "yellow"),
        ],
    )
    table.add_row(
        "Staging Interactions",
        f"{len(interactions_df):,}",
        str(interactions_df.shape[1]),
        str(STAGING_INTERACTIONS_PARQUET.relative_to(PROJECT_ROOT)),
    )
    table.add_row(
        "Staging Catalog Items",
        f"{len(items_df):,}",
        str(items_df.shape[1]),
        str(STAGING_ITEMS_PARQUET.relative_to(PROJECT_ROOT)),
    )
    console.print(table)
    console.print(f"[dim]Staging ingestion completed in {time.perf_counter() - t0:.1f}s.[/dim]")


if __name__ == "__main__":
    main()

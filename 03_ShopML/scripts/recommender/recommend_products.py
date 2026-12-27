# ==============================================================================
# FILE: scripts/recommender/recommend_products.py
# PURPOSE: Zero-retraining CLI recommender supporting existing shoppers,
#          cold-start keyword/price onboarding, similar-item queries, and batch CSVs
# ==============================================================================

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    EVENT_VALUE_COL,
    ITEM_ID_COL,
    ITEM_IDX_COL,
    PHASE_CONFIG,
    USER_ID_COL,
    USER_IDX_COL,
    ensure_project_dirs,
    phase_log_stem,
    phase_report_path,
)
from scripts.evaluation.splits import load_temporal_split
from scripts.models.common import load_feature_bundle
from scripts.recommender.common import (
    explain_recommendation_driver,
    format_price,
    get_user_recent_history,
    load_champion_or_best_bundle,
    pick_showcase_user_idx,
    rank_custom_slate,
    truncate_clean,
)
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Top-K product recommendations using the saved Phase Champion (zero retraining)."
    )
    parser.add_argument("--user-id", type=str, default=None, help="Existing user_id to score.")
    parser.add_argument(
        "--cold-query",
        type=str,
        default=None,
        help="Free-text preference query for a brand-new cold-start shopper.",
    )
    parser.add_argument(
        "--similar-to-item",
        type=str,
        default=None,
        help="Product item_id to find complementary and similar items.",
    )
    parser.add_argument(
        "--max-price",
        type=float,
        default=None,
        help="Optional maximum budget ceiling in active phase currency.",
    )
    parser.add_argument("--top-k", type=int, default=10, help="Number of recommendations (default: 10).")
    parser.add_argument(
        "--include-repeats",
        action="store_true",
        help="Allow previously purchased/reviewed items to appear in recommendations.",
    )
    parser.add_argument("--input-csv", type=str, default=None, help="Optional batch input CSV.")
    parser.add_argument("--output-csv", type=str, default=None, help="Optional output CSV path.")
    return parser.parse_args()


def _recommend_for_known_user(
    u_idx: int,
    estimator: Any,
    history_df: pd.DataFrame,
    items_indexed: pd.DataFrame,
    feature_bundle: dict[str, Any],
    top_k: int,
    include_repeats: bool,
    max_price: float | None,
) -> list[dict[str, Any]]:
    user_events = history_df.loc[history_df[USER_IDX_COL] == int(u_idx)]
    seen_set = {int(x) for x in user_events[ITEM_IDX_COL].to_numpy()}

    if max_price is not None:
        seeds = [
            (int(r[ITEM_IDX_COL]), float(r[EVENT_VALUE_COL]))
            for _, r in user_events.iterrows()
        ]
        return rank_custom_slate(
            estimator,
            seed_items=seeds,
            exclude_indices=set() if include_repeats else seen_set,
            items_indexed=items_indexed,
            feature_bundle=feature_bundle,
            top_k=top_k,
            max_price=max_price,
        )

    top_items, top_scores = estimator.recommend_single_user_with_scores(
        u_idx=int(u_idx),
        seen_set=seen_set,
        k=top_k,
        exclude_seen=not include_repeats,
    )
    svd_emb = feature_bundle["item_svd_embeddings"]
    hist_list = sorted(seen_set)

    recs: list[dict[str, Any]] = []
    for rank_pos, (i_raw, sc_val) in enumerate(zip(top_items, top_scores), start=1):
        i_idx = int(i_raw)
        meta = items_indexed.loc[i_idx]
        is_rep = i_idx in seen_set
        recs.append(
            {
                "rank": rank_pos,
                "item_idx": i_idx,
                "item_id": str(meta[ITEM_ID_COL]),
                "title": str(meta["title"]),
                "category": str(meta["category"]),
                "brand_or_store": str(meta["brand_or_store"]),
                "unit_price": float(meta["unit_price"]) if pd.notna(meta["unit_price"]) else None,
                "price_display": format_price(meta["unit_price"]),
                "is_cold_catalog_item": bool(meta["is_cold_catalog_item"]),
                "score": round(float(sc_val), 4),
                "reason": explain_recommendation_driver(
                    meta, hist_list, items_indexed, svd_emb, is_repeat=is_rep
                ),
            }
        )
    return recs


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    ensure_project_dirs()
    logger = get_file_logger("recommend_products", phase_log_stem("recommend_products"))

    bundle = load_champion_or_best_bundle()
    estimator = bundle["estimator"]
    split = load_temporal_split()
    feature_bundle = load_feature_bundle()

    # Use full historical log up to Val cutoff (matches Champion training horizon)
    history_df = split.train_val_df
    items_indexed = split.items_df.sort_values(ITEM_IDX_COL).set_index(ITEM_IDX_COL, drop=False)
    user_id_to_idx = dict(zip(split.users_df[USER_ID_COL].astype(str), split.users_df[USER_IDX_COL]))
    idx_to_user_id = dict(zip(split.users_df[USER_IDX_COL], split.users_df[USER_ID_COL].astype(str)))
    item_id_to_idx = dict(zip(split.items_df[ITEM_ID_COL].astype(str), split.items_df[ITEM_IDX_COL]))

    print_banner(
        "03_ShopML: Zero-Retraining Personalized Product Recommender",
        [
            f"Active Phase   : {PHASE_CONFIG['name']}",
            f"Champion Model : {bundle['display_name']} ({bundle['slug']})",
        ],
    )

    # Batch CSV Mode
    if args.input_csv:
        in_df = pd.read_csv(args.input_csv)
        batch_rows: list[dict[str, Any]] = []
        for row_num, r in in_df.iterrows():
            uid = str(r.get("user_id", "")).strip()
            c_query = str(r.get("cold_query", "")).strip()
            raw_mp: Any = r.get("max_price", None)
            m_price = (
                float(np.asarray(raw_mp).item())
                if raw_mp is not None and bool(pd.notna(raw_mp))
                else args.max_price
            )
            if uid and uid in user_id_to_idx:
                recs = _recommend_for_known_user(
                    int(user_id_to_idx[uid]),
                    estimator,
                    history_df,
                    items_indexed,
                    feature_bundle,
                    args.top_k,
                    args.include_repeats,
                    m_price,
                )
                subject = uid
            else:
                recs = rank_custom_slate(
                    estimator,
                    seed_items=[],
                    exclude_indices=set(),
                    items_indexed=items_indexed,
                    feature_bundle=feature_bundle,
                    top_k=args.top_k,
                    query_text=c_query or "popular gift set",
                    max_price=m_price,
                )
                subject = uid or f"COLD-ROW-{row_num}"
            for rec in recs:
                batch_rows.append({"query_subject": subject, **rec})

        out_path = Path(args.output_csv) if args.output_csv else phase_report_path("batch_recommendations")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(batch_rows).to_csv(out_path, index=False)
        console.print(f"[green]Saved {len(batch_rows)} batch recommendations to {out_path}[/green]")
        return

    # Mode B: Cold-Start Free-Text Onboarding Query
    if args.cold_query:
        recs = rank_custom_slate(
            estimator,
            seed_items=[],
            exclude_indices=set(),
            items_indexed=items_indexed,
            feature_bundle=feature_bundle,
            top_k=args.top_k,
            query_text=args.cold_query,
            max_price=args.max_price,
        )
        query_header = f"Cold-Start Query: '{args.cold_query}'"
    # Mode C: Similar & Complementary Items to Seed SKU
    elif args.similar_to_item:
        target_sku = args.similar_to_item.strip()
        if target_sku not in item_id_to_idx:
            raise KeyError(
                f"Item ID '{target_sku}' not found in Phase {ACTIVE_PHASE} catalog. "
                f"Sample valid IDs: {list(item_id_to_idx.keys())[:5]}"
            )
        seed_idx = int(item_id_to_idx[target_sku])
        seed_meta = items_indexed.loc[seed_idx]
        recs = rank_custom_slate(
            estimator,
            seed_items=[(seed_idx, 3.0)],
            exclude_indices={seed_idx},
            items_indexed=items_indexed,
            feature_bundle=feature_bundle,
            top_k=args.top_k,
            max_price=args.max_price,
        )
        query_header = f"Complementary to [{target_sku}] {truncate_clean(seed_meta['title'], 48)}"
    # Mode A (or Default Pipeline Showcase): Personalized Existing Shopper
    else:
        if args.user_id:
            uid = args.user_id.strip()
            if uid not in user_id_to_idx:
                raise KeyError(
                    f"User ID '{uid}' not found in Phase {ACTIVE_PHASE}. "
                    f"Sample valid IDs: {list(user_id_to_idx.keys())[:5]}"
                )
            u_idx = int(user_id_to_idx[uid])
        else:
            u_idx = pick_showcase_user_idx(history_df, split.users_df)
            uid = idx_to_user_id[u_idx]

        recent_hist = get_user_recent_history(u_idx, history_df, items_indexed, limit=5)
        hist_table = make_table(
            f"Recent Historical Profile for Shopper {uid}",
            [
                ("Date", "center", "cyan"),
                ("Item ID", "left", "yellow"),
                ("Product Title", "left", "bold white"),
                ("Category", "left", "green"),
                ("Price", "right", "magenta"),
            ],
        )
        for h in recent_hist:
            hist_table.add_row(
                h["event_date"],
                h["item_id"],
                truncate_clean(h["title"], 46),
                truncate_clean(h["category"], 22),
                h["price_display"],
            )
        console.print(hist_table)

        recs = _recommend_for_known_user(
            u_idx,
            estimator,
            history_df,
            items_indexed,
            feature_bundle,
            args.top_k,
            args.include_repeats,
            args.max_price,
        )
        query_header = f"Top-{args.top_k} Personalized Recommendations for {uid}"

    rec_table = make_table(
        query_header,
        [
            ("Rank", "right", "bold white"),
            ("Item ID", "left", "yellow"),
            ("Product Title", "left", "bold white"),
            ("Price", "right", "green"),
            ("Score", "right", "cyan"),
            ("Recommendation Driver", "left", "white"),
        ],
    )
    for rec in recs:
        rec_table.add_row(
            str(rec["rank"]),
            rec["item_id"],
            truncate_clean(rec["title"], 42),
            rec["price_display"],
            f"{rec['score']:.3f}",
            rec["reason"],
        )
    console.print(rec_table)

    out_csv = Path(args.output_csv) if args.output_csv else phase_report_path("sample_recommendations")
    pd.DataFrame(recs).to_csv(out_csv, index=False)
    logger.info("Saved %d recommendations to %s", len(recs), out_csv)
    console.print(
        f"[dim]Saved slate to {out_csv.relative_to(PROJECT_ROOT)} in {time.perf_counter() - t0:.2f}s.[/dim]"
    )


if __name__ == "__main__":
    main()

# ==============================================================================
# FILE: scripts/recommender/cart_what_if_simulator.py
# PURPOSE: Counterfactual "What-If" Shopping Cart & Session Simulator showing
#          how live cart additions, budget caps, and replenishment mode re-rank
#          a shopper's Top-10 recommendations (feeds Chart 16 Report Card)
# ==============================================================================

from __future__ import annotations

import argparse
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
    EVENT_VALUE_COL,
    ITEM_ID_COL,
    ITEM_IDX_COL,
    PHASE_CONFIG,
    RECOMMENDER_DISCLAIMER,
    USER_ID_COL,
    USER_IDX_COL,
    ensure_project_dirs,
    phase_log_stem,
    phase_report_path,
)
from scripts.evaluation.splits import load_temporal_split
from scripts.models.common import load_feature_bundle
from scripts.recommender.common import (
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
        description="Simulate counterfactual live shopping-cart edits on a shopper's Top-10 recommendations."
    )
    parser.add_argument("--user-id", type=str, default=None, help="Shopper user_id to simulate.")
    parser.add_argument(
        "--add-item-id",
        type=str,
        default=None,
        help="Optional specific catalog item_id to inject into the live shopping cart.",
    )
    return parser.parse_args()


def _pick_contrasting_anchor_item(
    seen_indices: set[int],
    items_indexed: pd.DataFrame,
    history_df: pd.DataFrame,
) -> int:
    """Pick a popular, well-titled anchor product from a category outside the user's top category."""
    seen_cats = items_indexed.loc[list(seen_indices), "category"].value_counts() if seen_indices else pd.Series(dtype=int)
    top_seen_cat = str(seen_cats.index[0]) if not seen_cats.empty else ""

    pop_counts = history_df[ITEM_IDX_COL].value_counts()
    for cand_idx in pop_counts.index:
        idx = int(cand_idx)
        if idx in seen_indices:
            continue
        meta = items_indexed.loc[idx]
        if str(meta["category"]) != top_seen_cat and len(str(meta["title"])) >= 10:
            return idx
    return int(pop_counts.index[0])


def run_cart_what_if_simulation(
    user_id_arg: str | None = None,
    add_item_id_arg: str | None = None,
) -> dict[str, Any]:
    """Execute the 4-scenario live cart counterfactual trajectory and return structured payload."""
    bundle = load_champion_or_best_bundle()
    estimator = bundle["estimator"]
    split = load_temporal_split()
    feature_bundle = load_feature_bundle()

    history_df = split.train_val_df
    items_indexed = split.items_df.sort_values(ITEM_IDX_COL).set_index(ITEM_IDX_COL, drop=False)
    user_id_to_idx = dict(zip(split.users_df[USER_ID_COL].astype(str), split.users_df[USER_IDX_COL]))
    idx_to_user_id = dict(zip(split.users_df[USER_IDX_COL], split.users_df[USER_ID_COL].astype(str)))
    item_id_to_idx = dict(zip(split.items_df[ITEM_ID_COL].astype(str), split.items_df[ITEM_IDX_COL]))

    if user_id_arg and user_id_arg.strip() in user_id_to_idx:
        u_idx = int(user_id_to_idx[user_id_arg.strip()])
    else:
        u_idx = pick_showcase_user_idx(history_df, split.users_df)
    uid = idx_to_user_id[u_idx]

    user_events = history_df.loc[history_df[USER_IDX_COL] == u_idx]
    base_seeds = [(int(r[ITEM_IDX_COL]), float(r[EVENT_VALUE_COL])) for _, r in user_events.iterrows()]
    seen_set = {idx for idx, _ in base_seeds}

    if add_item_id_arg and add_item_id_arg.strip() in item_id_to_idx:
        anchor_idx = int(item_id_to_idx[add_item_id_arg.strip()])
    else:
        anchor_idx = _pick_contrasting_anchor_item(seen_set, items_indexed, history_df)
    anchor_meta = items_indexed.loc[anchor_idx]

    valid_prices = (
        pd.Series(pd.to_numeric(split.items_df["unit_price"], errors="coerce"))
        .dropna()
        .to_numpy(dtype=np.float64)
    )
    pos_prices = valid_prices[valid_prices > 0]
    budget_cap = round(float(np.percentile(pos_prices, 35)), 2) if pos_prices.size > 0 else 10.0

    hist_weight_sum = sum(w for _, w in base_seeds) if base_seeds else 6.0
    live_cart_weight = max(8.0, 0.90 * hist_weight_sum)

    # 4 Counterfactual Scenarios
    s1_base = rank_custom_slate(
        estimator,
        seed_items=base_seeds,
        exclude_indices=seen_set,
        items_indexed=items_indexed,
        feature_bundle=feature_bundle,
        top_k=10,
    )
    s2_cart = rank_custom_slate(
        estimator,
        seed_items=base_seeds + [(anchor_idx, live_cart_weight)],
        exclude_indices=seen_set | {anchor_idx},
        items_indexed=items_indexed,
        feature_bundle=feature_bundle,
        top_k=10,
    )
    s3_budget = rank_custom_slate(
        estimator,
        seed_items=base_seeds + [(anchor_idx, live_cart_weight)],
        exclude_indices=seen_set | {anchor_idx},
        items_indexed=items_indexed,
        feature_bundle=feature_bundle,
        top_k=10,
        max_price=budget_cap,
    )
    s4_replenish = rank_custom_slate(
        estimator,
        seed_items=base_seeds,
        exclude_indices=set(),
        items_indexed=items_indexed,
        feature_bundle=feature_bundle,
        top_k=10,
    )

    base_top10_ids = {r["item_id"] for r in s1_base}

    def _summarize_scenario(key: str, label: str, recs: list[dict[str, Any]]) -> dict[str, Any]:
        ids = {r["item_id"] for r in recs}
        turnover_pct = round((1.0 - len(ids & base_top10_ids) / max(1, len(base_top10_ids))) * 100.0, 1)
        prices = [r["unit_price"] for r in recs if r["unit_price"] is not None and r["unit_price"] > 0]
        median_p = round(float(np.median(prices)), 2) if prices else 0.0
        n_cats = len({r["category"] for r in recs})
        return {
            "scenario_key": key,
            "scenario_label": label,
            "slate_turnover_vs_baseline_pct": turnover_pct,
            "median_rec_price": median_p,
            "median_price_display": format_price(median_p),
            "unique_categories_in_top10": n_cats,
            "top_pick_item_id": recs[0]["item_id"] if recs else "N/A",
            "top_pick_title": recs[0]["title"] if recs else "N/A",
            "recommendations": recs,
        }

    scenarios = [
        _summarize_scenario("baseline_discovery", "Baseline Discovery Slate (Historical Profile)", s1_base),
        _summarize_scenario(
            "live_cart_anchor",
            f"Live Cart Add: {truncate_clean(anchor_meta['title'], 30)}",
            s2_cart,
        ),
        _summarize_scenario(
            "cart_plus_budget_cap",
            f"Cart Add + Budget Cap ({PHASE_CONFIG['currency_label']} {budget_cap:.2f})",
            s3_budget,
        ),
        _summarize_scenario(
            "replenish_and_discover",
            "Replenishment + Discovery Mix (Repeats Allowed)",
            s4_replenish,
        ),
    ]

    payload = {
        "phase": str(ACTIVE_PHASE),
        "phase_label": str(PHASE_CONFIG["short_label"]),
        "dataset_name": str(PHASE_CONFIG["dataset_name"]),
        "currency_label": str(PHASE_CONFIG["currency_label"]),
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "model_name": str(bundle["display_name"]),
        "model_slug": str(bundle["slug"]),
        "disclaimer": RECOMMENDER_DISCLAIMER,
        "shopper_user_id": uid,
        "shopper_prior_events": len(user_events),
        "shopper_recent_history": get_user_recent_history(u_idx, history_df, items_indexed, limit=5),
        "injected_cart_anchor": {
            "item_id": str(anchor_meta[ITEM_ID_COL]),
            "title": str(anchor_meta["title"]),
            "category": str(anchor_meta["category"]),
            "price_display": format_price(anchor_meta["unit_price"]),
        },
        "budget_cap_value": budget_cap,
        "scenarios": scenarios,
    }
    return payload


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    ensure_project_dirs()
    logger = get_file_logger("cart_what_if_simulator", phase_log_stem("cart_what_if_simulator"))

    payload = run_cart_what_if_simulation(args.user_id, args.add_item_id)

    json_out = phase_report_path("cart_what_if_simulation", ext="json")
    csv_out = phase_report_path("cart_what_if_simulation", ext="csv")
    json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    flat_rows: list[dict[str, Any]] = []
    for sc in payload["scenarios"]:
        for rec in sc["recommendations"]:
            flat_rows.append(
                {
                    "shopper_user_id": payload["shopper_user_id"],
                    "scenario_key": sc["scenario_key"],
                    "scenario_label": sc["scenario_label"],
                    "slate_turnover_pct": sc["slate_turnover_vs_baseline_pct"],
                    **rec,
                }
            )
    pd.DataFrame(flat_rows).to_csv(csv_out, index=False)
    logger.info("Saved cart What-If simulation to %s and %s", json_out, csv_out)

    print_banner(
        "03_ShopML: Counterfactual Live Shopping Cart What-If Simulator",
        [
            f"Active Phase   : {PHASE_CONFIG['name']}",
            f"Champion Model : {payload['model_name']}",
            f"Shopper ID     : {payload['shopper_user_id']} ({payload['shopper_prior_events']} prior events)",
            (f"Cart Anchor    : [{payload['injected_cart_anchor']['item_id']}] "
            f"{truncate_clean(payload['injected_cart_anchor']['title'], 44)}"),
        ],
    )

    table = make_table(
        f"Counterfactual Slate Shift Summary (Phase {ACTIVE_PHASE})",
        [
            ("Scenario", "left", "bold white"),
            ("Rank-1 Recommended Product", "left", "cyan"),
            ("Top-10 Turnover", "right", "yellow"),
            ("Median Price", "right", "green"),
            ("Categories", "right", "magenta"),
        ],
    )
    for sc in payload["scenarios"]:
        table.add_row(
            sc["scenario_label"],
            truncate_clean(sc["top_pick_title"], 38),
            f"{sc['slate_turnover_vs_baseline_pct']:.1f}%",
            sc["median_price_display"],
            str(sc["unique_categories_in_top10"]),
        )
    console.print(table)
    console.print(
        f"[dim]What-If simulation saved to {json_out.relative_to(PROJECT_ROOT)} in {time.perf_counter() - t0:.2f}s.[/dim]"
    )


if __name__ == "__main__":
    main()

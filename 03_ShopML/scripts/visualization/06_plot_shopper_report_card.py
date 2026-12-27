# ==============================================================================
# FILE: scripts/visualization/06_plot_shopper_report_card.py
# PURPOSE: Editorial Shopper Recommendation & Live Shopping Cart "What-If"
#          Report Card Graphic (Chart 16 in visualizations/phase{1|2}/)
# ==============================================================================

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

from matplotlib.patches import FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    PHASE_CONFIG,
    PHASE_VISUALIZATIONS_DIR,
    ensure_project_dirs,
    phase_log_stem,
    phase_report_path,
)
from scripts.recommender.cart_what_if_simulator import run_cart_what_if_simulation
from scripts.recommender.common import truncate_clean
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner
from scripts.visualization.viz_style import (
    AMBER_COLOR,
    CHARCOAL,
    CRIMSON_COLOR,
    MUTED_GRAY,
    NAVY_COLOR,
    TEAL_COLOR,
    apply_pub_style,
    save_fig,
    style_bar_axes,
)


def _load_or_compute_payload() -> dict[str, Any]:
    json_path = phase_report_path("cart_what_if_simulation", ext="json")
    if json_path.exists():
        return json.loads(json_path.read_text(encoding="utf-8"))
    return run_cart_what_if_simulation()


def render_shopper_report_card(out_dir: Path | None = None, logger: Any | None = None) -> Path:
    target_dir = PHASE_VISUALIZATIONS_DIR if out_dir is None else out_dir
    payload = _load_or_compute_payload()

    fig = plt.figure(figsize=(14.8, 8.4))
    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.06, 1.14],
        width_ratios=[1.02, 1.24],
        left=0.04,
        right=0.96,
        top=0.84,
        bottom=0.11,
        wspace=0.16,
        hspace=0.28,
    )

    # Header Banner
    fig.suptitle(
        f"Shopper Personalization & Counterfactual Live-Cart Report Card | {payload['phase_label']}",
        x=0.04,
        y=0.965,
        ha="left",
        fontsize=14.5,
        fontweight="bold",
        color=CHARCOAL,
    )
    fig.text(
        0.04,
        0.922,
        f"Champion Model: {payload['model_name']} | Shopper ID: {payload['shopper_user_id']} "
        f"({payload['shopper_prior_events']} historical events) | Injected Cart Anchor: "
        f"{truncate_clean(payload['injected_cart_anchor']['title'], 42)}",
        ha="left",
        fontsize=9.8,
        color=MUTED_GRAY,
    )
    fig.text(
        0.04,
        0.015,
        f"Source: {payload['dataset_name']} | Gideon ML Lab: 03_ShopML (Phase {ACTIVE_PHASE}) | "
        f"{payload['disclaimer']}",
        ha="left",
        fontsize=8.0,
        color=MUTED_GRAY,
    )

    # Panel A (Top-Left): Shopper Historical Profile & Live Cart Anchor Card
    ax_card = fig.add_subplot(gs[0, 0])
    ax_card.axis("off")
    box = FancyBboxPatch(
        (0.01, 0.02),
        0.98,
        0.94,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        linewidth=1.1,
    )
    ax_card.add_patch(box)
    ax_card.text(
        0.04,
        0.87,
        f"Shopper Historical Profile: {payload['shopper_user_id']}",
        fontsize=11.4,
        fontweight="bold",
        color=NAVY_COLOR,
    )
    hist_items = payload.get("shopper_recent_history", [])[:4]
    y_cursor = 0.74
    for idx, h in enumerate(hist_items, start=1):
        line = (
            f"{idx}. [{h['event_date']}] {truncate_clean(h['title'], 36)} "
            f"({truncate_clean(h['category'], 16)}, {h['price_display']})"
        )
        ax_card.text(0.04, y_cursor, line, fontsize=8.8, color=CHARCOAL)
        y_cursor -= 0.13

    anc = payload["injected_cart_anchor"]
    ax_card.text(
        0.04,
        0.19,
        "Counterfactual Live Cart Event:",
        fontsize=9.6,
        fontweight="bold",
        color=TEAL_COLOR,
    )
    ax_card.text(
        0.04,
        0.07,
        f"Added [{anc['item_id']}] {truncate_clean(anc['title'], 40)} ({anc['price_display']})",
        fontsize=8.8,
        color=CHARCOAL,
    )

    # Panel B (Top-Right): Baseline Top-6 Personalized Discovery Slate Table
    ax_slate = fig.add_subplot(gs[0, 1])
    ax_slate.axis("off")
    s_box = FancyBboxPatch(
        (0.01, 0.02),
        0.98,
        0.94,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        linewidth=1.1,
    )
    ax_slate.add_patch(s_box)
    ax_slate.text(
        0.03,
        0.87,
        "Baseline Top-6 New-Item Discovery Slate & Attribution Drivers",
        fontsize=11.2,
        fontweight="bold",
        color=NAVY_COLOR,
    )

    base_recs = payload["scenarios"][0]["recommendations"][:6]
    y_r = 0.74
    for rec in base_recs:
        title_str = f"#{rec['rank']}  {truncate_clean(rec['title'], 29)}  ({rec['price_display']})"
        driver_str = f"Driver: {truncate_clean(rec['reason'], 34)}"
        ax_slate.text(0.03, y_r, title_str, fontsize=8.5, fontweight="bold", color=CHARCOAL)
        ax_slate.text(0.57, y_r, driver_str, fontsize=8.0, color=MUTED_GRAY)
        y_r -= 0.12

    # Panel C (Bottom-Left): Top-10 Slate Turnover (%) Across 4 What-If Scenarios
    ax_turn = fig.add_subplot(gs[1, 0])
    style_bar_axes(ax_turn, "horizontal")
    scenarios = payload["scenarios"]
    short_labels = [
        "1. Baseline Profile Only",
        "2. Live Cart Anchor Added",
        f"3. Cart + Budget Cap ({payload['currency_label']} {payload['budget_cap_value']:.2f})",
        "4. Replenish + Discovery Mix",
    ]
    turnovers = [float(sc["slate_turnover_vs_baseline_pct"]) for sc in scenarios][::-1]
    y_pos = np.arange(len(short_labels))
    bar_cols = [AMBER_COLOR, TEAL_COLOR, CRIMSON_COLOR, NAVY_COLOR]
    bars_t = ax_turn.barh(y_pos, turnovers, color=bar_cols, height=0.55, edgecolor="white")
    ax_turn.set_yticks(y_pos)
    ax_turn.set_yticklabels(short_labels[::-1], fontsize=8.9)
    ax_turn.set_xlim(0, 115)
    ax_turn.set_xlabel("Top-10 Slate Turnover Relative to Baseline (%)")
    ax_turn.set_title("Dynamic Slate Re-Ranking Sensitivity Across Scenarios")
    for rect in bars_t:
        w = float(rect.get_width())
        ax_turn.text(
            w + 2.0,
            rect.get_y() + rect.get_height() / 2.0,
            f"{w:.0f}% new items",
            va="center",
            fontsize=8.3,
            color=CHARCOAL,
        )

    # Panel D (Bottom-Right): Median Recommended Price & Rank-1 Product Shift
    ax_price = fig.add_subplot(gs[1, 1])
    style_bar_axes(ax_price, "horizontal")
    med_prices = [float(sc["median_rec_price"]) for sc in scenarios][::-1]
    top_picks = [truncate_clean(sc["top_pick_title"], 28) for sc in scenarios][::-1]

    bars_p = ax_price.barh(y_pos, med_prices, color=bar_cols, height=0.55, edgecolor="white")
    ax_price.set_yticks(y_pos)
    ax_price.set_yticklabels([f"Scenario {4 - i}" for i in range(4)], fontsize=8.9)
    max_mp = max(1.0, max(med_prices))
    ax_price.set_xlim(0, max_mp * 1.95)
    ax_price.set_xlabel(f"Median Top-10 Recommended Unit Price ({payload['currency_label']})")
    ax_price.set_title("Slate Median Price & New Rank-1 Product per Scenario")
    for rect, pick_lbl in zip(bars_p, top_picks):
        w = float(rect.get_width())
        ax_price.text(
            w + max_mp * 0.03,
            rect.get_y() + rect.get_height() / 2.0,
            f"{payload['currency_label']} {w:.2f} | #1: {pick_lbl}",
            va="center",
            fontsize=8.1,
            color=CHARCOAL,
        )

    return save_fig(fig, target_dir / "16_shopper_recommendation_report_card.png", logger=logger)


def main() -> None:
    t0 = time.perf_counter()
    ensure_project_dirs()
    apply_pub_style()
    logger = get_file_logger(
        "06_plot_shopper_report_card",
        phase_log_stem("06_plot_shopper_report_card"),
    )

    print_banner(
        "03_ShopML: Editorial Shopper Recommendation Report Card (Chart 16)",
        [
            f"Active Phase : {PHASE_CONFIG['name']}",
            f"Output Dir   : {PHASE_VISUALIZATIONS_DIR.relative_to(PROJECT_ROOT)}",
        ],
    )

    out_path = render_shopper_report_card(PHASE_VISUALIZATIONS_DIR, logger=logger)
    table = make_table(
        f"Exported Shopper Report Card (Phase {ACTIVE_PHASE})",
        [("Chart File", "left", "bold white"), ("Size (KB)", "right", "green")],
    )
    table.add_row(str(out_path.relative_to(PROJECT_ROOT)), f"{out_path.stat().st_size / 1024.0:.1f}")
    console.print(table)
    console.print(f"[dim]Report card rendered in {time.perf_counter() - t0:.2f}s.[/dim]")


if __name__ == "__main__":
    main()

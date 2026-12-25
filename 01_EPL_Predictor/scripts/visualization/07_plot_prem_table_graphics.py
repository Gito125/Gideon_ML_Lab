# ==============================================================================
# FILE: scripts/visualization/07_plot_prem_table_graphics.py
# PURPOSE: Broadcast-Style Premier League Standings Graphic (PNG) &
#          Title / Top-4 / Relegation Odds Bar Charts (No Retraining Required!)
#          Works for 2025-26 Simulation, 2026-27 Pre-Season, and 2026-27 Live!
# ==============================================================================

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for path in (PROJECT_ROOT, SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.config import LOGS_DIR, REPORTS_DIR, VISUALIZATIONS_DIR
from scripts.simulation.monte_carlo import _short
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner
from scripts.visualization.viz_style import (
    ACCENT_AMBER,
    ACCENT_GREEN,
    AWAY_COLOR,
    CHARCOAL,
    HOME_COLOR,
    MUTED_GRAY,
    add_header_and_footer,
    apply_pub_style,
    save_fig,
)


def plot_broadcast_prem_table(
    table_df: pd.DataFrame,
    title: str,
    subtitle: str,
    out_path: Path,
    mode: str = "2025_26",
    footer: str | None = None,
    logger: Any = None,
) -> Path:
    """
    Render a crisp TV/broadcast-style 20-club Premier League standings table as a 300-DPI PNG.
    mode:
      - '2025_26'  : Completed 2025-26 simulation vs. actual points
      - 'preseason': Frozen Day-0 2026-27 pre-season projected table
      - 'live'     : Live updating 2026-27 table (Played + Current Pts + Proj Final Pts + Delta vs Pre-Season)
    """
    df = table_df.reset_index(drop=True)
    n_rows = len(df)

    if mode == "live":
        col_specs: list[tuple[str, float, str]] = [
            ("Pos", 0.045, "center"),
            ("Club", 0.215, "left"),
            ("Pld", 0.055, "center"),
            ("Now Pts", 0.075, "center"),
            ("Proj Final Pts [90% CI]", 0.155, "center"),
            ("Δ Pre-Szn", 0.080, "center"),
            ("Proj GD", 0.075, "center"),
            ("Title %", 0.095, "center"),
            ("Top-4 %", 0.095, "center"),
            ("Releg %", 0.100, "center"),
        ]
    elif mode == "preseason":
        col_specs = [
            ("Pos", 0.048, "center"),
            ("Club", 0.235, "left"),
            ("Day-0 Elo", 0.085, "center"),
            ("Proj Final Pts [90% CI]", 0.175, "center"),
            ("Proj GD", 0.080, "center"),
            ("Proj GF", 0.077, "center"),
            ("Title %", 0.098, "center"),
            ("Top-4 %", 0.098, "center"),
            ("Releg %", 0.104, "center"),
        ]
    else:
        col_specs = [
            ("Pos", 0.048, "center"),
            ("Club", 0.235, "left"),
            ("Sim Pts [90% CI]", 0.170, "center"),
            ("Sim GD", 0.075, "center"),
            ("Actual Pts", 0.085, "center"),
            ("Actual Pos", 0.082, "center"),
            ("Title %", 0.100, "center"),
            ("Top-4 %", 0.100, "center"),
            ("Releg %", 0.105, "center"),
        ]

    # Compute column x-centers / left edges across [0.015, 0.985]
    x_lefts: list[float] = []
    x_centers: list[float] = []
    cursor = 0.015
    usable_w = 0.970
    for _, frac, _ in col_specs:
        w = frac * usable_w
        x_lefts.append(cursor)
        x_centers.append(cursor + w / 2.0)
        cursor += w

    fig, ax = plt.subplots(figsize=(14.6, 10.2))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-0.9, n_rows + 1.45)
    ax.axis("off")

    # Header bar
    header_y = float(n_rows) + 0.15
    header_h = 0.95
    ax.add_patch(
        patches.FancyBboxPatch(
            (0.012, header_y), 0.976, header_h,
            boxstyle="round,pad=0.004,rounding_size=0.012",
            facecolor="#1E293B", edgecolor="none", zorder=2,
        )
    )
    for idx, (h_label, _, align) in enumerate(col_specs):
        tx = x_lefts[idx] + 0.012 if align == "left" else x_centers[idx]
        ax.text(
            tx, header_y + header_h / 2.0, h_label,
            color="white", fontsize=9.8, fontweight="bold",
            ha=align, va="center", zorder=3,
        )

    # Render each of the 20 Premier League club rows
    for row_idx, r in enumerate(df.to_dict(orient="records")):
        rk = int(r.get("sim_rank", row_idx + 1))
        y_bot = float(n_rows - 1 - row_idx)
        y_mid = y_bot + 0.50

        # Row background tinting
        if rk == 1:
            bg = "#FEFCE8"  # Subtle championship gold highlight
        elif rk <= 4:
            bg = "#F0FDF4" if row_idx % 2 == 0 else "#ECFDF5"
        elif rk >= 18:
            bg = "#FEF2F2" if row_idx % 2 == 0 else "#FEE2E2"
        else:
            bg = "#FFFFFF" if row_idx % 2 == 0 else "#F8FAFC"

        ax.add_patch(
            patches.Rectangle(
                (0.012, y_bot + 0.03), 0.976, 0.94,
                facecolor=bg, edgecolor="#E2E8F0", linewidth=0.55, zorder=1,
            )
        )

        # Left qualification / relegation zone stripe
        stripe_color = (
            "#16A34A" if rk <= 4
            else ("#2563EB" if rk == 5 else ("#DC2626" if rk >= 18 else "none"))
        )
        if stripe_color != "none":
            ax.add_patch(
                patches.Rectangle(
                    (0.012, y_bot + 0.03), 0.007, 0.94,
                    facecolor=stripe_color, edgecolor="none", zorder=2,
                )
            )

        # Stronger divider lines after 4th (UCL) and 17th (Safety)
        if rk in (4, 17):
            ax.plot([0.012, 0.988], [y_bot + 0.02, y_bot + 0.02], color="#64748B", linewidth=1.35, linestyle="--", zorder=3)

        club_name = _short(str(r["team"]))
        if int(r.get("is_promoted", 0)) == 1:
            club_name = f"{club_name} [P]"

        pts_str = f"{float(r['exp_points']):5.1f}  [{int(r['pts_p05'])}–{int(r['pts_p95'])}]"
        gd_str = f"{float(r['exp_gd']):+5.1f}"
        title_p = float(r["title_pct"])
        top4_p = float(r["top4_pct"])
        releg_p = float(r["relegation_pct"])

        title_str = f"{title_p:5.1f}%" if title_p >= 0.1 else "—"
        top4_str = f"{top4_p:5.1f}%" if top4_p >= 0.1 else "—"
        releg_str = f"{releg_p:5.1f}%" if releg_p >= 0.1 else "—"

        if mode == "live":
            delta_v = float(r.get("delta_vs_preseason", np.nan))
            delta_str = f"{delta_v:+4.1f}" if not np.isnan(delta_v) else "—"
            delta_col = "#15803D" if (not np.isnan(delta_v) and delta_v >= 1.0) else (
                "#DC2626" if (not np.isnan(delta_v) and delta_v <= -1.0) else MUTED_GRAY
            )
            cells: list[tuple[str, str, str]] = [
                (str(rk), "#15803D" if rk <= 4 else ("#DC2626" if rk >= 18 else CHARCOAL), "bold"),
                (club_name, CHARCOAL, "bold"),
                (str(int(r.get("played", 0))), MUTED_GRAY, "normal"),
                (str(int(r.get("current_points", 0))), CHARCOAL, "bold"),
                (pts_str, HOME_COLOR, "bold"),
                (delta_str, delta_col, "bold"),
                (gd_str, CHARCOAL, "normal"),
                (title_str, "#B45309" if title_p >= 5.0 else MUTED_GRAY, "bold" if title_p >= 5.0 else "normal"),
                (top4_str, "#15803D" if top4_p >= 25.0 else MUTED_GRAY, "bold" if top4_p >= 25.0 else "normal"),
                (releg_str, "#DC2626" if releg_p >= 20.0 else MUTED_GRAY, "bold" if releg_p >= 20.0 else "normal"),
            ]
        elif mode == "preseason":
            cells = [
                (str(rk), "#15803D" if rk <= 4 else ("#DC2626" if rk >= 18 else CHARCOAL), "bold"),
                (club_name, CHARCOAL, "bold"),
                (f"{float(r.get('seed_elo', 1500.0)):.0f}", MUTED_GRAY, "normal"),
                (pts_str, HOME_COLOR, "bold"),
                (gd_str, CHARCOAL, "normal"),
                (f"{float(r.get('exp_gf', 0.0)):4.1f}", MUTED_GRAY, "normal"),
                (title_str, "#B45309" if title_p >= 5.0 else MUTED_GRAY, "bold" if title_p >= 5.0 else "normal"),
                (top4_str, "#15803D" if top4_p >= 25.0 else MUTED_GRAY, "bold" if top4_p >= 25.0 else "normal"),
                (releg_str, "#DC2626" if releg_p >= 20.0 else MUTED_GRAY, "bold" if releg_p >= 20.0 else "normal"),
            ]
        else:
            cells = [
                (str(rk), "#15803D" if rk <= 4 else ("#DC2626" if rk >= 18 else CHARCOAL), "bold"),
                (club_name, CHARCOAL, "bold"),
                (pts_str, HOME_COLOR, "bold"),
                (gd_str, CHARCOAL, "normal"),
                (str(int(r.get("actual_points", 0))), CHARCOAL, "bold"),
                (f"#{int(r.get('actual_rank', 0))}", MUTED_GRAY, "normal"),
                (title_str, "#B45309" if title_p >= 5.0 else MUTED_GRAY, "bold" if title_p >= 5.0 else "normal"),
                (top4_str, "#15803D" if top4_p >= 25.0 else MUTED_GRAY, "bold" if top4_p >= 25.0 else "normal"),
                (releg_str, "#DC2626" if releg_p >= 20.0 else MUTED_GRAY, "bold" if releg_p >= 20.0 else "normal"),
            ]

        for idx, (val_txt, txt_col, weight) in enumerate(cells):
            align = col_specs[idx][2]
            tx = x_lefts[idx] + 0.012 if align == "left" else x_centers[idx]
            ax.text(tx, y_mid, val_txt, color=txt_col, fontsize=9.6, fontweight=weight, ha=align, va="center", zorder=3)

    # Bottom zone legend strip
    legend_items = [
        ("#16A34A", "Top 4: UEFA Champions League"),
        ("#2563EB", "5th: UEFA Europa League"),
        ("#DC2626", "18th–20th: Relegation Zone"),
    ]
    lx = 0.015
    for col_hex, lbl_txt in legend_items:
        ax.add_patch(patches.Rectangle((lx, -0.62), 0.013, 0.34, facecolor=col_hex, edgecolor="none"))
        ax.text(lx + 0.019, -0.45, lbl_txt, fontsize=8.8, fontweight="bold", color=CHARCOAL, va="center", ha="left")
        lx += 0.255
    if mode in ("live", "preseason"):
        ax.text(0.985, -0.45, "[P] = Newly Promoted Club", fontsize=8.5, style="italic", color=MUTED_GRAY, va="center", ha="right")

    add_header_and_footer(fig, title, subtitle, footer=footer, title_y=0.98, subtitle_y=0.942)
    fig.subplots_adjust(top=0.91, bottom=0.04, left=0.01, right=0.99)
    return save_fig(fig, out_path, logger)


def plot_title_and_relegation_odds(
    table_df: pd.DataFrame,
    title: str,
    subtitle: str,
    out_path: Path,
    footer: str | None = None,
    logger: Any = None,
) -> Path:
    """Two-panel horizontal bar graphic: Title & Top-4 Contenders (Left) vs. Relegation Danger (Right)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 6.4))

    # Left panel: Top 8 clubs by Top-4 % (with Title % overlaid in gold/amber)
    top8 = table_df.sort_values(by=["title_pct", "top4_pct", "exp_points"], ascending=False).head(8).iloc[::-1]
    y1 = np.arange(len(top8))
    top4_vals = top8["top4_pct"].to_numpy(dtype=float)
    title_vals = top8["title_pct"].to_numpy(dtype=float)
    clubs_top = [_short(str(t)) for t in top8["team"]]

    ax1.barh(y1, top4_vals, height=0.60, color=ACCENT_GREEN, alpha=0.35, edgecolor=ACCENT_GREEN, linewidth=1.3, label="Top-4 (UCL) %")
    ax1.barh(y1, title_vals, height=0.42, color=ACCENT_AMBER, alpha=0.95, edgecolor="white", label="Title Winner %")

    for yi, t_v, u_v in zip(y1, title_vals, top4_vals):
        lbl = f"Title {t_v:.1f}%  |  Top-4 {u_v:.1f}%"
        ax1.text(max(u_v, t_v) + 1.8, float(yi), lbl, va="center", ha="left", fontsize=8.7, fontweight="bold", color=CHARCOAL)

    ax1.set_yticks(y1)
    ax1.set_yticklabels(clubs_top, fontsize=10.0, fontweight="bold")
    ax1.set_xlim(0, min(145.0, max(105.0, float(top4_vals.max()) + 42.0)))
    ax1.set_xlabel("Simulated Probability (%)")
    ax1.set_title("Title Race & Champions League Top-4 Odds", pad=10, fontweight="bold")
    ax1.legend(loc="lower right", frameon=True, fontsize=8.8)
    ax1.grid(axis="y", visible=False)

    # Right panel: Bottom 8 clubs by Relegation %
    bot8 = table_df.sort_values(by=["relegation_pct", "exp_points"], ascending=[False, True]).head(8).iloc[::-1]
    y2 = np.arange(len(bot8))
    rel_vals = bot8["relegation_pct"].to_numpy(dtype=float)
    clubs_bot = [_short(str(t)) for t in bot8["team"]]

    bars2 = ax2.barh(y2, rel_vals, height=0.58, color=AWAY_COLOR, alpha=0.86, edgecolor="white")
    for bar, rv in zip(bars2, rel_vals):
        ax2.text(
            rv + 1.5, bar.get_y() + bar.get_height() / 2.0, f"{rv:.1f}%",
            va="center", ha="left", fontsize=9.2, fontweight="bold", color=AWAY_COLOR if rv >= 30.0 else CHARCOAL,
        )

    ax2.set_yticks(y2)
    ax2.set_yticklabels(clubs_bot, fontsize=10.0, fontweight="bold")
    ax2.set_xlim(0, min(115.0, max(65.0, float(rel_vals.max()) + 18.0)))
    ax2.set_xlabel("Relegation Probability (%)")
    ax2.set_title("Relegation Battle (Finish 18th–20th)", pad=10, fontweight="bold")
    ax2.grid(axis="y", visible=False)

    add_header_and_footer(fig, title, subtitle, footer=footer, title_y=0.98, subtitle_y=0.93)
    fig.subplots_adjust(top=0.82, bottom=0.13, left=0.11, right=0.97, wspace=0.30)
    return save_fig(fig, out_path, logger)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Broadcast Premier League Table Graphics from existing simulation CSVs")
    parser.add_argument("--only-2025-26", action="store_true", help="Render only the 2025-26 simulated broadcast Prem table")
    args = parser.parse_args()

    started = time.monotonic()
    apply_pub_style()
    logger = get_file_logger("07_plot_prem_table_graphics", "07_plot_prem_table_graphics")
    print_banner(
        "07_plot_prem_table_graphics — Broadcast Premier League Standings Visuals",
        [f"[cyan]Rendering TV-style Premier League table graphics (zero retraining) -> {VISUALIZATIONS_DIR}[/cyan]"],
        border_style="bright_green",
    )

    exported: list[tuple[str, str, str]] = []

    # 1. Completed 2025-26 Simulation Broadcast Table
    csv_2526 = REPORTS_DIR / "simulated_league_table_2025_26.csv"
    if csv_2526.exists():
        df_2526 = pd.read_csv(csv_2526)
        p_2526 = plot_broadcast_prem_table(
            df_2526,
            "2025-26 Projected Premier League Final Standings (10,000 Monte Carlo Runs)",
            "Broadcast-style simulated table vs. actual 2025-26 final points | Green = Top-4 UCL | Blue = 5th Europa | Red = Relegation",
            VISUALIZATIONS_DIR / "29_prem_table_broadcast_2025_26.png",
            mode="2025_26",
            logger=logger,
        )
        exported.append(("2025-26 Broadcast Prem Table", p_2526.name, f"{p_2526.stat().st_size / 1024:.1f} KB"))

    # 2. Live & Pre-Season 2026-27 Graphics (if live_season_updater.py has been run)
    if not args.only_2025_26:
        csv_pre = REPORTS_DIR / "preseason_2026_27_table.csv"
        if csv_pre.exists():
            df_pre = pd.read_csv(csv_pre)
            p_pre = plot_broadcast_prem_table(
                df_pre,
                "2026-27 Pre-Season Projected Premier League Table (Frozen Before Matchday 1)",
                "Predetermined Day-0 forecast using only pre-2026-27 data & 2025-26 Championship priors | 10,000 Monte Carlo runs",
                VISUALIZATIONS_DIR / "preseason_2026_27_prem_table.png",
                mode="preseason",
                logger=logger,
            )
            exported.append(("2026-27 Pre-Season Prem Table", p_pre.name, f"{p_pre.stat().st_size / 1024:.1f} KB"))

        csv_live = REPORTS_DIR / "live_2026_27_projected_table.csv"
        if csv_live.exists():
            df_live = pd.read_csv(csv_live)
            played_total = int(df_live["played"].to_numpy(dtype=int).sum() // 2) if "played" in df_live.columns else 0
            p_live = plot_broadcast_prem_table(
                df_live,
                f"2026-27 Live Projected Premier League Standings ({played_total} / 380 Matches Played)",
                "Actual 2026-27 points locked in + 10,000 Monte Carlo simulations of remaining fixtures | Δ Pre-Szn = shift vs. Day-0 projection",
                VISUALIZATIONS_DIR / "live_2026_27_prem_table.png",
                mode="live",
                logger=logger,
            )
            p_odds = plot_title_and_relegation_odds(
                df_live,
                f"2026-27 Live Title Race, Top-4 & Relegation Odds ({played_total} / 380 Played)",
                "Probabilities from 10,000 Gamma-Poisson + Dixon-Coles rest-of-season simulations",
                VISUALIZATIONS_DIR / "live_2026_27_title_and_relegation.png",
                logger=logger,
            )
            exported.append(("2026-27 Live Broadcast Table", p_live.name, f"{p_live.stat().st_size / 1024:.1f} KB"))
            exported.append(("2026-27 Title & Relegation Odds", p_odds.name, f"{p_odds.stat().st_size / 1024:.1f} KB"))

    if not exported:
        console.print("[bold yellow]⚠ No simulated table CSVs found in reports/generated/ yet.[/bold yellow]")
        return

    tbl = make_table(
        f"Broadcast Premier League Table Graphics Exported ({time.monotonic() - started:.2f}s)",
        [("Graphic", "left", "bold"), ("File", "left", "green"), ("Size", "right", "cyan")],
    )
    for row in exported:
        tbl.add_row(*row)
    console.print()
    console.print(tbl)
    console.print(f"[dim]Full log -> {LOGS_DIR / '07_plot_prem_table_graphics.log'}[/dim]\n")


if __name__ == "__main__":
    main()

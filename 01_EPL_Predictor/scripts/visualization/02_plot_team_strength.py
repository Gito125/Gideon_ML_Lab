# ==============================================================================
# FILE: scripts/visualization/02_plot_team_strength.py
# PURPOSE: Visualize Elo trajectories, Attack vs Defense quadrants & promoted clubs
# ==============================================================================

import sys
import time
from pathlib import Path
from typing import Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for path in (PROJECT_ROOT, SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.config import DATA_PROCESSED_DIR, LOGS_DIR, PHASE, PHASE_1_SEASONS, VAL_SEASONS, VISUALIZATIONS_DIR
from scripts.utils.terminal_ui import console, get_file_logger, make_progress, make_table, print_banner
from scripts.visualization.viz_style import (
    ACCENT_AMBER,
    ACCENT_GREEN,
    ACCENT_PURPLE,
    AWAY_COLOR,
    CHARCOAL,
    HOME_COLOR,
    LIGHT_GRAY,
    MUTED_GRAY,
    add_header_and_footer,
    apply_pub_style,
    save_fig,
)


def _team_elo_series(feat_df: pd.DataFrame) -> pd.DataFrame:
    home = pd.DataFrame(feat_df.loc[:, ["date", "season", "matchday", "home_team", "home_elo_pre", "home_is_promoted"]]).rename(
        columns={"home_team": "team", "home_elo_pre": "elo", "home_is_promoted": "is_promoted"}
    )
    away = pd.DataFrame(feat_df.loc[:, ["date", "season", "matchday", "away_team", "away_elo_pre", "away_is_promoted"]]).rename(
        columns={"away_team": "team", "away_elo_pre": "elo", "away_is_promoted": "is_promoted"}
    )
    return pd.concat([home, away], ignore_index=True).sort_values(by=["team", "date"]).reset_index(drop=True)


def _plot_contiguous_spells(
    ax: Any,
    dates: pd.Series,
    elos: pd.Series,
    smooth_window: int = 1,
    **plot_kwargs: Any,
) -> None:
    """Plot a club's Elo trajectory broken cleanly across relegations (gaps > 150 days)."""
    dt_s = pd.to_datetime(dates).reset_index(drop=True)
    el_s = pd.Series(elos, dtype=float).reset_index(drop=True)
    if dt_s.empty:
        return
    spell_id = (dt_s.diff() > pd.Timedelta(days=150)).cumsum()
    for _, idx in spell_id.groupby(spell_id).groups.items():
        seg_d = dt_s.loc[idx]
        seg_e = el_s.loc[idx]
        if smooth_window > 1 and len(seg_e) >= smooth_window:
            seg_e = seg_e.rolling(smooth_window, min_periods=1).mean()
        ax.plot(seg_d, seg_e, **plot_kwargs)


def plot_elo_trajectories(feat_df: pd.DataFrame, logger) -> Path:
    long_elo = _team_elo_series(feat_df)
    present_seasons = [s for s in PHASE_1_SEASONS if s in set(feat_df["season"].astype(str).unique())]
    n_s = len(present_seasons)

    spotlight = {
        "Manchester City": ("#0072B2", "Man City"),
        "Arsenal": ("#D55E00", "Arsenal"),
        "Liverpool": ("#009E73", "Liverpool"),
        "Chelsea": ("#56B4E9", "Chelsea"),
        "Aston Villa": ("#CC79A7", "Aston Villa"),
        "Manchester United": ("#E69F00", "Man Utd"),
    }

    fig, ax = plt.subplots(figsize=(15.0 if n_s > 8 else 14.0, 6.8))
    smooth_w = 4 if n_s >= 15 else (2 if n_s >= 9 else 1)

    # Background context lines broken cleanly across relegated years (zero diagonal bridge lines!)
    for team, grp in long_elo.groupby("team"):
        if team not in spotlight:
            g_df = pd.DataFrame(grp)
            _plot_contiguous_spells(
                ax,
                pd.Series(g_df["date"]),
                pd.Series(g_df["elo"]),
                smooth_window=smooth_w,
                color=LIGHT_GRAY,
                linewidth=0.75 if n_s > 8 else 0.9,
                alpha=0.45 if n_s > 8 else 0.80,
                zorder=1,
            )

    # Shaded Val and Test regions
    val_dates = pd.Series(feat_df.loc[feat_df["season"] == "2024-25", "date"])
    test_dates = pd.Series(feat_df.loc[feat_df["season"] == "2025-26", "date"])
    val_start: Any = pd.to_datetime(val_dates).min()
    test_start: Any = pd.to_datetime(test_dates).min()
    min_date: Any = pd.to_datetime(feat_df["date"]).min()
    max_date: Any = pd.to_datetime(feat_df["date"]).max()
    span_days = max(365, int((max_date - min_date).days))
    pad_right_days = max(215, int(span_days * 0.145))
    label_offset_days = max(18, int(span_days * 0.012))

    ax.axvspan(val_start, test_start, color="#FEF3C7", alpha=0.62, zorder=0)
    ax.axvspan(test_start, max_date + pd.Timedelta(days=15), color="#DCFCE7", alpha=0.62, zorder=0)

    val_mid: Any = val_start + (test_start - val_start) / 2
    test_mid: Any = test_start + (max_date - test_start) / 2
    if n_s <= 8:
        ax.text(val_mid, 1862, "Validation\n(2024-25)", fontsize=8.8, fontweight="bold",
                color="#B45309", ha="center", va="top")
        ax.text(test_mid, 1862, "Test\n(2025-26)", fontsize=8.8, fontweight="bold",
                color="#15803D", ha="center", va="top")
    else:
        # Compact centered staggered pills so narrow 1-year bands on 10-20yr axes never collide!
        ax.text(
            val_mid, 1872, "Val\n24-25",
            fontsize=7.8, fontweight="bold", color="#B45309", ha="center", va="top",
            bbox=dict(boxstyle="round,pad=0.20", facecolor="#FFFBEB", edgecolor="#F59E0B", linewidth=0.8, alpha=0.96),
            zorder=5,
        )
        ax.text(
            test_mid, 1820, "Test\n25-26",
            fontsize=7.8, fontweight="bold", color="#15803D", ha="center", va="top",
            bbox=dict(boxstyle="round,pad=0.20", facecolor="#F0FDF4", edgecolor="#22C55E", linewidth=0.8, alpha=0.96),
            zorder=5,
        )

    # Subtle summer off-season vertical dividers (guarded against empty/missing seasons)
    for s in present_seasons[1:]:
        s_dates = pd.Series(feat_df.loc[feat_df["season"] == s, "date"]).dropna()
        if not s_dates.empty:
            s_start: Any = pd.to_datetime(s_dates).min()
            if pd.notna(s_start):
                ax.axvline(s_start, color="#CBD5E1", linestyle=":", linewidth=0.85, alpha=0.75, zorder=1)

    ax.axhline(1500.0, color=MUTED_GRAY, linestyle="--", linewidth=1.0, alpha=0.75)

    # Highlighted focal clubs with contiguous spells + non-overlapping direct right-edge labels
    end_points: list[tuple[float, Any, str, str]] = []
    lw_spot = 1.95 if n_s >= 15 else 2.25
    for team, (color, short) in spotlight.items():
        grp = pd.DataFrame(long_elo.loc[long_elo["team"] == team])
        if grp.empty:
            continue
        _plot_contiguous_spells(
            ax,
            pd.Series(grp["date"]),
            pd.Series(grp["elo"]),
            smooth_window=smooth_w,
            color=color,
            linewidth=lw_spot,
            zorder=3,
        )
        end_points.append((float(grp["elo"].to_numpy(dtype=float)[-1]), grp["date"].iloc[-1], short, color))

    # Spread right-edge labels vertically with generous 26-Elo separation so adjacent clubs never crowd
    end_points.sort(key=lambda x: x[0])
    adjusted_y: list[float] = []
    min_sep = 26.0
    for val, dt, short, color in end_points:
        y_pos = val
        if adjusted_y and (y_pos - adjusted_y[-1]) < min_sep:
            y_pos = adjusted_y[-1] + min_sep
        adjusted_y.append(y_pos)
        ax.text(max_date + pd.Timedelta(days=label_offset_days), y_pos, f"{short} ({val:.0f})",  # type: ignore[arg-type]
                color=color, fontsize=9.4, fontweight="bold", va="center")

    ax.set_xlim(min_date - pd.Timedelta(days=20), max_date + pd.Timedelta(days=pad_right_days))  # type: ignore[arg-type]
    ax.set_ylim(1280, 1888)
    ax.grid(axis="x", visible=False)

    # Explicit x-ticks strictly within actual match years (prevents phantom '2028' tick in label margin!)
    start_yr = int(min_date.year)
    end_yr = int(max_date.year)
    if n_s <= 8:
        tick_dates: list[Any] = [pd.Timestamp(f"{yr}-08-15") for yr in range(start_yr, end_yr)]
        ax.set_xticks(mdates.date2num(tick_dates))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    else:
        step_yr = 1 if n_s <= 12 else 2
        tick_dates = [
            pd.Timestamp(f"{yr}-08-15")
            for yr in range(start_yr, end_yr + 1, step_yr)
            if pd.Timestamp(f"{yr}-08-15") <= max_date + pd.Timedelta(days=30)
        ]
        ax.set_xticks(mdates.date2num(tick_dates))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    ax.set_ylabel("Pre-Match Custom EPL Elo Rating")
    ax.set_xlabel("")

    smooth_note = f" | {smooth_w}-match smoothing for multi-decade clarity" if smooth_w > 1 else ""
    add_header_and_footer(
        fig,
        f"{len(present_seasons)}-Season Elo Strength Trajectories Across the Premier League",
        f"{PHASE} | Custom pre-match EPL Elo (K=24, HomeAdv=+60, Championship priors{smooth_note})",
    )
    fig.subplots_adjust(top=0.84, bottom=0.11, left=0.06, right=0.98)
    return save_fig(fig, VISUALIZATIONS_DIR / "05_elo_trajectories_top_clubs.png", logger)


def plot_elo_distribution_by_season(feat_df: pd.DataFrame, logger) -> Path:
    present_seasons = [s for s in PHASE_1_SEASONS if s in set(feat_df["season"].astype(str).unique())]
    n_s = len(present_seasons)
    long_elo = _team_elo_series(feat_df)
    end_elo = long_elo.groupby(["season", "team"], as_index=False)["elo"].last()

    fig_w = max(11.0, 0.68 * n_s + 3.4)
    fig, ax = plt.subplots(figsize=(fig_w, 5.8))
    max_fs = 8.5 if n_s <= 8 else (7.6 if n_s <= 12 else 6.8)
    for i, season in enumerate(present_seasons):
        vals = end_elo.loc[end_elo["season"] == season, "elo"].to_numpy(dtype=float)
        if len(vals) == 0:
            continue
        ax.boxplot(
            vals,
            positions=[i],
            widths=0.44,
            patch_artist=True,
            boxprops=dict(facecolor="#E3F2FD", edgecolor=HOME_COLOR, linewidth=1.3),
            medianprops=dict(color=AWAY_COLOR, linewidth=2.2),
            whiskerprops=dict(color=HOME_COLOR, linewidth=1.1),
            capprops=dict(color=HOME_COLOR, linewidth=1.1),
            showfliers=False,
        )
        jitter = np.random.default_rng(42 + i).uniform(-0.12, 0.12, size=len(vals))
        ax.scatter(np.full(len(vals), i) + jitter, vals, color=HOME_COLOR, alpha=0.65, s=30 if n_s > 10 else 36, zorder=3)
        lbl_txt = f"Max: {vals.max():.0f}" if n_s <= 10 else f"{vals.max():.0f}"
        ax.text(i, vals.max() + 14, lbl_txt, ha="center", fontsize=max_fs, color=CHARCOAL, fontweight="bold")

    ax.axhline(1500.0, color=MUTED_GRAY, linestyle="--", linewidth=1.0)
    ax.set_xticks(range(n_s))
    if n_s <= 7:
        ax.set_xticklabels(present_seasons, fontsize=10.5)
    else:
        ax.set_xticklabels(present_seasons, fontsize=8.8, rotation=32, ha="right")
    ax.set_ylabel("End-of-Season Pre-Match Elo Rating")
    ax.set_ylim(1250, 1885)
    ax.grid(axis="x", visible=False)

    add_header_and_footer(
        fig,
        "League Strength Spread Remains Wide Between Title Contenders and Relegation Sides",
        f"Distribution of 20 clubs' final Elo ratings per season ({PHASE})",
    )
    fig.subplots_adjust(top=0.83, bottom=0.17 if n_s > 7 else 0.13, left=0.07, right=0.97)
    return save_fig(fig, VISUALIZATIONS_DIR / "06_elo_distribution_by_season.png", logger)


def plot_attack_vs_defense_quadrant(clean_df: pd.DataFrame, logger) -> Path:
    val_season = VAL_SEASONS[0]
    sub = clean_df[clean_df["season"] == val_season].copy()

    home = pd.DataFrame({
        "team": sub["home_team"],
        "gf": sub["home_goals"].astype(float),
        "ga": sub["away_goals"].astype(float),
        "sot": sub["home_sot"].astype(float),
        "pts": np.where(sub["result"] == "H", 3.0, np.where(sub["result"] == "D", 1.0, 0.0)),
    })
    away = pd.DataFrame({
        "team": sub["away_team"],
        "gf": sub["away_goals"].astype(float),
        "ga": sub["home_goals"].astype(float),
        "sot": sub["away_sot"].astype(float),
        "pts": np.where(sub["result"] == "A", 3.0, np.where(sub["result"] == "D", 1.0, 0.0)),
    })
    tbl = pd.concat([home, away], ignore_index=True).groupby("team", as_index=False).agg(
        gf_pg=("gf", "mean"),
        ga_pg=("ga", "mean"),
        sot_pg=("sot", "mean"),
        points=("pts", "sum"),
    )

    fig, ax = plt.subplots(figsize=(11.5, 7.2))
    sc = ax.scatter(
        tbl["gf_pg"], tbl["ga_pg"],
        s=tbl["sot_pg"] * 38,
        c=tbl["points"], cmap="viridis",
        edgecolors=CHARCOAL, linewidth=0.9, alpha=0.9, zorder=3,
    )
    cbar = fig.colorbar(sc, ax=ax, pad=0.02, shrink=0.82)
    cbar.set_label("Total League Points", fontsize=10)

    med_gf = float(tbl["gf_pg"].to_numpy(dtype=float).mean())
    med_ga = float(np.median(tbl["ga_pg"].to_numpy(dtype=float)))
    med_gf = float(np.median(tbl["gf_pg"].to_numpy(dtype=float)))
    ax.axvline(med_gf, color=MUTED_GRAY, linestyle="--", linewidth=1.1)
    ax.axhline(med_ga, color=MUTED_GRAY, linestyle="--", linewidth=1.1)

    # Invert Y so UP = stronger defense (fewer goals conceded)
    ax.invert_yaxis()

    # Label every club cleanly with targeted offsets for tight clusters
    short_names = {
        "Brighton & Hove Albion": "Brighton",
        "Wolverhampton Wanderers": "Wolves",
        "Nottingham Forest": "Forest",
        "Tottenham Hotspur": "Spurs",
        "Manchester City": "Man City",
        "Manchester United": "Man Utd",
        "Newcastle United": "Newcastle",
        "West Ham United": "West Ham",
        "Crystal Palace": "Palace",
        "Leicester City": "Leicester",
        "Ipswich Town": "Ipswich",
    }
    custom_offsets = {
        "Arsenal": (-48, 2),
        "Liverpool": (-56, -4),
        "Forest": (-44, 6),
        "Bournemouth": (8, -4),
        "Southampton": (8, 5),
        "Brighton": (8, -6),
        "Brentford": (8, 5),
    }
    for r in tbl.to_dict(orient="records"):
        t_str = str(r["team"])
        lbl = short_names.get(t_str, t_str)
        dx, dy = custom_offsets.get(lbl, (7, 4))
        ax.annotate(
            lbl, (float(r["gf_pg"]), float(r["ga_pg"])),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=8.8, fontweight="bold", color=CHARCOAL,
        )

    gf_arr = tbl["gf_pg"].to_numpy(dtype=float)
    ga_arr = tbl["ga_pg"].to_numpy(dtype=float)
    ax.set_xlim(float(gf_arr.min()) - 0.12, float(gf_arr.max()) + 0.16)
    ax.set_ylim(float(ga_arr.max()) + 0.16, float(ga_arr.min()) - 0.14)
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    ax.text(xlim[1] - 0.03, ylim[1] + 0.04, "ELITE\nStrong Attack + Strong Defense",
            ha="right", va="top", fontsize=9, fontweight="bold", color=ACCENT_GREEN, alpha=0.85)
    ax.text(xlim[0] + 0.03, ylim[0] - 0.36, "RELEGATION DANGER\nWeak Attack + Leaky Defense",
            ha="left", va="bottom", fontsize=9, fontweight="bold", color=AWAY_COLOR, alpha=0.85)

    ax.set_xlabel("Goals Scored per Match (Attack Strength →)")
    ax.set_ylabel("Goals Conceded per Match (↑ Better Defense)")

    add_header_and_footer(
        fig,
        f"Attack vs. Defense Quadrant Map — Validation Season ({val_season})",
        "Bubble size = Shots on Target / match | Color = Final League Points | Dashed lines = League medians",
    )
    fig.subplots_adjust(top=0.86, bottom=0.11, left=0.08, right=0.95)
    return save_fig(fig, VISUALIZATIONS_DIR / "07_attack_vs_defense_quadrant.png", logger)


def plot_promoted_clubs_elo_curve(feat_df: pd.DataFrame, logger) -> Path:
    long_elo = _team_elo_series(feat_df)
    grp = long_elo.groupby(["is_promoted", "matchday"], as_index=False)["elo"].agg(["mean", "std"]).reset_index()

    fig, ax = plt.subplots(figsize=(11.5, 5.6))
    for flag, label, color in (
        (0, "Established Premier League Clubs", HOME_COLOR),
        (1, "Newly Promoted Clubs (Championship Priors)", AWAY_COLOR),
    ):
        sub = pd.DataFrame(grp.loc[grp["is_promoted"] == flag]).sort_values(by="matchday")
        ax.plot(sub["matchday"], sub["mean"], color=color, linewidth=2.4, label=label)
        ax.fill_between(
            sub["matchday"],
            sub["mean"] - sub["std"],
            sub["mean"] + sub["std"],
            color=color, alpha=0.16,
        )

    ax.axhline(1500.0, color=MUTED_GRAY, linestyle="--", linewidth=1.0)
    ax.set_xlim(1, 38)
    ax.set_xlabel("Season Matchday (1 → 38)")
    ax.set_ylabel("Mean Pre-Match Elo Rating (± 1 SD)")
    ax.legend(loc="upper right")

    add_header_and_footer(
        fig,
        "Newly Promoted Clubs Start Well Below League Mean and Face a Steep Survival Gap",
        f"Average pre-match Elo trajectory across Matchdays 1–38 ({PHASE}) | Shaded band = ±1 SD",
    )
    fig.subplots_adjust(top=0.82, bottom=0.14, left=0.08, right=0.97)
    return save_fig(fig, VISUALIZATIONS_DIR / "08_promoted_clubs_elo_curve.png", logger)


def main():
    started = time.monotonic()
    apply_pub_style()
    logger = get_file_logger("02_plot_team_strength", "02_plot_team_strength")
    print_banner(
        "02_plot_team_strength — Elo Trajectories, Quadrants & Promoted Curves",
        [f"[cyan]Exporting 4 charts at 300 DPI -> {VISUALIZATIONS_DIR}[/cyan]"],
        border_style="magenta",
    )

    clean_df = pd.read_parquet(DATA_PROCESSED_DIR / "matches_clean.parquet")
    feat_df = pd.read_parquet(DATA_PROCESSED_DIR / "matches_features.parquet")

    jobs = [
        ("Elo Trajectories (Spotlight)", lambda: plot_elo_trajectories(feat_df, logger)),
        ("Elo Spread by Season", lambda: plot_elo_distribution_by_season(feat_df, logger)),
        ("Attack vs Defense Quadrant", lambda: plot_attack_vs_defense_quadrant(clean_df, logger)),
        ("Promoted Clubs Cold-Start Curve", lambda: plot_promoted_clubs_elo_curve(feat_df, logger)),
    ]

    saved = []
    with make_progress() as progress:
        task = progress.add_task("[bold magenta]Generating Strength Charts[/bold magenta]", total=len(jobs))
        for label, fn in jobs:
            path = fn()
            saved.append((label, path.name, f"{path.stat().st_size / 1024:.1f} KB"))
            progress.advance(task)

    table = make_table(
        f"Team Strength Charts Exported ({time.monotonic() - started:.2f}s)",
        [("Chart", "left", "bold"), ("File", "left", "magenta"), ("Size", "right", "green")],
    )
    for row in saved:
        table.add_row(*row)
    console.print()
    console.print(table)
    console.print(f"[dim]Full log -> {LOGS_DIR / '02_plot_team_strength.log'}[/dim]\n")


if __name__ == "__main__":
    main()

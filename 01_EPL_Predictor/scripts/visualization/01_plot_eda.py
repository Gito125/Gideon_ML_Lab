# ==============================================================================
# FILE: scripts/visualization/01_plot_eda.py
# PURPOSE: Publication-quality Exploratory Data Analysis (EDA) charts for Phase 1
# ==============================================================================

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for path in (PROJECT_ROOT, SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.config import (
    ACTIVE_PHASE,
    DATA_PROCESSED_DIR,
    LOGS_DIR,
    PHASE,
    PHASE_1_SEASONS,
    TEST_SEASONS,
    VAL_SEASONS,
    VISUALIZATIONS_DIR,
)
from scripts.utils.terminal_ui import console, get_file_logger, make_progress, make_table, print_banner
from scripts.visualization.viz_style import (
    ACCENT_AMBER,
    AWAY_COLOR,
    CHARCOAL,
    DRAW_COLOR,
    HOME_COLOR,
    MUTED_GRAY,
    add_header_and_footer,
    apply_pub_style,
    save_fig,
)


def plot_outcomes_by_season(df: pd.DataFrame, logger) -> Path:
    present_seasons = [s for s in PHASE_1_SEASONS if s in set(df["season"].astype(str).unique())]
    n_s = len(present_seasons)
    ct = pd.crosstab(df["season"], df["result"], normalize="index").reindex(index=present_seasons, columns=["H", "D", "A"]).fillna(0.0) * 100

    fig_w = max(11.5, 0.72 * n_s + 3.5)
    fig, ax = plt.subplots(figsize=(fig_w, 6.2))
    x = np.arange(n_s)
    width = 0.58 if n_s <= 7 else (0.64 if n_s <= 12 else 0.70)
    lbl_fs = 10.0 if n_s <= 7 else (8.4 if n_s <= 12 else 7.2)
    lbl_rot = 90 if n_s > 12 else 0

    bottoms = np.zeros(n_s)
    for code, label, color in (("H", "Home Win", HOME_COLOR), ("D", "Draw", DRAW_COLOR), ("A", "Away Win", AWAY_COLOR)):
        vals = ct[code].to_numpy()
        bars = ax.bar(x, vals, width, bottom=bottoms, label=label, color=color, edgecolor="white", linewidth=1.1)
        for bar, val, b in zip(bars, vals, bottoms):
            if val >= 10.0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    b + val / 2,
                    f"{val:.1f}%" if n_s <= 12 else f"{val:.0f}%",
                    ha="center", va="center", color="white", fontweight="bold",
                    fontsize=lbl_fs, rotation=lbl_rot,
                )
        bottoms += vals

    avg_home = float((df["result"].to_numpy() == "H").mean() * 100.0)
    ax.axhline(avg_home, color=CHARCOAL, linestyle="--", linewidth=1.3, alpha=0.85)
    ax.text(
        n_s - 0.52,
        101.6,
        f"{n_s}-Season Home Win Avg: {avg_home:.1f}% (dashed line)",
        ha="right", va="bottom", fontsize=9.2, fontweight="bold", color=CHARCOAL,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CCCCCC", alpha=0.95),
    )

    split_tags = [
        "Test" if s in TEST_SEASONS else ("Val" if s in VAL_SEASONS else "Train")
        for s in present_seasons
    ]
    ax.set_xticks(x)
    if n_s <= 7:
        ax.set_xticklabels([f"{s}\n({tag})" for s, tag in zip(present_seasons, split_tags)], fontsize=10)
    else:
        ax.set_xticklabels(
            [f"{s} [{tag[0] if tag != 'Test' else 'T*'}]" for s, tag in zip(present_seasons, split_tags)],
            fontsize=8.8, rotation=32, ha="right",
        )
    ax.set_ylim(0, 108)
    ax.set_ylabel("Share of Matches (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=3, frameon=False)
    ax.grid(axis="x", visible=False)

    add_header_and_footer(
        fig,
        f"Home Wins Consistently Lead Across All {n_s} Premier League Seasons",
        f"{PHASE} | 380 matches per season (n = {len(df):,}) | Chronological Train / Val (2024-25) / Test (2025-26) splits",
    )
    fig.subplots_adjust(top=0.82, bottom=0.17 if n_s > 7 else 0.14, left=0.07, right=0.97)
    return save_fig(fig, VISUALIZATIONS_DIR / "01_outcomes_by_season.png", logger)


def plot_goals_and_sot_distributions(df: pd.DataFrame, logger) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6))

    # Left panel: discrete goals (0..5+)
    h_goals = df["home_goals"].clip(upper=5).value_counts(normalize=True).reindex(range(6), fill_value=0) * 100
    a_goals = df["away_goals"].clip(upper=5).value_counts(normalize=True).reindex(range(6), fill_value=0) * 100
    idx = np.arange(6)
    w = 0.38
    ax1.bar(idx - w / 2, h_goals.values, w, label=f"Home (mean = {df['home_goals'].mean():.2f})", color=HOME_COLOR, alpha=0.92)
    ax1.bar(idx + w / 2, a_goals.values, w, label=f"Away (mean = {df['away_goals'].mean():.2f})", color=AWAY_COLOR, alpha=0.92)
    ax1.set_xticks(idx)
    ax1.set_xticklabels(["0", "1", "2", "3", "4", "5+"])
    ax1.set_xlabel("Goals Scored in Match")
    ax1.set_ylabel("Share of Matches (%)")
    ax1.set_title("Full-Time Goals Scored: Home vs. Away", pad=10)
    ax1.legend(loc="upper right")
    ax1.grid(axis="x", visible=False)

    # Right panel: Shots on Target distribution (continuous KDE + mean markers)
    h_sot = np.minimum(df["home_sot"].astype(float), df["home_shots"].astype(float))
    a_sot = np.minimum(df["away_sot"].astype(float), df["away_shots"].astype(float))
    sns.kdeplot(h_sot, ax=ax2, color=HOME_COLOR, fill=True, alpha=0.35, linewidth=2.0,
                label=f"Home SOT (mean = {h_sot.mean():.2f})")
    sns.kdeplot(a_sot, ax=ax2, color=AWAY_COLOR, fill=True, alpha=0.35, linewidth=2.0,
                label=f"Away SOT (mean = {a_sot.mean():.2f})")
    ax2.axvline(h_sot.mean(), color=HOME_COLOR, linestyle="--", linewidth=1.4)
    ax2.axvline(a_sot.mean(), color=AWAY_COLOR, linestyle="--", linewidth=1.4)
    ax2.set_xlim(0, 14)
    ax2.set_xlabel("Shots on Target per Match")
    ax2.set_ylabel("Density")
    ax2.set_title("Shots on Target Distribution: Home vs. Away", pad=10)
    ax2.legend(loc="upper right")

    add_header_and_footer(
        fig,
        f"Home Teams Generate More Goals and Shots on Target Across {len(df):,} Matches",
        f"{PHASE} | Clear positive home-venue shift in both scoring and shot quality",
    )
    fig.subplots_adjust(top=0.80, bottom=0.14, left=0.06, right=0.97, wspace=0.22)
    return save_fig(fig, VISUALIZATIONS_DIR / "02_goals_and_sot_distributions.png", logger)


def plot_home_advantage_metrics(df: pd.DataFrame, logger) -> Path:
    h_pts = np.where(df["result"] == "H", 3.0, np.where(df["result"] == "D", 1.0, 0.0)).mean()
    a_pts = np.where(df["result"] == "A", 3.0, np.where(df["result"] == "D", 1.0, 0.0)).mean()

    metrics = [
        ("Total Shots / Match", df["home_shots"].mean(), df["away_shots"].mean()),
        ("Corners / Match", df["home_corners"].mean(), df["away_corners"].mean()),
        ("Shots on Target / Match", df["home_sot"].mean(), df["away_sot"].mean()),
        ("Points / Match", h_pts, a_pts),
        ("Goals / Match", df["home_goals"].mean(), df["away_goals"].mean()),
    ]
    labels = [m[0] for m in metrics][::-1]
    h_vals = np.array([m[1] for m in metrics][::-1])
    a_vals = np.array([m[2] for m in metrics][::-1])
    y = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(11.0, 5.4))
    ax.hlines(y, a_vals, h_vals, color="#B0BEC5", linewidth=3.0, zorder=1)
    ax.scatter(a_vals, y, color=AWAY_COLOR, s=110, label="Away Average", zorder=3)
    ax.scatter(h_vals, y, color=HOME_COLOR, s=110, label="Home Average", zorder=3)

    for yi, hv, av in zip(y, h_vals, a_vals):
        diff = float(hv - av)
        ax.text(float(av) - 0.35, float(yi), f"{av:.2f}", ha="right", va="center", fontsize=9.5, color=AWAY_COLOR, fontweight="bold")
        ax.text(float(hv) + 0.35, float(yi), f"{hv:.2f}  (+{diff:.2f})", ha="left", va="center", fontsize=9.5, color=HOME_COLOR, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10.5)
    ax.set_xlim(0, max(h_vals) * 1.24)
    ax.set_xlabel("Per-Match Average")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="y", visible=False)

    add_header_and_footer(
        fig,
        "Home Advantage Shows Up in Every Major Attacking Metric",
        f"Dumbbell comparison of Home vs. Away averages across {len(df):,} EPL matches ({PHASE_1_SEASONS[0]} to {PHASE_1_SEASONS[-1]})",
    )
    fig.subplots_adjust(top=0.82, bottom=0.14, left=0.22, right=0.96)
    return save_fig(fig, VISUALIZATIONS_DIR / "03_home_advantage_metrics.png", logger)


def plot_data_completeness_audit(df: pd.DataFrame, logger) -> Path:
    groups = {
        "Fixtures & Scores (OF + FD)": ["season", "date", "home_team", "away_team", "home_goals", "away_goals"],
        "Half-Time Goals (OF + FD)": ["ht_home_goals", "ht_away_goals"],
        "Shots & Shots on Target (FD E0)": ["home_shots", "away_shots", "home_sot", "away_sot"],
        "Corners, Fouls & Cards (FD E0)": ["home_corners", "away_corners", "home_fouls", "away_fouls", "home_yellow", "away_yellow"],
        "Bookmaker Benchmark Odds (FD E0)": ["odds_avg_h", "odds_avg_d", "odds_avg_a"],
        "External ClubElo (Optional)": ["home_clubelo_pre", "away_clubelo_pre"],
        "Understat xG / PPDA (Optional)": ["home_xg", "away_xg", "home_ppda", "away_ppda"],
    }
    names = list(groups.keys())[::-1]
    pcts = [float(df[[c for c in groups[n] if c in df.columns]].notna().mean().mean() * 100) for n in names]
    colors = [HOME_COLOR if p == 100.0 else (ACCENT_AMBER if p > 0 else "#CBD5E1") for p in pcts]

    fig, ax = plt.subplots(figsize=(11.0, 5.2))
    bars = ax.barh(names, pcts, color=colors, height=0.58, edgecolor="white")
    for bar, p in zip(bars, pcts):
        label = f"{p:.1f}%" if p > 0 else "0.0% (replaced by custom Elo & SOT)"
        ax.text(min(p + 1.5, 102), bar.get_y() + bar.get_height() / 2, label,
                va="center", ha="left", fontsize=9.5, fontweight="bold", color=CHARCOAL if p > 0 else MUTED_GRAY)

    ax.set_xlim(0, 118)
    ax.set_xlabel("Non-Null Completeness (%)")
    ax.grid(axis="y", visible=False)

    add_header_and_footer(
        fig,
        f"Core Match, Shot, and Odds Data Are 100% Complete Across Phase {ACTIVE_PHASE}",
        f"Field-group coverage audit across {len(df):,} matches ({PHASE_1_SEASONS[0]} to {PHASE_1_SEASONS[-1]}) in data/processed/matches_clean.parquet",
    )
    fig.subplots_adjust(top=0.82, bottom=0.14, left=0.31, right=0.96)
    return save_fig(fig, VISUALIZATIONS_DIR / "04_data_completeness_audit.png", logger)


def main():
    started = time.monotonic()
    apply_pub_style()
    logger = get_file_logger("01_plot_eda", "01_plot_eda")
    print_banner(
        f"01_plot_eda — Publication-Grade Phase {ACTIVE_PHASE} EDA Charts",
        [f"[cyan]Exporting 4 charts at 300 DPI -> {VISUALIZATIONS_DIR}[/cyan]"],
        border_style="cyan",
    )

    df = pd.read_parquet(DATA_PROCESSED_DIR / "matches_clean.parquet")
    jobs = [
        ("Outcomes by Season", plot_outcomes_by_season),
        ("Goals & SOT Distributions", plot_goals_and_sot_distributions),
        ("Home Advantage Dumbbell", plot_home_advantage_metrics),
        ("Data Completeness Audit", plot_data_completeness_audit),
    ]

    saved = []
    with make_progress() as progress:
        task = progress.add_task("[bold cyan]Generating EDA Charts[/bold cyan]", total=len(jobs))
        for label, fn in jobs:
            path = fn(df, logger)
            saved.append((label, path.name, f"{path.stat().st_size / 1024:.1f} KB"))
            progress.advance(task)

    table = make_table(
        f"EDA Charts Exported ({time.monotonic() - started:.2f}s)",
        [("Chart", "left", "bold"), ("File", "left", "cyan"), ("Size", "right", "green")],
    )
    for row in saved:
        table.add_row(*row)
    console.print()
    console.print(table)
    console.print(f"[dim]Full log -> {LOGS_DIR / '01_plot_eda.log'}[/dim]\n")


if __name__ == "__main__":
    main()

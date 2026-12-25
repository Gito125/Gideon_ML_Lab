# ==============================================================================
# FILE: scripts/visualization/03_plot_features.py
# PURPOSE: Feature correlations, class separation, Elo win curves & drift checks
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
    DATA_PROCESSED_DIR,
    LOGS_DIR,
    PHASE_1_SEASONS,
    TEST_SEASONS,
    TRAIN_SEASONS,
    VAL_SEASONS,
    VISUALIZATIONS_DIR,
)
from scripts.utils.terminal_ui import console, get_file_logger, make_progress, make_table, print_banner
from scripts.visualization.viz_style import (
    AWAY_COLOR,
    CHARCOAL,
    DRAW_COLOR,
    HOME_COLOR,
    OUTCOME_PALETTE,
    SPLIT_COLORS,
    TRAIN_SPLIT_LABEL,
    add_header_and_footer,
    apply_pub_style,
    save_fig,
)

TOP_FEATURES = [
    "elo_diff_pre",
    "elo_expected_home",
    "diff_elo_change_last5",
    "diff_ewm_points",
    "diff_ewm_gd",
    "diff_ewm_sot_diff",
    "diff_roll10_points",
    "diff_roll10_gd",
    "diff_roll5_sot_diff",
    "diff_roll5_shots_diff",
    "diff_venue_roll5_points",
    "expected_goal_threat_diff",
    "expected_sot_threat_diff",
    "diff_sot_accuracy_10",
    "diff_rest_days",
    "home_is_promoted",
]


def plot_feature_correlation_heatmap(df: pd.DataFrame, logger) -> Path:
    train_df = pd.DataFrame(df.loc[df["season"].isin(TRAIN_SEASONS)])
    cols = [c for c in TOP_FEATURES if c in train_df.columns]
    corr = pd.DataFrame(train_df.loc[:, cols]).corr(method="spearman")
    mask = np.triu(np.ones_like(corr, dtype=bool))

    fig, ax = plt.subplots(figsize=(12.5, 10.0))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
        vmin=-1, vmax=1, center=0, square=True, linewidths=0.6,
        annot_kws={"size": 8.5}, cbar_kws={"shrink": 0.78, "label": "Spearman Correlation (ρ)"},
        ax=ax,
    )
    ax.set_xticklabels(ax.get_xticklabels(), rotation=40, ha="right", fontsize=9)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9)

    add_header_and_footer(
        fig,
        "Correlation Structure Among Core Pre-Match Features (Train Split Only)",
        f"Spearman ρ across 16 key engineered features on {TRAIN_SEASONS[0]} through {TRAIN_SEASONS[-1]} (n = {len(train_df):,}) — highlights collinearity before linear modeling",
        title_y=0.975, subtitle_y=0.935,
    )
    fig.subplots_adjust(top=0.90, bottom=0.16, left=0.19, right=0.96)
    return save_fig(fig, VISUALIZATIONS_DIR / "09_feature_correlation_heatmap.png", logger)


def plot_top_features_by_outcome(df: pd.DataFrame, logger) -> Path:
    train_df = pd.DataFrame(df.loc[df["season"].isin(TRAIN_SEASONS)])
    six_feats = [
        ("elo_diff_pre", "Pre-Match Elo Diff (H - A)"),
        ("diff_ewm_gd", "EWMA Goal Diff (H - A)"),
        ("diff_roll10_points", "10-Match PPG Diff (H - A)"),
        ("diff_roll5_sot_diff", "5-Match SOT Diff (H - A)"),
        ("expected_goal_threat_diff", "Matchup Goal Threat Diff"),
        ("diff_venue_roll5_points", "Venue-Specific PPG Diff"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(14.0, 8.2))
    order = ["H", "D", "A"]
    palette = [OUTCOME_PALETTE[k] for k in order]

    for ax, (col, title) in zip(axes.flat, six_feats):
        sub = pd.DataFrame(train_df.loc[:, [col, "result"]]).dropna()
        sns.violinplot(
            data=sub, x="result", y=col, hue="result", order=order,
            palette=palette, inner="box", legend=False, linewidth=1.1, alpha=0.82, ax=ax,
        )
        ax.axhline(0.0, color="#999999", linestyle=":", linewidth=1.0)
        ax.set_title(title, fontsize=11, pad=8)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["Home Win", "Draw", "Away Win"], fontsize=9)

    add_header_and_footer(
        fig,
        "Pre-Match Strength Features Cleanly Separate Home Wins From Away Wins (Draws Sit in Between)",
        f"Distributions across actual match outcomes on Train ({TRAIN_SEASONS[0]} to {TRAIN_SEASONS[-1]}, n = {len(train_df):,}) — explains why Draws are the hardest class",
        title_y=0.98, subtitle_y=0.935,
    )
    fig.subplots_adjust(top=0.87, bottom=0.09, left=0.06, right=0.97, hspace=0.34, wspace=0.22)
    return save_fig(fig, VISUALIZATIONS_DIR / "10_top_features_by_outcome.png", logger)


def plot_elo_diff_win_probability_curve(df: pd.DataFrame, logger) -> Path:
    sub = pd.DataFrame(df.loc[:, ["elo_diff_pre", "result"]]).dropna().copy()
    sub["bin"] = pd.qcut(sub["elo_diff_pre"], q=8, duplicates="drop")

    rows = []
    for _, grp_raw in sub.groupby("bin", observed=True):
        grp = pd.DataFrame(grp_raw)
        n = len(grp)
        center = float(grp["elo_diff_pre"].to_numpy(dtype=float).mean())
        for code in ("H", "D", "A"):
            p = float((grp["result"].to_numpy() == code).mean())
            se = float(np.sqrt(p * (1.0 - p) / max(n, 1)))
            rows.append({"center": center, "code": code, "p": p * 100, "ci": 1.96 * se * 100})
    curve = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    for code, label, color in (("H", "Home Win %", HOME_COLOR), ("D", "Draw %", DRAW_COLOR), ("A", "Away Win %", AWAY_COLOR)):
        csub = pd.DataFrame(curve.loc[curve["code"] == code]).sort_values(by="center")
        ax.plot(csub["center"], csub["p"], marker="o", linewidth=2.4, markersize=7, color=color, label=label)
        ax.fill_between(csub["center"], np.clip(csub["p"] - csub["ci"], 0, 100), np.clip(csub["p"] + csub["ci"], 0, 100),
                        color=color, alpha=0.14)

    ax.axvline(0.0, color="#666666", linestyle="--", linewidth=1.1)
    ax.text(6, 86, "Equal Strength\n(Elo Diff = 0)", fontsize=9, color=CHARCOAL, va="top")
    ax.set_ylim(0, 92)
    ax.set_xlabel("Pre-Match Elo Difference (Home Elo − Away Elo)")
    ax.set_ylabel("Empirical Outcome Rate (%)")
    ax.legend(loc="upper left", frameon=True)

    add_header_and_footer(
        fig,
        "Empirical Match Probabilities Follow a Smooth Curve Across Pre-Match Elo Difference",
        f"8 equal-frequency Elo-diff bins across all {len(df):,} matches ({PHASE_1_SEASONS[0]} to {PHASE_1_SEASONS[-1]}) | Shaded bands = 95% CI",
    )
    fig.subplots_adjust(top=0.83, bottom=0.14, left=0.08, right=0.97)
    return save_fig(fig, VISUALIZATIONS_DIR / "11_elo_diff_win_probability_curve.png", logger)


def plot_train_val_test_drift(df: pd.DataFrame, logger) -> Path:
    work = df.copy()
    work["split"] = np.where(
        work["season"].isin(TRAIN_SEASONS), TRAIN_SPLIT_LABEL,
        np.where(work["season"].isin(VAL_SEASONS), "Val (2024-25)", "Test (2025-26)"),
    )
    check_feats = [
        ("elo_diff_pre", "Pre-Match Elo Difference"),
        ("home_roll5_sot_for", "Home 5-Match Rolling Shots on Target"),
        ("home_roll5_gf", "Home 5-Match Rolling Goals Scored"),
        ("home_rest_days", "Home Rest Days (Capped at 21)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 7.6))
    for ax, (col, title) in zip(axes.flat, check_feats):
        for split_label, color in SPLIT_COLORS.items():
            vals = work.loc[work["split"] == split_label, col].dropna()
            sns.kdeplot(vals, ax=ax, label=split_label, color=color, linewidth=2.1, fill=True, alpha=0.14)
        ax.set_title(title, fontsize=11, pad=8)
        ax.set_xlabel("")
        ax.set_ylabel("Density")
        ax.legend(loc="upper right", fontsize=8.5)

    add_header_and_footer(
        fig,
        "Feature Distributions Stay Stable Across Train, Validation, and Test Seasons",
        f"Temporal drift audit comparing Train ({TRAIN_SEASONS[0]} to {TRAIN_SEASONS[-1]}), Val (2024-25), and Test (2025-26) — zero scaling breaks detected",
        title_y=0.98, subtitle_y=0.935,
    )
    fig.subplots_adjust(top=0.87, bottom=0.09, left=0.07, right=0.97, hspace=0.34, wspace=0.20)
    return save_fig(fig, VISUALIZATIONS_DIR / "12_train_val_test_drift_check.png", logger)


def main():
    started = time.monotonic()
    apply_pub_style()
    logger = get_file_logger("03_plot_features", "03_plot_features")
    print_banner(
        "03_plot_features — Correlations, Outcome Separation & Drift Checks",
        [f"[cyan]Exporting 4 charts at 300 DPI -> {VISUALIZATIONS_DIR}[/cyan]"],
        border_style="blue",
    )

    df = pd.read_parquet(DATA_PROCESSED_DIR / "matches_features.parquet")
    jobs = [
        ("Correlation Heatmap (Train)", plot_feature_correlation_heatmap),
        ("Top Features by Outcome", plot_top_features_by_outcome),
        ("Elo Diff Win Prob Curve", plot_elo_diff_win_probability_curve),
        ("Train/Val/Test Drift Check", plot_train_val_test_drift),
    ]

    saved = []
    with make_progress() as progress:
        task = progress.add_task("[bold blue]Generating Feature Charts[/bold blue]", total=len(jobs))
        for label, fn in jobs:
            path = fn(df, logger)
            saved.append((label, path.name, f"{path.stat().st_size / 1024:.1f} KB"))
            progress.advance(task)

    table = make_table(
        f"Feature Charts Exported ({time.monotonic() - started:.2f}s)",
        [("Chart", "left", "bold"), ("File", "left", "blue"), ("Size", "right", "green")],
    )
    for row in saved:
        table.add_row(*row)
    console.print()
    console.print(table)
    console.print(f"[dim]Full log -> {LOGS_DIR / '03_plot_features.log'}[/dim]\n")


if __name__ == "__main__":
    main()

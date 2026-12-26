# ==============================================================================
# FILE: scripts/visualization/03_plot_model_comparison.py
# PURPOSE: Validation Model Leaderboard and Screening Operating-Point Comparison
#          (Charts 06-07 in visualizations/phase{1|2}/)
# ==============================================================================

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    LEADERBOARD_CSV,
    PHASE_CONFIG,
    PHASE_VISUALIZATIONS_DIR,
    ensure_project_dirs,
    phase_log_stem,
)
from scripts.utils.terminal_ui import console, get_file_logger, make_progress, make_table, print_banner
from scripts.visualization.viz_style import (
    ACCENT_AMBER,
    ACCENT_GREEN,
    CHARCOAL,
    HEALTHY_COLOR,
    MUTED_GRAY,
    add_header_and_footer,
    apply_pub_style,
    save_fig,
    style_bar_axes,
)

FAMILY_COLORS: dict[str, str] = {
    "baseline": MUTED_GRAY,
    "single": HEALTHY_COLOR,
    "ensemble": ACCENT_GREEN,
}


def _plot_06_val_leaderboard(df: pd.DataFrame, logger: Any) -> Path:
    ordered = df.sort_values(by=["val_pr_auc", "val_brier"], ascending=[True, False]).reset_index(drop=True)
    y_pos = np.arange(len(ordered))
    colors = [FAMILY_COLORS.get(str(f), HEALTHY_COLOR) for f in ordered["family"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, max(6.2, 0.48 * len(ordered) + 1.8)), sharey=True)
    fig.subplots_adjust(top=0.83, bottom=0.14, left=0.22, right=0.96, wspace=0.14)
    style_bar_axes(ax1, "horizontal")
    style_bar_axes(ax2, "horizontal")

    pr_vals = ordered["val_pr_auc"].to_numpy(dtype=float)
    bars1 = ax1.barh(y_pos, pr_vals, color=colors, height=0.64, edgecolor="white")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(ordered["display_name"].tolist(), fontsize=9.4)
    ax1.set_xlabel("Validation PR-AUC (higher is better)")
    ax1.set_title("Precision-Recall Discrimination", pad=10)
    min_pr = float(np.min(pr_vals))
    max_pr = float(np.max(pr_vals))
    ax1.set_xlim(max(0.0, min_pr * 0.85), min(1.04, max_pr + (max_pr - min_pr * 0.85) * 0.20))
    for bar, v in zip(bars1, pr_vals):
        ax1.text(
            v + 0.005,
            bar.get_y() + bar.get_height() / 2.0,
            f"{v:.4f}",
            va="center",
            ha="left",
            fontsize=8.6,
            fontweight="bold",
            color=CHARCOAL,
        )

    brier_vals = ordered["val_brier"].to_numpy(dtype=float)
    bars2 = ax2.barh(y_pos, brier_vals, color=colors, height=0.64, edgecolor="white")
    ax2.set_xlabel("Validation Brier Score (lower indicates better calibration)")
    ax2.set_title("Probability Calibration Error", pad=10)
    ax2.set_xlim(0.0, float(np.max(brier_vals)) * 1.20)
    for bar, v in zip(bars2, brier_vals):
        ax2.text(
            v + float(np.max(brier_vals)) * 0.016,
            bar.get_y() + bar.get_height() / 2.0,
            f"{v:.4f}",
            va="center",
            ha="left",
            fontsize=8.6,
            fontweight="bold",
            color=CHARCOAL,
        )

    legend_handles = [
        Patch(facecolor=MUTED_GRAY, label="Clinical / Statistical Baseline"),
        Patch(facecolor=HEALTHY_COLOR, label="Single ML Classifier"),
        Patch(facecolor=ACCENT_GREEN, label="Out-of-Fold Ensemble"),
    ]
    ax1.legend(handles=legend_handles, loc="lower right")

    add_header_and_footer(
        fig,
        f"Validation Model Leaderboard | {PHASE_CONFIG['short_label']}",
        "Models ranked by Validation PR-AUC alongside post-hoc calibrated Brier Score",
    )
    return save_fig(fig, PHASE_VISUALIZATIONS_DIR / "06_val_model_leaderboard.png", logger=logger)


def _plot_07_screening_operating_points(df: pd.DataFrame, logger: Any) -> Path:
    non_dummy = df.loc[df["slug"] != "baseline_prevalence"].copy()
    if non_dummy.empty:
        non_dummy = df.copy()
    ordered = non_dummy.sort_values(by="val_screen_specificity", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(ordered))
    height = 0.35

    fig, ax = plt.subplots(figsize=(12.4, max(5.8, 0.48 * len(ordered) + 1.8)))
    fig.subplots_adjust(top=0.82, bottom=0.14, left=0.26, right=0.95)
    style_bar_axes(ax, "horizontal")

    sens_pct = ordered["val_screen_sensitivity"].to_numpy(dtype=float) * 100.0
    spec_pct = ordered["val_screen_specificity"].to_numpy(dtype=float) * 100.0
    thrs = ordered["screen_threshold"].to_numpy(dtype=float)

    ax.barh(y_pos + height / 2.0, sens_pct, height=height, color=ACCENT_GREEN, label="Sensitivity / Recall (Target >= 90%)")
    b_spec = ax.barh(y_pos - height / 2.0, spec_pct, height=height, color=ACCENT_AMBER, label="Specificity (True Negatives Cleared %)")
    ax.axvline(90.0, color=ACCENT_GREEN, linestyle="--", linewidth=1.1, alpha=0.85)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(
        [f"{n} (thr={t:.2f})" for n, t in zip(ordered["display_name"].tolist(), thrs)],
        fontsize=9.2,
    )
    ax.set_xlabel("Validation Rate (%)")
    ax.set_xlim(0, 108)
    ax.legend(loc="lower right")

    for rect, sp in zip(b_spec, spec_pct):
        ax.text(
            sp + 1.0,
            rect.get_y() + rect.get_height() / 2.0,
            f"Spec {sp:.1f}%",
            va="center",
            ha="left",
            fontsize=8.3,
            fontweight="bold",
            color=CHARCOAL,
        )

    add_header_and_footer(
        fig,
        f"High-Sensitivity Screening Operating Points | {PHASE_CONFIG['short_label']}",
        "Decision thresholds calibrated on Validation for >=90% Sensitivity; higher Specificity reduces false referrals",
    )
    return save_fig(fig, PHASE_VISUALIZATIONS_DIR / "07_val_screening_operating_points.png", logger=logger)


def main() -> None:
    ensure_project_dirs()
    apply_pub_style()
    log_name = phase_log_stem("03_plot_model_comparison")
    logger = get_file_logger("03_plot_model_comparison", log_name)
    t_start = time.perf_counter()

    print_banner(
        f"03_plot_model_comparison: Validation Model Comparison | {PHASE_CONFIG['short_label']}",
        [
            f"[cyan]Leaderboard:[/cyan] {LEADERBOARD_CSV.relative_to(PROJECT_ROOT)}",
            f"[cyan]Output:[/cyan]      {PHASE_VISUALIZATIONS_DIR.relative_to(PROJECT_ROOT)}/06..07_*.png",
        ],
        border_style="bright_cyan",
    )

    if not LEADERBOARD_CSV.exists():
        raise FileNotFoundError(
            f"Missing leaderboard: {LEADERBOARD_CSV}. Train models first before plotting comparison."
        )

    full_lb = pd.read_csv(LEADERBOARD_CSV, dtype={"phase": str})
    df = full_lb.loc[full_lb["phase"] == ACTIVE_PHASE].copy()
    if df.empty:
        raise RuntimeError(f"No Phase {ACTIVE_PHASE} rows found in {LEADERBOARD_CSV}.")

    saved: list[Path] = []
    with make_progress() as progress:
        task = progress.add_task(f"[cyan]Rendering Phase {ACTIVE_PHASE} Comparison Charts", total=2)
        saved.append(_plot_06_val_leaderboard(df, logger))
        progress.advance(task)
        saved.append(_plot_07_screening_operating_points(df, logger))
        progress.advance(task)

    elapsed = time.perf_counter() - t_start
    table = make_table(
        f"Phase {ACTIVE_PHASE} Model Comparison Charts ({elapsed:.2f}s)",
        [
            ("Chart File", "left", "bold cyan"),
            ("Size", "right", "white"),
            ("Status", "center", "green"),
        ],
    )
    for p in saved:
        table.add_row(str(p.relative_to(PROJECT_ROOT)), f"{p.stat().st_size / 1024:.1f} KB", "[green]SAVED[/green]")

    console.print()
    console.print(table)


if __name__ == "__main__":
    main()

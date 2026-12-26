# ==============================================================================
# FILE: scripts/visualization/02_plot_risk_factors.py
# PURPOSE: Publication-grade Feature Signal & Multicollinearity Charts (04–05)
#          saved into visualizations/phase{1|2}/
# ==============================================================================

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    AGE_GROUP_COL,
    FEATURES_PARQUET,
    PATIENT_ID_COL,
    PHASE_CONFIG,
    PHASE_VISUALIZATIONS_DIR,
    TARGET_COL,
    ensure_project_dirs,
    phase_log_stem,
)
from scripts.utils.terminal_ui import console, get_file_logger, make_progress, make_table, print_banner
from scripts.visualization.viz_style import (
    CHARCOAL,
    DISEASE_COLOR,
    HEALTHY_COLOR,
    add_header_and_footer,
    apply_pub_style,
    save_fig,
)


def _compute_target_correlations(df: pd.DataFrame, feature_cols: list[str]) -> pd.Series:
    y = df[TARGET_COL].to_numpy(dtype=float)
    corrs: dict[str, float] = {}
    for col in feature_cols:
        x = df[col].to_numpy(dtype=float)
        corrs[col] = float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 0 else 0.0
    return pd.Series(corrs).sort_values(key=lambda s: s.abs(), ascending=False)


def _plot_04_top_risk_correlations(corrs: pd.Series, logger: Any) -> Path:
    top = corrs.head(15).iloc[::-1]  # reverse so strongest is on top
    fig, ax = plt.subplots(figsize=(11.5, 6.8))
    fig.subplots_adjust(top=0.85, bottom=0.12, left=0.26, right=0.94)

    vals = top.to_numpy(dtype=float)
    colors = [DISEASE_COLOR if v >= 0 else HEALTHY_COLOR for v in vals]
    y_pos = np.arange(len(top))
    bars = ax.barh(y_pos, vals, color=colors, height=0.68, edgecolor="white")
    ax.axvline(0.0, color=CHARCOAL, linewidth=1.0)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(list(top.index), fontsize=9.8)
    ax.set_xlabel("Signed Pearson Correlation with Cardiovascular Disease (r)")
    max_abs = float(np.max(np.abs(vals))) if len(vals) else 0.5
    ax.set_xlim(-max_abs * 1.24, max_abs * 1.24)

    for bar, v in zip(bars, vals):
        ha = "left" if v >= 0 else "right"
        offset = max_abs * 0.025 if v >= 0 else -max_abs * 0.025
        ax.text(
            v + offset,
            bar.get_y() + bar.get_height() / 2.0,
            f"{v:+.3f}",
            va="center",
            ha=ha,
            fontsize=8.8,
            fontweight="bold",
            color=CHARCOAL,
        )

    add_header_and_footer(
        fig,
        f"Top 15 Clinical Risk & Protective Predictors — {PHASE_CONFIG['short_label']}",
        "Vermilion = positive correlation (higher CVD risk) | Blue = negative correlation (protective signal)",
        title_y=0.975,
        subtitle_y=0.92,
    )
    return save_fig(fig, PHASE_VISUALIZATIONS_DIR / "04_top_risk_factor_correlations.png", logger=logger)


def _plot_05_correlation_heatmap(df: pd.DataFrame, corrs: pd.Series, logger: Any) -> Path:
    top_cols = list(corrs.head(11).index) + [TARGET_COL]
    corr_mat = pd.DataFrame(df[top_cols]).corr()
    mask = np.triu(np.ones_like(corr_mat, dtype=bool), k=1)

    fig, ax = plt.subplots(figsize=(11.2, 8.8))
    fig.subplots_adjust(top=0.87, bottom=0.14, left=0.18, right=0.95)

    sns.heatmap(
        corr_mat,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        square=True,
        linewidths=0.6,
        cbar_kws={"shrink": 0.78, "label": "Pearson r"},
        annot_kws={"size": 8.5},
        ax=ax,
    )
    ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha="right", fontsize=9.2)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9.2)

    add_header_and_footer(
        fig,
        f"Clinical Feature Multicollinearity Heatmap — {PHASE_CONFIG['short_label']}",
        "Lower-triangle correlation matrix of Top 11 features + target (`heart_disease`)",
        title_y=0.975,
        subtitle_y=0.935,
    )
    return save_fig(fig, PHASE_VISUALIZATIONS_DIR / "05_feature_correlation_heatmap.png", logger=logger)


def main() -> None:
    ensure_project_dirs()
    apply_pub_style()
    log_name = phase_log_stem("02_plot_risk_factors")
    logger = get_file_logger("02_plot_risk_factors", log_name)
    t_start = time.perf_counter()

    print_banner(
        f"02_plot_risk_factors — Feature Signal & Collinearity ({PHASE_CONFIG['short_label']})",
        [
            f"[cyan]Input:[/cyan]  {FEATURES_PARQUET.relative_to(PROJECT_ROOT)}",
            f"[cyan]Output:[/cyan] {PHASE_VISUALIZATIONS_DIR.relative_to(PROJECT_ROOT)}/04..05_*.png",
        ],
        border_style="bright_cyan",
    )

    if not FEATURES_PARQUET.exists():
        raise FileNotFoundError(
            f"Missing feature table: {FEATURES_PARQUET}. Run scripts/feature_engineering/03_build_features.py first."
        )

    df = pd.read_parquet(FEATURES_PARQUET)
    feature_cols = [c for c in df.columns if c not in (PATIENT_ID_COL, AGE_GROUP_COL, TARGET_COL)]
    corrs = _compute_target_correlations(df, feature_cols)

    saved: list[Path] = []
    with make_progress() as progress:
        task_id = progress.add_task(f"[cyan]Rendering Phase {ACTIVE_PHASE} Signal Charts", total=2)
        saved.append(_plot_04_top_risk_correlations(corrs, logger))
        progress.advance(task_id)
        saved.append(_plot_05_correlation_heatmap(df, corrs, logger))
        progress.advance(task_id)

    elapsed = time.perf_counter() - t_start
    table = make_table(
        f"Phase {ACTIVE_PHASE} Feature Signal Charts Generated ({elapsed:.2f}s)",
        [
            ("Chart File", "left", "bold cyan"),
            ("Size", "right", "white"),
            ("Status", "center", "green"),
        ],
    )
    for p in saved:
        table.add_row(str(p.relative_to(PROJECT_ROOT)), f"{p.stat().st_size / 1024:.1f} KB", "[green]✔ SAVED[/green]")

    console.print()
    console.print(table)
    console.print(f"[dim]Full log -> {PROJECT_ROOT / 'logs' / f'{log_name}.log'}[/dim]")


if __name__ == "__main__":
    main()

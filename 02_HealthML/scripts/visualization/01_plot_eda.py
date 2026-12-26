# ==============================================================================
# FILE: scripts/visualization/01_plot_eda.py
# PURPOSE: Publication-grade Clinical EDA visualizations (Charts 01–03) saved
#          into visualizations/phase{1|2}/
# ==============================================================================

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    AGE_GROUP_COL,
    FEATURES_PARQUET,
    PHASE_CONFIG,
    PHASE_VISUALIZATIONS_DIR,
    SEX_COL,
    SEX_LABELS,
    TARGET_COL,
    ensure_project_dirs,
    phase_log_stem,
)
from scripts.utils.terminal_ui import console, get_file_logger, make_progress, make_table, print_banner
from scripts.visualization.viz_style import (
    ACCENT_AMBER,
    CHARCOAL,
    DISEASE_COLOR,
    HEALTHY_COLOR,
    MUTED_GRAY,
    SEX_PALETTE,
    add_header_and_footer,
    apply_pub_style,
    save_fig,
)

AGE_ORDER = ["<45", "45-54", "55-64", "65+"]


def _plot_01_target_and_demographics(df: pd.DataFrame, logger: Any) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.0, 1.35]})
    fig.subplots_adjust(top=0.82, bottom=0.16, left=0.07, right=0.97, wspace=0.26)

    # Panel A: Target class balance
    counts = [
        int(np.sum(df[TARGET_COL].to_numpy() == 0)),
        int(np.sum(df[TARGET_COL].to_numpy() == 1)),
    ]
    total = sum(counts)
    labels = ["No CVD (0)", "CVD Present (1)"]
    bars = ax1.bar(labels, counts, color=[HEALTHY_COLOR, DISEASE_COLOR], width=0.52, edgecolor="white", linewidth=1.2)
    ax1.set_title("Class Balance", pad=10, color=CHARCOAL)
    ax1.set_ylabel("Patient Count")
    ax1.set_ylim(0, max(counts) * 1.18)
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x):,}"))
    for bar, cnt in zip(bars, counts):
        pct = cnt / total * 100.0 if total else 0.0
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            cnt + max(counts) * 0.025,
            f"{cnt:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color=CHARCOAL,
        )

    # Panel B: CVD prevalence by Age Group x Sex
    plot_df = df.copy()
    plot_df["sex_label"] = [SEX_LABELS.get(int(v), str(v)) for v in plot_df[SEX_COL].to_numpy()]
    present_ages = [a for a in AGE_ORDER if a in set(plot_df[AGE_GROUP_COL].unique())]
    x = np.arange(len(present_ages))
    width = 0.36

    for idx, sex_lbl in enumerate(["Female", "Male"]):
        sub = plot_df.loc[plot_df["sex_label"] == sex_lbl]
        rates: list[float] = []
        for ag in present_ages:
            ag_sub = sub.loc[sub[AGE_GROUP_COL] == ag, TARGET_COL].to_numpy(dtype=float)
            rates.append(float(np.mean(ag_sub) * 100.0) if len(ag_sub) else 0.0)
        offset = -width / 2.0 if idx == 0 else width / 2.0
        b = ax2.bar(x + offset, rates, width=width, label=sex_lbl, color=SEX_PALETTE[sex_lbl], edgecolor="white")
        for rect, r in zip(b, rates):
            ax2.text(
                rect.get_x() + rect.get_width() / 2.0,
                r + 1.2,
                f"{r:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.8,
                fontweight="bold",
                color=CHARCOAL,
            )

    ax2.set_title("CVD Prevalence by Age Bracket & Sex", pad=10, color=CHARCOAL)
    ax2.set_xticks(x)
    ax2.set_xticklabels(present_ages)
    ax2.set_xlabel("Age Group (years)")
    ax2.set_ylabel("Cardiovascular Disease Rate (%)")
    overall_pct = float(np.mean(df[TARGET_COL].to_numpy(dtype=float)) * 100.0)
    ax2.set_ylim(0, min(100.0, max(15.0, overall_pct * 2.5 + 15.0)))
    ax2.legend(title="Sex", loc="upper left")

    add_header_and_footer(
        fig,
        f"Target Distribution & Demographic Risk Profile — {PHASE_CONFIG['short_label']}",
        f"Clean cohort: n = {len(df):,} unique patients | Overall CVD prevalence = {df[TARGET_COL].mean() * 100:.2f}%",
    )
    return save_fig(fig, PHASE_VISUALIZATIONS_DIR / "01_target_and_demographics.png", logger=logger)


def _plot_02_key_biomarker_distributions(df: pd.DataFrame, logger: Any) -> Path:
    if ACTIVE_PHASE == "1":
        panels = [
            ("age_years", "Age (years)", (28, 68)),
            ("ap_hi", "Systolic Blood Pressure (mm Hg)", (85, 205)),
            ("bmi", "Body Mass Index (kg/m²)", (16, 46)),
            ("pulse_pressure", "Pulse Pressure (ap_hi − ap_lo, mm Hg)", (15, 100)),
        ]
    else:
        panels = [
            ("bmi", "Body Mass Index (kg/m²)", (15, 55)),
            ("gen_hlth", "Self-Rated General Health (1=Exc → 5=Poor)", (0.5, 5.5)),
            ("phys_hlth", "Physical Unhealthy Days (past 30 days)", (-1, 31)),
            ("cardiometabolic_count", "Cardiometabolic Burden Count (0–5)", (-0.5, 5.5)),
        ]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2))
    fig.subplots_adjust(top=0.86, bottom=0.10, left=0.07, right=0.97, hspace=0.35, wspace=0.22)

    neg_df = df.loc[df[TARGET_COL] == 0]
    pos_df = df.loc[df[TARGET_COL] == 1]

    for ax, (col, xlabel, xlim) in zip(axes.flat, panels):
        v0 = neg_df[col].to_numpy(dtype=float)
        v1 = pos_df[col].to_numpy(dtype=float)
        v0_clip = v0[(v0 >= xlim[0]) & (v0 <= xlim[1])]
        v1_clip = v1[(v1 >= xlim[0]) & (v1 <= xlim[1])]

        uniq = int(len(np.unique(df[col].to_numpy())))
        bins: Any = np.arange(np.floor(xlim[0]), np.ceil(xlim[1]) + 1.0, 1.0) if uniq <= 10 else 28

        ax.hist(v0_clip, bins=bins, density=True, alpha=0.48, color=HEALTHY_COLOR, label=f"No CVD (med={np.median(v0):.1f})")
        ax.hist(v1_clip, bins=bins, density=True, alpha=0.48, color=DISEASE_COLOR, label=f"CVD (med={np.median(v1):.1f})")
        ax.axvline(float(np.median(v0)), color=HEALTHY_COLOR, linestyle="--", linewidth=1.6)
        ax.axvline(float(np.median(v1)), color=DISEASE_COLOR, linestyle="--", linewidth=1.6)
        ax.set_title(xlabel, color=CHARCOAL, pad=8)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Density")
        ax.set_xlim(xlim)
        ax.legend(loc="upper right", fontsize=8.8)

    add_header_and_footer(
        fig,
        f"Key Clinical Biomarker & Risk-Burden Distributions — {PHASE_CONFIG['short_label']}",
        "Overlay of No-CVD (blue) vs. CVD-Positive (vermilion) cohorts with dashed class medians",
        title_y=0.975,
        subtitle_y=0.93,
    )
    return save_fig(fig, PHASE_VISUALIZATIONS_DIR / "02_key_biomarker_distributions.png", logger=logger)


def _plot_03_clinical_risk_gradients(df: pd.DataFrame, logger: Any) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))
    fig.subplots_adjust(top=0.82, bottom=0.18, left=0.07, right=0.97, wspace=0.25)

    if ACTIVE_PHASE == "1":
        specs = [
            (
                ax1,
                "bp_stage",
                {0: "Normal", 1: "Elevated", 2: "Stage 1", 3: "Stage 2", 4: "Crisis"},
                "CVD Rate Across AHA Blood Pressure Stages",
                "AHA/ACC Blood Pressure Stage",
            ),
            (
                ax2,
                "metabolic_risk_count",
                {0: "0 Factors", 1: "1 Factor", 2: "2 Factors", 3: "3 Factors", 4: "4 Factors"},
                "CVD Rate by Stacked Metabolic Risk Count",
                "Hypertension + High Chol + High Gluc + Obesity",
            ),
        ]
    else:
        specs = [
            (
                ax1,
                "cardiometabolic_count",
                {0: "0", 1: "1", 2: "2", 3: "3", 4: "4", 5: "5"},
                "CVD Rate by Cardiometabolic Burden Count",
                "HighBP + HighChol + Diabetes + Obesity + Stroke",
            ),
            (
                ax2,
                "gen_hlth",
                {1: "1 Excellent", 2: "2 Very Good", 3: "3 Good", 4: "4 Fair", 5: "5 Poor"},
                "CVD Rate by Self-Rated General Health",
                "CDC General Health Scale",
            ),
        ]

    for ax, col, label_map, title, xlabel in specs:
        keys = [k for k in label_map if k in set(df[col].unique())]
        rates: list[float] = []
        counts: list[int] = []
        for k in keys:
            sub = df.loc[df[col] == k, TARGET_COL].to_numpy(dtype=float)
            rates.append(float(np.mean(sub) * 100.0))
            counts.append(len(sub))

        colors = [HEALTHY_COLOR if r < 25 else (ACCENT_AMBER if r < 55 else DISEASE_COLOR) for r in rates]
        x = np.arange(len(keys))
        bars = ax.bar(x, rates, color=colors, width=0.58, edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels([label_map[k] for k in keys], rotation=12, ha="right")
        ax.set_title(title, pad=10, color=CHARCOAL)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Cardiovascular Disease Rate (%)")
        ax.set_ylim(0, min(105.0, max(rates) * 1.24))

        for bar, r, cnt in zip(bars, rates, counts):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                r + max(rates) * 0.025,
                f"{r:.1f}%\n(n={cnt:,})",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
                color=CHARCOAL,
            )

    add_header_and_footer(
        fig,
        f"Clinical Dose-Response Risk Gradients — {PHASE_CONFIG['short_label']}",
        "Monotonic increase in observed cardiovascular disease prevalence across stacked clinical risk tiers",
    )
    return save_fig(fig, PHASE_VISUALIZATIONS_DIR / "03_clinical_risk_gradients.png", logger=logger)


def main() -> None:
    ensure_project_dirs()
    apply_pub_style()
    log_name = phase_log_stem("01_plot_eda")
    logger = get_file_logger("01_plot_eda", log_name)
    t_start = time.perf_counter()

    print_banner(
        f"01_plot_eda — Clinical Exploratory Data Analysis ({PHASE_CONFIG['short_label']})",
        [
            f"[cyan]Input:[/cyan]  {FEATURES_PARQUET.relative_to(PROJECT_ROOT)}",
            f"[cyan]Output:[/cyan] {PHASE_VISUALIZATIONS_DIR.relative_to(PROJECT_ROOT)}/01..03_*.png",
        ],
        border_style="bright_cyan",
    )

    if not FEATURES_PARQUET.exists():
        raise FileNotFoundError(
            f"Missing feature table: {FEATURES_PARQUET}. Run scripts/feature_engineering/03_build_features.py first."
        )

    df = pd.read_parquet(FEATURES_PARQUET)
    saved: list[Path] = []
    with make_progress() as progress:
        task_id = progress.add_task(f"[cyan]Rendering Phase {ACTIVE_PHASE} EDA Charts", total=3)
        saved.append(_plot_01_target_and_demographics(df, logger))
        progress.advance(task_id)
        saved.append(_plot_02_key_biomarker_distributions(df, logger))
        progress.advance(task_id)
        saved.append(_plot_03_clinical_risk_gradients(df, logger))
        progress.advance(task_id)

    elapsed = time.perf_counter() - t_start
    table = make_table(
        f"Phase {ACTIVE_PHASE} EDA Charts Generated ({elapsed:.2f}s)",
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

# ==============================================================================
# FILE: scripts/visualization/04_plot_test_and_learning_curve.py
# PURPOSE: Locked Test Finalist Showdown (ROC + PR), Champion Calibration &
#          Screening Confusion Matrix, and 20% to 100% Data-Efficiency Learning
#          Curve (Charts 08-10 in visualizations/phase{1|2}/)
# ==============================================================================

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    LEARNING_CURVE_CSV,
    PHASE_CONFIG,
    PHASE_VISUALIZATIONS_DIR,
    TEST_FINALISTS_SUMMARY_JSON,
    ensure_project_dirs,
    model_artifact_path,
    phase_log_stem,
)
from scripts.evaluation.calibration import calibration_curve_table
from scripts.models.common import load_active_split, predict_calibrated_from_artifact
from scripts.utils.terminal_ui import console, get_file_logger, make_progress, make_table, print_banner
from scripts.visualization.viz_style import (
    ACCENT_AMBER,
    ACCENT_GREEN,
    CHARCOAL,
    CLINICAL_CMAP,
    DISEASE_COLOR,
    HEALTHY_COLOR,
    MUTED_GRAY,
    add_header_and_footer,
    apply_pub_style,
    save_fig,
)


def _plot_08_test_roc_and_pr(
    split: Any,
    summary: dict[str, Any],
    probs_by_slug: dict[str, np.ndarray],
    logger: Any,
) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.8))
    fig.subplots_adjust(top=0.82, bottom=0.14, left=0.07, right=0.97, wspace=0.22)

    y_test = split.y_test
    prev = float(np.mean(y_test))

    ax1.plot([0, 1], [0, 1], linestyle=":", color=MUTED_GRAY, linewidth=1.1, label="Chance Reference (0.500)")
    ax2.axhline(prev, linestyle=":", color=MUTED_GRAY, linewidth=1.1, label=f"Cohort Prevalence ({prev:.3f})")

    for fin in summary["finalists"]:
        slug = str(fin["slug"])
        p = probs_by_slug[slug]
        is_champ = slug == summary["champion_slug"]
        color = DISEASE_COLOR if is_champ else HEALTHY_COLOR
        ls = "-" if is_champ else "--"
        marker = "o" if is_champ else "s"
        tag = " (Champion)" if is_champ else ""

        fpr, tpr, _ = roc_curve(y_test, p)
        prec, rec, _ = precision_recall_curve(y_test, p)
        m0 = fin["test_metrics_050"]
        ms = fin["test_metrics_screen"]

        lw = 2.3 if is_champ else 1.8
        ax1.plot(fpr, tpr, color=color, linestyle=ls, linewidth=lw, label=f"{fin['display_name']}{tag}: {m0['roc_auc']:.4f}")
        ax1.scatter(
            [1.0 - float(ms["specificity"])],
            [float(ms["sensitivity"])],
            color=color,
            marker=marker,
            s=75,
            zorder=5,
            edgecolor="white",
            linewidth=1.1,
        )

        ax2.plot(rec, prec, color=color, linestyle=ls, linewidth=lw, label=f"{fin['display_name']}{tag}: {m0['pr_auc']:.4f}")
        ax2.scatter(
            [float(ms["sensitivity"])],
            [float(ms["ppv"])],
            color=color,
            marker=marker,
            s=75,
            zorder=5,
            edgecolor="white",
            linewidth=1.1,
        )

    ax1.set_title("Locked Test ROC Curve", pad=10)
    ax1.set_xlabel("False Positive Rate (1 minus Specificity)")
    ax1.set_ylabel("True Positive Rate (Sensitivity)")
    ax1.legend(loc="lower right", fontsize=8.8)

    ax2.set_title("Locked Test Precision-Recall Curve", pad=10)
    ax2.set_xlabel("Recall (Sensitivity)")
    ax2.set_ylabel("Precision (Positive Predictive Value)")
    ax2.legend(loc="upper right" if ACTIVE_PHASE == "2" else "lower left", fontsize=8.8)

    add_header_and_footer(
        fig,
        f"Locked Test Finalist Comparison: Best Single Model vs. Best Ensemble | {PHASE_CONFIG['short_label']}",
        f"Evaluated once on n = {len(y_test):,} held-out patients | Markers denote Validation-tuned 90%-sensitivity thresholds",
    )
    return save_fig(fig, PHASE_VISUALIZATIONS_DIR / "08_test_finalists_roc_and_pr.png", logger=logger)


def _plot_09_champion_calibration_and_cm(
    split: Any,
    summary: dict[str, Any],
    p_champ: np.ndarray,
    logger: Any,
) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.8))
    fig.subplots_adjust(top=0.82, bottom=0.14, left=0.07, right=0.96, wspace=0.25)

    y_test = split.y_test
    champ_name = str(summary["champion_display_name"])
    thr = float(summary["champion_screening_threshold"])
    champ_fin = next(f for f in summary["finalists"] if f["slug"] == summary["champion_slug"])
    m0 = champ_fin["test_metrics_050"]
    ms = champ_fin["test_metrics_screen"]

    # Panel A: Calibration reliability curve (sparse tail bins merged cleanly)
    rel = calibration_curve_table(y_test, p_champ, n_bins=10, min_count=35)
    pred_x = rel["mean_predicted"].to_numpy(dtype=float)
    obs_y = rel["observed_rate"].to_numpy(dtype=float)
    ci95 = 1.96 * rel["se"].to_numpy(dtype=float)

    ax1.plot([0, 1], [0, 1], linestyle=":", color=MUTED_GRAY, linewidth=1.2, label="Ideal Diagonal")
    ax1.errorbar(
        pred_x,
        obs_y,
        yerr=ci95,
        fmt="o-",
        linewidth=2.1,
        markersize=6.5,
        capsize=3.0,
        color=ACCENT_GREEN,
        ecolor="#94A3B8",
        elinewidth=1.1,
        label=f"{champ_name}\n(Brier {m0['brier_score']:.4f}, ECE {m0['ece']:.4f})",
    )
    ax1.axvline(thr, color=DISEASE_COLOR, linestyle="--", linewidth=1.3, label=f"Screening Threshold ({thr:.3f})")
    ax1.set_title("Probability Reliability Diagram (with 95% CI)", pad=10)
    ax1.set_xlabel("Mean Predicted CVD Probability")
    ax1.set_ylabel("Observed CVD Proportion")
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.legend(loc="upper left", fontsize=8.7)

    # Panel B: Bespoke clinical screening confusion matrix
    y_pred = (p_champ >= thr).astype(np.int64)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    total = len(y_test)
    labels_grid = [
        [f"True Negative\n{cm[0,0]:,}\n({cm[0,0]/total*100:.1f}%)", f"False Positive\n{cm[0,1]:,}\n({cm[0,1]/total*100:.1f}%)"],
        [f"False Negative\n{cm[1,0]:,}\n({cm[1,0]/total*100:.1f}%)", f"True Positive\n{cm[1,1]:,}\n({cm[1,1]/total*100:.1f}%)"],
    ]

    ax2.grid(False)
    sns.heatmap(
        cm,
        annot=False,
        cmap=CLINICAL_CMAP,
        cbar=False,
        xticklabels=["Cleared (Pred 0)", "Referred (Pred 1)"],
        yticklabels=["Actual No CVD (0)", "Actual CVD (1)"],
        linewidths=2.0,
        linecolor="white",
        ax=ax2,
    )
    max_cell = float(np.max(cm)) if np.max(cm) > 0 else 1.0
    for r_i in range(2):
        for c_i in range(2):
            txt_color = "white" if cm[r_i, c_i] > 0.52 * max_cell else CHARCOAL
            ax2.text(
                c_i + 0.5,
                r_i + 0.5,
                labels_grid[r_i][c_i],
                ha="center",
                va="center",
                fontsize=10.0,
                fontweight="bold",
                color=txt_color,
            )

    ax2.set_title(
        f"Screening Matrix (Sensitivity {ms['sensitivity']*100:.1f}%, Specificity {ms['specificity']*100:.1f}%)",
        pad=10,
    )

    add_header_and_footer(
        fig,
        f"Champion Calibration and Screening Performance: {champ_name}",
        f"{PHASE_CONFIG['short_label']} Locked Test (n = {total:,}) | Operating threshold {thr:.3f} selected on Validation",
    )
    return save_fig(fig, PHASE_VISUALIZATIONS_DIR / "09_champion_calibration_and_confusion.png", logger=logger)


def _plot_10_learning_curve(lc_df: pd.DataFrame, logger: Any) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.8))
    fig.subplots_adjust(top=0.77, bottom=0.14, left=0.08, right=0.97, wspace=0.24)

    model_styles = {
        "logistic_regression": (HEALTHY_COLOR, "o", "-"),
        "random_forest": (ACCENT_AMBER, "s", "--"),
        "xgboost": (ACCENT_GREEN, "^", "-"),
    }

    handles: list[Any] = []
    labels: list[str] = []
    for slug, grp in lc_df.groupby("slug", sort=False):
        g = grp.sort_values("n_train_patients")
        x = g["n_train_patients"].to_numpy(dtype=float)
        name = str(g["display_name"].iloc[0])
        col, marker, ls = model_styles.get(str(slug), (DISEASE_COLOR, "o", "-"))

        (line1,) = ax1.plot(
            x,
            g["test_pr_auc"].to_numpy(dtype=float),
            marker=marker,
            linestyle=ls,
            linewidth=2.1,
            markersize=6.5,
            color=col,
            label=name,
        )
        ax2.plot(
            x,
            g["test_brier"].to_numpy(dtype=float),
            marker=marker,
            linestyle=ls,
            linewidth=2.1,
            markersize=6.5,
            color=col,
            label=name,
        )
        handles.append(line1)
        labels.append(name)

    for ax, col_key in ((ax1, "test_pr_auc"), (ax2, "test_brier")):
        vals = lc_df[col_key].to_numpy(dtype=float)
        span = max(1e-4, float(np.max(vals) - np.min(vals)))
        ax.set_ylim(float(np.min(vals)) - span * 0.16, float(np.max(vals)) + span * 0.16)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
        ax.set_xlabel("Training Sample Size (Patients, 20% to 100%)")

    ax1.set_title("Locked Test PR-AUC by Sample Size", pad=10)
    ax1.set_ylabel("Test PR-AUC (higher is better)")

    ax2.set_title("Locked Test Brier Score by Sample Size", pad=10)
    ax2.set_ylabel("Test Brier Score (lower is better)")

    # Shared figure-level legend placed cleanly above subplots so it never covers lines
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.875),
        ncol=len(labels),
        frameon=True,
        fontsize=9.3,
    )

    add_header_and_footer(
        fig,
        f"Sample-Size Scaling and Data Efficiency | {PHASE_CONFIG['short_label']}",
        "Linear models plateau early on smaller training slices, while tree ensembles gain from larger sample sizes",
        title_y=0.975,
        subtitle_y=0.922,
    )
    return save_fig(fig, PHASE_VISUALIZATIONS_DIR / "10_data_efficiency_learning_curve.png", logger=logger)


def main() -> None:
    ensure_project_dirs()
    apply_pub_style()
    log_name = phase_log_stem("04_plot_test_and_learning_curve")
    logger = get_file_logger("04_plot_test_and_learning_curve", log_name)
    t_start = time.perf_counter()

    print_banner(
        f"04_plot_test_and_learning_curve: Locked Test and Data Scaling | {PHASE_CONFIG['short_label']}",
        [
            f"[cyan]Inputs:[/cyan] {TEST_FINALISTS_SUMMARY_JSON.name} + {LEARNING_CURVE_CSV.name}",
            f"[cyan]Output:[/cyan] {PHASE_VISUALIZATIONS_DIR.relative_to(PROJECT_ROOT)}/08..10_*.png",
        ],
        border_style="bright_cyan",
    )

    if not TEST_FINALISTS_SUMMARY_JSON.exists() or not LEARNING_CURVE_CSV.exists():
        raise FileNotFoundError(
            "Run `uv run python scripts/models/ensemble/train.py --evaluate-test` first to generate Test & Learning Curve artifacts."
        )

    summary = json.loads(TEST_FINALISTS_SUMMARY_JSON.read_text(encoding="utf-8"))
    lc_df = pd.read_csv(LEARNING_CURVE_CSV)
    split = load_active_split()

    probs_by_slug: dict[str, np.ndarray] = {}
    for fin in summary["finalists"]:
        slug = str(fin["slug"])
        art = joblib.load(model_artifact_path(slug))
        probs_by_slug[slug] = predict_calibrated_from_artifact(art, split.X_test)

    p_champ = probs_by_slug[str(summary["champion_slug"])]

    saved: list[Path] = []
    with make_progress() as progress:
        task = progress.add_task(f"[cyan]Rendering Phase {ACTIVE_PHASE} Test & Scaling Charts", total=3)
        saved.append(_plot_08_test_roc_and_pr(split, summary, probs_by_slug, logger))
        progress.advance(task)
        saved.append(_plot_09_champion_calibration_and_cm(split, summary, p_champ, logger))
        progress.advance(task)
        saved.append(_plot_10_learning_curve(lc_df, logger))
        progress.advance(task)

    elapsed = time.perf_counter() - t_start
    table = make_table(
        f"Phase {ACTIVE_PHASE} Locked Test & Learning Curve Charts ({elapsed:.2f}s)",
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

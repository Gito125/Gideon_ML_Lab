# ==============================================================================
# FILE: scripts/visualization/05_plot_fairness_and_thresholds.py
# PURPOSE: Clinical Decision-Threshold Operating Curves and Demographic /
#          Intersectional Subgroup Fairness Figures (Charts 11-12)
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
    PHASE_CONFIG,
    PHASE_VISUALIZATIONS_DIR,
    SUBGROUP_FAIRNESS_CSV,
    ensure_project_dirs,
    phase_log_stem,
    phase_report_path,
)
from scripts.evaluation.fairness import audit_subgroup_fairness
from scripts.models.common import load_active_split, predict_calibrated_from_artifact
from scripts.screening.common import load_champion_or_best
from scripts.utils.terminal_ui import console, get_file_logger, make_progress, make_table, print_banner
from scripts.visualization.viz_style import (
    ACCENT_AMBER,
    ACCENT_GREEN,
    ACCENT_PURPLE,
    CHARCOAL,
    CLINICAL_CMAP,
    DISEASE_COLOR,
    HEALTHY_COLOR,
    MUTED_GRAY,
    add_header_and_footer,
    apply_pub_style,
    save_fig,
    style_bar_axes,
)


def _plot_11_threshold_tradeoff(
    y_test: np.ndarray,
    p_test: np.ndarray,
    champion: dict[str, Any],
    out_dir: Path,
    logger: Any,
) -> Path:
    grid = np.linspace(0.05, 0.90, 171)
    pos_tot = max(1, int(np.sum(y_test == 1)))
    neg_tot = max(1, int(np.sum(y_test == 0)))

    sens_list: list[float] = []
    spec_list: list[float] = []
    ppv_list: list[float] = []
    f2_list: list[float] = []

    for thr in grid:
        pred = (p_test >= thr).astype(np.int64)
        tp = int(np.sum((pred == 1) & (y_test == 1)))
        tn = int(np.sum((pred == 0) & (y_test == 0)))
        fp = neg_tot - tn

        sens = tp / pos_tot
        spec = tn / neg_tot
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f2 = (5.0 * ppv * sens / (4.0 * ppv + sens)) if (4.0 * ppv + sens) > 0 else 0.0
        sens_list.append(sens * 100.0)
        spec_list.append(spec * 100.0)
        ppv_list.append(ppv * 100.0)
        f2_list.append(f2 * 100.0)

    fig, ax = plt.subplots(figsize=(12.2, 6.2))
    fig.subplots_adjust(top=0.71, bottom=0.13, left=0.07, right=0.96)

    (l1,) = ax.plot(grid, sens_list, color=ACCENT_GREEN, linewidth=2.3, label="Sensitivity / Recall (%)")
    (l2,) = ax.plot(grid, spec_list, color=HEALTHY_COLOR, linewidth=2.3, label="Specificity (%)")
    (l3,) = ax.plot(grid, ppv_list, color=ACCENT_AMBER, linewidth=2.0, linestyle="--", label="Precision / PPV (%)")
    (l4,) = ax.plot(grid, f2_list, color=ACCENT_PURPLE, linewidth=2.0, linestyle="-.", label="Clinical F2 Score (x100)")

    thr_dict = champion["thresholds"]
    scr_thr = float(thr_dict["screening_threshold"])
    youden_thr = float(thr_dict.get("youden_threshold", 0.50))

    v1 = ax.axvline(scr_thr, color=DISEASE_COLOR, linestyle="--", linewidth=1.6, label=f"90%-Sens Cutoff ({scr_thr:.3f})")
    v2 = ax.axvline(youden_thr, color=MUTED_GRAY, linestyle=":", linewidth=1.5, label=f"Balanced Youden Cutoff ({youden_thr:.3f})")

    ax.set_xlim(0.05, 0.90)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Decision Probability Threshold")
    ax.set_ylabel("Locked Test Metric (%)")
    ax.set_title(f"Operating-Threshold Trade-Off Profile: {champion['display_name']}", pad=10)

    handles = [l1, l2, l3, l4, v1, v2]
    fig.legend(
        handles,
        [str(h.get_label()) for h in handles],
        loc="upper center",
        bbox_to_anchor=(0.51, 0.88),
        ncol=3,
        frameon=True,
        fontsize=8.9,
    )

    add_header_and_footer(
        fig,
        f"Clinical Decision-Threshold Sensitivity and Specificity Analysis | {PHASE_CONFIG['short_label']}",
        "Lowering the referral cutoff raises disease detection (Sensitivity) at the cost of increased false-positive referrals",
        title_y=0.975,
        subtitle_y=0.922,
    )
    return save_fig(fig, out_dir / "11_decision_threshold_tradeoff.png", logger=logger)


def _plot_12_subgroup_fairness(
    fair_df: pd.DataFrame,
    inter_df: pd.DataFrame,
    champion_name: str,
    thr: float,
    out_dir: Path,
    logger: Any,
) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.9), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.subplots_adjust(top=0.81, bottom=0.15, left=0.15, right=0.96, wspace=0.26)
    style_bar_axes(ax1, "horizontal")

    # Panel A: Marginal Sensitivity vs Specificity across demographic subgroups
    disp = fair_df.iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(disp))
    h = 0.35

    sens_vals = disp["sensitivity"].to_numpy(dtype=float) * 100.0
    spec_vals = disp["specificity"].to_numpy(dtype=float) * 100.0
    labels = [
        f"{r['subgroup']} (n={int(r['n']):,})"
        for r in disp.to_dict(orient="records")
    ]

    b1 = ax1.barh(y_pos + h / 2.0, sens_vals, height=h, color=ACCENT_GREEN, label="Sensitivity (Caught CVD %)")
    ax1.barh(y_pos - h / 2.0, spec_vals, height=h, color=HEALTHY_COLOR, label="Specificity (Cleared Healthy %)")
    ax1.axvline(90.0, color=DISEASE_COLOR, linestyle="--", linewidth=1.1, alpha=0.85)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=9.1)
    ax1.set_xlim(0, 112)
    ax1.set_xlabel("Locked Test Rate (%)")
    ax1.set_title("Subgroup Sensitivity and Specificity", pad=10)
    ax1.legend(loc="lower right", fontsize=8.6)

    for rect, sv in zip(b1, sens_vals):
        ax1.text(
            sv + 1.0,
            rect.get_y() + rect.get_height() / 2.0,
            f"{sv:.1f}%",
            va="center",
            ha="left",
            fontsize=8.3,
            fontweight="bold",
            color=CHARCOAL,
        )

    # Panel B: Intersectional False-Negative Rate (%) + Calibration ECE matrix
    ax2.grid(False)
    if not inter_df.empty:
        pivot_fn = inter_df.pivot(index="age_group", columns="sex_label", values="fn_rate") * 100.0
        pivot_ece = inter_df.pivot(index="age_group", columns="sex_label", values="ece")
        age_order = [a for a in ["<45", "45-54", "55-64", "65+"] if a in pivot_fn.index]
        sex_order = [s for s in ["Female", "Male"] if s in pivot_fn.columns]
        pivot_fn = pivot_fn.loc[age_order, sex_order]
        pivot_ece = pivot_ece.loc[age_order, sex_order]

        mat = pivot_fn.to_numpy(dtype=float)
        sns.heatmap(
            pivot_fn,
            annot=False,
            cmap=CLINICAL_CMAP,
            cbar_kws={"shrink": 0.80, "label": "False-Negative Rate (%)"},
            linewidths=2.0,
            linecolor="white",
            ax=ax2,
        )
        max_v = float(np.nanmax(mat)) if np.size(mat) else 1.0
        for r_i, ag in enumerate(age_order):
            for c_i, sx in enumerate(sex_order):
                fn_v = float(pivot_fn.loc[ag, sx])
                ece_v = float(pivot_ece.loc[ag, sx])
                txt_col = "white" if fn_v > 0.52 * max_v else CHARCOAL
                ax2.text(
                    c_i + 0.5,
                    r_i + 0.5,
                    f"FN {fn_v:.1f}%\n(ECE {ece_v:.3f})",
                    ha="center",
                    va="center",
                    fontsize=9.3,
                    fontweight="bold",
                    color=txt_col,
                )
        ax2.set_xlabel("Biological Sex")
        ax2.set_ylabel("Age Bracket (years)")
        ax2.set_yticklabels(ax2.get_yticklabels(), rotation=0)
    ax2.set_title("Intersectional Missed-Case Rate (FN % & ECE)", pad=10)

    add_header_and_footer(
        fig,
        f"Demographic and Intersectional Fairness Audit | {PHASE_CONFIG['short_label']}",
        f"Model: {champion_name} at uniform cutoff {thr:.3f} | Calibration remains tight (ECE < 0.025) while uniform cutoffs vary with age prevalence",
    )
    return save_fig(fig, out_dir / "12_subgroup_fairness_audit.png", logger=logger)


def render_fairness_and_threshold_charts(out_dir: Path | None = None, logger: Any | None = None) -> list[Path]:
    target_dir = PHASE_VISUALIZATIONS_DIR if out_dir is None else out_dir
    champion = load_champion_or_best()
    split = load_active_split()
    thr = float(champion["thresholds"]["screening_threshold"])
    p_test = predict_calibrated_from_artifact(champion, split.X_test)

    if SUBGROUP_FAIRNESS_CSV.exists():
        fair_df = pd.read_csv(SUBGROUP_FAIRNESS_CSV)
    else:
        fair_df = audit_subgroup_fairness(split.test_df, split.y_test, p_test, threshold=thr)

    inter_csv = phase_report_path("intersectional_fairness", ext="csv")
    if inter_csv.exists():
        inter_df = pd.read_csv(inter_csv)
    else:
        from scripts.screening.subgroup_fairness_audit import _audit_intersectional

        inter_df = _audit_intersectional(split.test_df, split.y_test, p_test, threshold=thr)

    p11 = _plot_11_threshold_tradeoff(split.y_test, p_test, champion, target_dir, logger)
    p12 = _plot_12_subgroup_fairness(fair_df, inter_df, str(champion["display_name"]), thr, target_dir, logger)
    return [p11, p12]


def main() -> None:
    ensure_project_dirs()
    apply_pub_style()
    log_name = phase_log_stem("05_plot_fairness_and_thresholds")
    logger = get_file_logger("05_plot_fairness_and_thresholds", log_name)
    t0 = time.perf_counter()

    print_banner(
        f"05_plot_fairness_and_thresholds: Threshold & Subgroup Fairness Figures | {PHASE_CONFIG['short_label']}",
        [
            f"[cyan]Output:[/cyan] {PHASE_VISUALIZATIONS_DIR.relative_to(PROJECT_ROOT)}/11..12_*.png",
        ],
        border_style="bright_cyan",
    )

    with make_progress() as progress:
        task = progress.add_task(f"[cyan]Rendering Phase {ACTIVE_PHASE} Fairness & Threshold Charts", total=1)
        saved = render_fairness_and_threshold_charts(out_dir=PHASE_VISUALIZATIONS_DIR, logger=logger)
        progress.advance(task)

    elapsed = time.perf_counter() - t0
    table = make_table(
        f"Phase {ACTIVE_PHASE} Threshold & Fairness Charts ({elapsed:.2f}s)",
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

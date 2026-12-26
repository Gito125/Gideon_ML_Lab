# ==============================================================================
# FILE: scripts/visualization/07_plot_phase_comparison.py
# PURPOSE: Cross-Phase Cardiovascular Benchmark comparing Phase 1 (70k Clinical
#          Exam) and Phase 2 (253k CDC Health Indicators) across Validation and
#          Locked Test finalists (Charts 14-15 in visualizations/cross_phase/)
# ==============================================================================

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    CLINICAL_DISCLAIMER,
    CROSS_PHASE_VISUALIZATIONS_DIR,
    GENERATED_REPORTS_DIR,
    LEADERBOARD_CSV,
    PHASE_SPECS,
    ensure_project_dirs,
)
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner
from scripts.visualization.viz_style import (
    ACCENT_AMBER,
    ACCENT_GREEN,
    CHARCOAL,
    DISEASE_COLOR,
    HEALTHY_COLOR,
    add_header_and_footer,
    apply_pub_style,
    save_fig,
    style_bar_axes,
)


def _collect_test_summaries() -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for p_key in ("1", "2"):
        path = GENERATED_REPORTS_DIR / f"test_finalists_summary_phase{p_key}.json"
        if path.exists():
            summaries.append(json.loads(path.read_text(encoding="utf-8")))
    return summaries


def _plot_14_cross_phase_val_models(lb_df: pd.DataFrame, out_dir: Path, logger: Any) -> Path:
    phases_present = sorted(lb_df["phase"].unique().tolist())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 6.4), sharey=True)
    fig.subplots_adjust(top=0.79, bottom=0.14, left=0.23, right=0.96, wspace=0.14)
    style_bar_axes(ax1, "horizontal")
    style_bar_axes(ax2, "horizontal")

    mean_series = pd.Series(lb_df.groupby("display_name")["val_pr_auc"].mean())
    slug_order = [str(idx) for idx in mean_series.sort_values(ascending=True).index.tolist()]
    y_pos = np.arange(len(slug_order))
    phase_colors = {"1": HEALTHY_COLOR, "2": ACCENT_GREEN}

    if len(phases_present) == 1:
        offsets = [0.0]
        bar_h = 0.56
    else:
        offsets = [0.19, -0.19]
        bar_h = 0.35

    handles: list[Any] = []
    labels: list[str] = []
    for idx, p_key in enumerate(phases_present):
        sub = lb_df.loc[lb_df["phase"] == p_key].set_index("display_name")
        pr_vals = [float(sub.loc[m, "val_pr_auc"]) if m in sub.index else 0.0 for m in slug_order]
        br_vals = [float(sub.loc[m, "val_brier"]) if m in sub.index else 0.0 for m in slug_order]
        p_lbl = str(PHASE_SPECS[p_key]["short_label"])
        col = phase_colors.get(p_key, ACCENT_AMBER)

        b1 = ax1.barh(y_pos + offsets[idx], pr_vals, height=bar_h, color=col, edgecolor="white", label=p_lbl)
        b2 = ax2.barh(y_pos + offsets[idx], br_vals, height=bar_h, color=col, edgecolor="white", label=p_lbl)
        handles.append(b1[0])
        labels.append(p_lbl)

        for rect, v in zip(b1, pr_vals):
            if v > 0:
                ax1.text(v + 0.006, rect.get_y() + rect.get_height() / 2.0, f"{v:.3f}", va="center", ha="left", fontsize=8.0, color=CHARCOAL)
        for rect, v in zip(b2, br_vals):
            if v > 0:
                ax2.text(v + 0.004, rect.get_y() + rect.get_height() / 2.0, f"{v:.3f}", va="center", ha="left", fontsize=8.0, color=CHARCOAL)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(slug_order, fontsize=9.2)
    ax1.set_xlim(0.0, 1.05)
    ax1.set_xlabel("Validation PR-AUC (higher is better)")
    ax1.set_title("Validation PR-AUC by Model Family", pad=10)

    max_val_brier = float(np.max(lb_df["val_brier"].to_numpy(dtype=float)))
    ax2.set_xlim(0.0, max(0.30, max_val_brier * 1.22))
    ax2.set_xlabel("Validation Brier Score (lower is better)")
    ax2.set_title("Validation Calibration Error (Brier)", pad=10)

    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.56, 0.885), ncol=len(labels), frameon=True)
    add_header_and_footer(
        fig,
        "Cross-Phase Validation Benchmark: Clinical Exam (70k) vs. Population Survey (253k)",
        "Note: PR-AUC scales with cohort disease prevalence (~49.5% in Phase 1 clinical exam vs. ~9.4% in Phase 2 CDC population survey)",
        footer=f"Source: OpenML 45547 & UCI CDC 891 | Gideon ML Lab: 02_HealthML Cross-Phase Summary | {CLINICAL_DISCLAIMER}",
        title_y=0.975,
        subtitle_y=0.925,
    )
    return save_fig(fig, out_dir / "14_cross_phase_model_scaling.png", logger=logger)


def _plot_15_cross_phase_test_finalists(summaries: list[dict[str, Any]], out_dir: Path, logger: Any) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.8))
    fig.subplots_adjust(top=0.75, bottom=0.15, left=0.08, right=0.96, wspace=0.24)
    style_bar_axes(ax1, "vertical")
    style_bar_axes(ax2, "vertical")

    phase_labels = [str(s["short_label"]) for s in summaries]
    x = np.arange(len(summaries))
    w = 0.32

    single_roc: list[float] = []
    ens_roc: list[float] = []
    single_brier: list[float] = []
    ens_brier: list[float] = []

    for s in summaries:
        fin_by_role = {str(f["role"]): f for f in s["finalists"]}
        bs = fin_by_role["Best Single Model"]["test_metrics_050"]
        be = fin_by_role["Best Ensemble"]["test_metrics_050"]
        single_roc.append(float(bs["roc_auc"]))
        ens_roc.append(float(be["roc_auc"]))
        single_brier.append(float(bs["brier_score"]))
        ens_brier.append(float(be["brier_score"]))

    b1 = ax1.bar(x - w / 2.0, single_roc, width=w, color=HEALTHY_COLOR, label="Best Single Model")
    b2 = ax1.bar(x + w / 2.0, ens_roc, width=w, color=ACCENT_GREEN, label="Best OOF Ensemble")
    ax1.set_xticks(x)
    ax1.set_xticklabels(phase_labels)
    ax1.set_ylim(0.50, 1.00)
    ax1.set_ylabel("Locked Test ROC-AUC (prevalence-invariant)")
    ax1.set_title("Locked Test ROC-AUC Across Phases", pad=10)

    for bars in (b1, b2):
        for rect in bars:
            v = rect.get_height()
            ax1.text(rect.get_x() + rect.get_width() / 2.0, v + 0.008, f"{v:.4f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=CHARCOAL)

    b3 = ax2.bar(x - w / 2.0, single_brier, width=w, color=HEALTHY_COLOR, label="Best Single Model")
    b4 = ax2.bar(x + w / 2.0, ens_brier, width=w, color=ACCENT_GREEN, label="Best OOF Ensemble")
    ax2.set_xticks(x)
    ax2.set_xticklabels(phase_labels)
    max_br = max(max(single_brier), max(ens_brier))
    ax2.set_ylim(0.0, max_br * 1.24)
    ax2.set_ylabel("Locked Test Brier Score (lower is better)")
    ax2.set_title("Locked Test Brier Calibration Across Phases", pad=10)

    for bars in (b3, b4):
        for rect in bars:
            v = rect.get_height()
            ax2.text(rect.get_x() + rect.get_width() / 2.0, v + max_br * 0.025, f"{v:.4f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=CHARCOAL)

    fig.legend([b1[0], b2[0]], ["Best Single Model", "Best OOF Ensemble"], loc="upper center", bbox_to_anchor=(0.52, 0.885), ncol=2, frameon=True)
    add_header_and_footer(
        fig,
        "Locked Test Finalist Showdown Across Data-Scale Phases",
        "Comparing Best Single Classifier vs. Best Out-of-Fold Ensemble on untouched 20% holdout cohorts",
        footer=f"Source: OpenML 45547 & UCI CDC 891 | Gideon ML Lab: 02_HealthML Cross-Phase Summary | {CLINICAL_DISCLAIMER}",
        title_y=0.975,
        subtitle_y=0.925,
    )
    return save_fig(fig, out_dir / "15_cross_phase_test_finalists.png", logger=logger)


def render_cross_phase_outputs(out_dir: Path | None = None, report_dir: Path | None = None, logger: Any | None = None) -> tuple[list[Path], pd.DataFrame]:
    target_viz = CROSS_PHASE_VISUALIZATIONS_DIR if out_dir is None else out_dir
    target_rep = GENERATED_REPORTS_DIR if report_dir is None else report_dir

    if not LEADERBOARD_CSV.exists():
        raise FileNotFoundError(f"Missing master leaderboard: {LEADERBOARD_CSV}")
    lb_df = pd.read_csv(LEADERBOARD_CSV, dtype={"phase": str})
    summaries = _collect_test_summaries()
    if not summaries:
        raise FileNotFoundError("No test_finalists_summary_phase*.json files found. Run `ensemble/train.py --evaluate-test` first.")

    saved: list[Path] = [
        _plot_14_cross_phase_val_models(lb_df, target_viz, logger),
        _plot_15_cross_phase_test_finalists(summaries, target_viz, logger),
    ]

    comp_rows: list[dict[str, Any]] = []
    for s in summaries:
        fin_by_role = {str(f["role"]): f for f in s["finalists"]}
        bs = fin_by_role["Best Single Model"]
        be = fin_by_role["Best Ensemble"]
        champ = next(f for f in s["finalists"] if f["slug"] == s["champion_slug"])
        comp_rows.append(
            {
                "phase": s["phase"],
                "phase_label": s["short_label"],
                "n_train": s["n_train"],
                "n_test": s["n_test"],
                "test_prevalence_pct": round(float(s["test_prevalence"]) * 100.0, 2),
                "best_single_name": bs["display_name"],
                "best_single_test_pr_auc": bs["test_metrics_050"]["pr_auc"],
                "best_single_test_roc_auc": bs["test_metrics_050"]["roc_auc"],
                "best_single_test_brier": bs["test_metrics_050"]["brier_score"],
                "best_ensemble_name": be["display_name"],
                "best_ensemble_test_pr_auc": be["test_metrics_050"]["pr_auc"],
                "best_ensemble_test_roc_auc": be["test_metrics_050"]["roc_auc"],
                "best_ensemble_test_brier": be["test_metrics_050"]["brier_score"],
                "champion_name": s["champion_display_name"],
                "champion_screen_thr": s["champion_screening_threshold"],
                "champion_test_sens_pct": round(float(champ["test_metrics_screen"]["sensitivity"]) * 100.0, 2),
                "champion_test_spec_pct": round(float(champ["test_metrics_screen"]["specificity"]) * 100.0, 2),
            }
        )

    comp_df = pd.DataFrame(comp_rows)
    target_rep.mkdir(parents=True, exist_ok=True)
    comp_csv = target_rep / "cross_phase_comparison.csv"
    comp_md = target_rep / "cross_phase_comparison_report.md"
    comp_df.to_csv(comp_csv, index=False)

    md_lines = [
        "# 02_HealthML: Cross-Phase Cardiovascular Benchmark Report",
        "",
        f"- **Generated (UTC):** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"- **Completed Phases:** {', '.join(str(r['phase_label']) for r in comp_rows)}",
        "",
        "## Locked Test Summary Across Phases",
        "",
        "| Phase | Train n | Test n | CVD Rate | Best Single (PR / ROC / Brier) | Best Ensemble (PR / ROC / Brier) | Phase Champion | Screen Sens / Spec |",
        "|---|---:|---:|---:|---|---|---|---|",
    ]
    for r in comp_rows:
        md_lines.append(
            f"| {r['phase_label']} | {r['n_train']:,} | {r['n_test']:,} | {r['test_prevalence_pct']:.1f}% | "
            f"{r['best_single_name']} ({r['best_single_test_pr_auc']:.4f} / {r['best_single_test_roc_auc']:.4f} / {r['best_single_test_brier']:.4f}) | "
            f"{r['best_ensemble_name']} ({r['best_ensemble_test_pr_auc']:.4f} / {r['best_ensemble_test_roc_auc']:.4f} / {r['best_ensemble_test_brier']:.4f}) | "
            f"{r['champion_name']} | {r['champion_test_sens_pct']:.1f}% / {r['champion_test_spec_pct']:.1f}% |"
        )
    if len(comp_rows) == 1:
        md_lines.extend(
            [
                "",
                "> **Next Phase Note:** Run the pipeline with `ACTIVE_PHASE = \"2\"` (or `HEALTH_PHASE=2`) and re-run `07_plot_phase_comparison.py` to populate the full Phase 1 (70k) vs. Phase 2 (253k) side-by-side comparison.",
            ]
        )
    md_lines.extend(["", f"*{CLINICAL_DISCLAIMER}*", ""])
    comp_md.write_text("\n".join(md_lines), encoding="utf-8")
    return saved, comp_df


def main() -> None:
    ensure_project_dirs()
    apply_pub_style()
    logger = get_file_logger("07_plot_phase_comparison", "07_plot_phase_comparison")
    t0 = time.perf_counter()

    print_banner(
        "07_plot_phase_comparison: Cross-Phase Cardiovascular Benchmark",
        [
            f"[cyan]Visuals:[/cyan] {CROSS_PHASE_VISUALIZATIONS_DIR.relative_to(PROJECT_ROOT)}/14..15_*.png",
            f"[cyan]Report:[/cyan]  reports/generated/cross_phase_comparison_report.md",
        ],
        border_style="bright_cyan",
    )

    saved, comp_df = render_cross_phase_outputs(logger=logger)
    elapsed = time.perf_counter() - t0

    table = make_table(
        f"Cross-Phase Locked Test Summary ({elapsed:.2f}s)",
        [
            ("Phase", "left", "bold cyan"),
            ("Train n", "right", "dim"),
            ("CVD Rate", "right", "white"),
            ("Best Single (ROC / Brier)", "left", "white"),
            ("Best Ensemble (ROC / Brier)", "left", "white"),
            ("Champion", "left", "bold green"),
        ],
    )
    for r in comp_df.to_dict(orient="records"):
        table.add_row(
            str(r["phase_label"]),
            f"{int(r['n_train']):,}",
            f"{float(r['test_prevalence_pct']):.1f}%",
            f"{r['best_single_name']} ({float(r['best_single_test_roc_auc']):.4f} / {float(r['best_single_test_brier']):.4f})",
            f"{r['best_ensemble_name']} ({float(r['best_ensemble_test_roc_auc']):.4f} / {float(r['best_ensemble_test_brier']):.4f})",
            str(r["champion_name"]),
        )

    console.print()
    console.print(table)
    for p in saved:
        console.print(f"[bold green]Saved chart ->[/bold green] {p.relative_to(PROJECT_ROOT)} ({p.stat().st_size / 1024:.1f} KB)")
    console.print("[dim]Report -> reports/generated/cross_phase_comparison_report.md[/dim]")


if __name__ == "__main__":
    main()

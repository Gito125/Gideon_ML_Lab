# ==============================================================================
# FILE: scripts/visualization/04_plot_model_comparison.py
# PURPOSE: Publication-grade model leaderboards, confusion matrices, calibration
#          reliability diagrams, and permutation feature importance
# ==============================================================================

import sys
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for path in (PROJECT_ROOT, SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.config import (
    ACTIVE_PHASE,
    CLASS_NAMES,
    FEATURE_SET_VERSION,
    LOGS_DIR,
    MODELS_DIR,
    PHASE,
    RANDOM_SEED,
    VISUALIZATIONS_DIR,
)
from scripts.evaluation.calibration import compute_ece
from scripts.evaluation.metrics import LEADERBOARD_PATH
from scripts.evaluation.splits import WarmExpandingSplit, get_phase1_splits
from scripts.models.common import resolve_model_artifact_path
from scripts.utils.terminal_ui import console, get_file_logger, make_progress, make_table, print_banner

if "__main__" in sys.modules and not hasattr(sys.modules["__main__"], "WarmExpandingSplit"):
    setattr(sys.modules["__main__"], "WarmExpandingSplit", WarmExpandingSplit)
from scripts.visualization.viz_style import (
    ACCENT_AMBER,
    ACCENT_GREEN,
    AWAY_COLOR,
    CHARCOAL,
    HOME_COLOR,
    add_header_and_footer,
    apply_pub_style,
    save_fig,
)

MODEL_NAME_TO_SLUG: dict[str, str] = {
    "Logistic Regression": "logistic_regression",
    "KNN": "knn",
    "SVM": "svm",
    "Decision Tree": "decision_tree",
    "Random Forest": "random_forest",
    "Gradient Boosting": "gradient_boosting",
    "XGBoost": "xgboost",
    "Ensemble: Soft-Vote (Equal)": "ensemble_soft_vote_equal",
    "Ensemble: Soft-Vote (Weighted)": "ensemble_soft_vote_weighted",
    "Ensemble: Soft-Vote (OOF-Weighted)": "ensemble_soft_vote_weighted",
    "Ensemble: Stacking (Time-OOF)": "ensemble_stacking",
    "Baseline: Elo-Only LogReg": "baseline_elo_only",
}


def _latest_val_leaderboard() -> pd.DataFrame:
    if not LEADERBOARD_PATH.exists():
        raise FileNotFoundError(
            f"Missing {LEADERBOARD_PATH} — run scripts/models/baselines/train.py and model scripts first."
        )
    df = pd.read_csv(LEADERBOARD_PATH)
    val = pd.DataFrame(df.loc[df["split"] == "val"]).copy()
    if "feature_set_version" in val.columns and bool((val["feature_set_version"] == FEATURE_SET_VERSION).any()):
        val = pd.DataFrame(val.loc[val["feature_set_version"] == FEATURE_SET_VERSION]).copy()
    val = val.drop_duplicates(subset=["model_name"], keep="last")
    val = val.sort_values(by="log_loss", ascending=True).reset_index(drop=True)
    return val


def plot_model_leaderboard(val_lb: pd.DataFrame, logger) -> Path:
    prior_rows = val_lb.loc[val_lb["model_name"] == "Baseline: Train-Prior", "log_loss"].to_numpy(dtype=float)
    odds_rows = val_lb.loc[val_lb["model_name"] == "Benchmark: Bookmaker Odds", "log_loss"].to_numpy(dtype=float)

    plot_df = pd.DataFrame(val_lb.loc[val_lb["model_name"] != "Baseline: Most-Frequent"]).copy()
    plot_df = plot_df.sort_values(by="log_loss", ascending=False).reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, max(5.8, 0.52 * len(plot_df) + 2.2)), sharey=True)

    is_ml = ~plot_df["model_name"].astype(str).str.startswith(("Baseline:", "Benchmark:"))
    ml_lls = plot_df.loc[is_ml, "log_loss"].to_numpy(dtype=float)
    best_ml_ll = float(ml_lls.min()) if len(ml_lls) > 0 else float("inf")

    ll_vals = plot_df["log_loss"].to_numpy(dtype=float)
    f1_vals = plot_df["macro_f1"].to_numpy(dtype=float)
    names = [str(n) for n in plot_df["model_name"].tolist()]

    colors: list[str] = []
    for name, ll in zip(names, ll_vals):
        if name.startswith("Benchmark:"):
            colors.append(ACCENT_GREEN)
        elif name.startswith("Baseline:"):
            colors.append("#B0BEC5")
        elif abs(ll - best_ml_ll) < 1e-6:
            colors.append(HOME_COLOR)
        else:
            colors.append("#5B9BD5")

    y = np.arange(len(plot_df))
    bars1 = ax1.barh(y, ll_vals, color=colors, height=0.62, edgecolor="white")
    for bar, val in zip(bars1, ll_vals):
        ax1.text(val + 0.006, bar.get_y() + bar.get_height() / 2, f"{val:.4f}",
                 va="center", ha="left", fontsize=9, fontweight="bold", color=CHARCOAL)

    if len(prior_rows) > 0:
        ax1.axvline(float(prior_rows[0]), color=AWAY_COLOR, linestyle="--", linewidth=1.3, label="Train-Prior Floor")
    if len(odds_rows) > 0:
        ax1.axvline(float(odds_rows[0]), color=ACCENT_GREEN, linestyle="--", linewidth=1.3, label="Bookmaker Ceiling")

    min_ll = float(ll_vals.min())
    max_ll = float(ll_vals.max())
    ax1.set_xlim(max(0.85, min_ll - 0.06), max_ll + 0.09)
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=9.8)
    ax1.set_xlabel("Multiclass Log Loss (← Lower is Better)")
    ax1.set_title("Probabilistic Accuracy (Primary Metric)", pad=10)
    ax1.legend(loc="upper right", fontsize=8.5)
    ax1.grid(axis="y", visible=False)

    bars2 = ax2.barh(y, f1_vals, color=colors, height=0.62, edgecolor="white")
    for bar, val in zip(bars2, f1_vals):
        ax2.text(val + 0.008, bar.get_y() + bar.get_height() / 2, f"{val:.3f}",
                 va="center", ha="left", fontsize=9, fontweight="bold", color=CHARCOAL)
    ax2.set_xlim(0, min(1.0, float(f1_vals.max()) + 0.12))
    ax2.set_xlabel("Macro F1 Score (Higher is Better →)")
    ax2.set_title("Balanced Class F1 (H / D / A)", pad=10)
    ax2.grid(axis="y", visible=False)

    add_header_and_footer(
        fig,
        f"Model Leaderboard on Validation Season (2024-25) — {PHASE}",
        "Sorted by Multiclass Log Loss (n = 380) | Deep Blue = best ML model | Green = Bookmaker market reference",
        title_y=0.98, subtitle_y=0.93,
    )
    fig.subplots_adjust(top=0.84, bottom=0.12, left=0.24, right=0.97, wspace=0.12)
    return save_fig(fig, VISUALIZATIONS_DIR / "13_model_leaderboard_val.png", logger)


def plot_confusion_matrices(val_lb: pd.DataFrame, logger) -> Path:
    ml_rows = pd.DataFrame(val_lb.loc[~val_lb["model_name"].astype(str).str.startswith(("Baseline:", "Benchmark:"))])
    top_models: list[tuple[str, str]] = []
    for name in ml_rows["model_name"].astype(str).tolist():
        slug = MODEL_NAME_TO_SLUG.get(name)
        if slug and (MODELS_DIR / f"val_preds_{slug}.csv").exists():
            top_models.append((name, slug))
        if len(top_models) == 3:
            break

    if not top_models:
        raise RuntimeError("No saved val_preds_*.csv files found in models/ to plot confusion matrices.")

    fig, raw_axes = plt.subplots(1, len(top_models), figsize=(4.8 * len(top_models), 4.8))
    axes = list(np.atleast_1d(raw_axes))

    short_labels = ["Away", "Draw", "Home"]
    for idx, (ax, (name, slug)) in enumerate(zip(axes, top_models)):
        pred_df = pd.read_csv(MODELS_DIR / f"val_preds_{slug}.csv")
        y_true = pred_df["target"].to_numpy(dtype=int)
        y_pred = np.argmax(pred_df.loc[:, ["prob_A", "prob_D", "prob_H"]].to_numpy(dtype=float), axis=1)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

        annot = np.empty_like(cm, dtype=object)
        for i in range(3):
            for j in range(3):
                annot[i, j] = f"{cm_norm[i, j] * 100:.1f}%\n({cm[i, j]})"

        sns.heatmap(
            cm_norm, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=1,
            xticklabels=short_labels, yticklabels=short_labels,
            cbar=False, linewidths=0.8, annot_kws={"size": 9.5, "weight": "bold"}, ax=ax,
        )
        ax.set_title(name, fontsize=11, pad=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual" if idx == 0 else "")

    add_header_and_footer(
        fig,
        f"Row-Normalized Confusion Matrices — Top 3 Phase {ACTIVE_PHASE} Models (Validation 2024-25)",
        "Cells show per-class recall (%) and raw match count (n = 380) | Notice Draw recall is the hardest class in football",
        title_y=0.98, subtitle_y=0.915,
    )
    fig.subplots_adjust(top=0.80, bottom=0.14, left=0.07, right=0.97, wspace=0.22)
    return save_fig(fig, VISUALIZATIONS_DIR / "14_confusion_matrices_top_models.png", logger)


def plot_calibration_curves(val_lb: pd.DataFrame, logger) -> Path:
    ml_rows = pd.DataFrame(val_lb.loc[~val_lb["model_name"].astype(str).str.startswith(("Baseline:", "Benchmark:"))])
    curves_to_plot: list[tuple[str, str]] = []
    for name in ml_rows["model_name"].astype(str).tolist():
        slug = MODEL_NAME_TO_SLUG.get(name)
        if slug and (MODELS_DIR / f"val_preds_{slug}.csv").exists():
            curves_to_plot.append((name, slug))
        if len(curves_to_plot) == 3:
            break

    if (MODELS_DIR / "val_preds_benchmark_bookmaker_odds.csv").exists():
        curves_to_plot.append(("Bookmaker Odds", "benchmark_bookmaker_odds"))

    fig, axes = plt.subplots(2, 3, figsize=(14.0, 6.8), gridspec_kw={"height_ratios": [3.2, 1.0]}, sharex=True)
    line_colors = [HOME_COLOR, AWAY_COLOR, ACCENT_AMBER, ACCENT_GREEN]

    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        ax_top = axes[0, cls_idx]
        ax_bot = axes[1, cls_idx]
        ax_top.plot([0, 1], [0, 1], color="#666666", linestyle="--", linewidth=1.1, label="Perfect")

        for (m_name, slug), color in zip(curves_to_plot, line_colors):
            pred_df = pd.read_csv(MODELS_DIR / f"val_preds_{slug}.csv")
            y_true = pred_df["target"].to_numpy(dtype=int)
            probs = pred_df.loc[:, ["prob_A", "prob_D", "prob_H"]].to_numpy(dtype=float)
            ece_info = compute_ece(y_true, probs, n_bins=8)
            cls_info = ece_info["per_class"][cls_name]

            confs = np.array(cls_info["bin_confs"], dtype=float)
            accs = np.array(cls_info["bin_accs"], dtype=float)
            valid = ~np.isnan(confs) & ~np.isnan(accs)
            ax_top.plot(
                confs[valid], accs[valid], marker="o", linewidth=2.0, markersize=5.5,
                color=color, label=f"{m_name} (ECE={cls_info['ece']:.3f})",
            )
            if curves_to_plot and m_name == curves_to_plot[0][0]:
                ax_bot.hist(probs[:, cls_idx], bins=12, range=(0, 1), color=color, alpha=0.55, edgecolor="white")

        ax_top.set_title(f"{cls_name}", fontsize=11.5, pad=8)
        ax_top.set_xlim(0, 1)
        ax_top.set_ylim(0, 1)
        ax_top.set_ylabel("Observed Frequency" if cls_idx == 0 else "")
        ax_top.legend(loc="upper left", fontsize=7.8)

        ax_bot.set_xlabel("Predicted Probability")
        ax_bot.set_ylabel("Count" if cls_idx == 0 else "")

    add_header_and_footer(
        fig,
        "Probability Calibration Reliability Diagrams Across Outcome Classes (Validation 2024-25)",
        "Closer to dashed diagonal = better calibrated probabilities for Monte Carlo simulation | Bottom histograms = top model density",
        title_y=0.98, subtitle_y=0.93,
    )
    fig.subplots_adjust(top=0.85, bottom=0.10, left=0.06, right=0.97, hspace=0.14, wspace=0.18)
    return save_fig(fig, VISUALIZATIONS_DIR / "15_calibration_reliability_curves.png", logger)


def plot_permutation_importance(val_lb: pd.DataFrame, logger) -> Path:
    single_ml = pd.DataFrame(
        val_lb.loc[~val_lb["model_name"].astype(str).str.startswith(("Baseline:", "Benchmark:", "Ensemble:"))]
    )
    winner_name: str | None = None
    winner_path: Path | None = None
    for name in single_ml["model_name"].astype(str).tolist():
        slug = MODEL_NAME_TO_SLUG.get(name)
        if slug:
            cand_path = resolve_model_artifact_path(slug)
            if cand_path is not None and cand_path.exists():
                winner_name, winner_path = name, cand_path
                break

    if winner_path is None or winner_name is None:
        raise RuntimeError("No single ML joblib model found in models/ for permutation importance.")

    art: dict[str, Any] = joblib.load(winner_path)
    pipe: Any = art["pipeline"]
    cols: list[str] = art["features"]
    split = get_phase1_splits(allow_test=False, logger=logger)

    perm: Any = permutation_importance(
        pipe,
        split.X_val.loc[:, cols],
        split.y_val.to_numpy(dtype=int),
        scoring="neg_log_loss",
        n_repeats=20,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    imp_df = pd.DataFrame({
        "feature": cols,
        "mean_imp": np.asarray(perm.importances_mean, dtype=float),
        "std_imp": np.asarray(perm.importances_std, dtype=float),
    }).sort_values(by="mean_imp", ascending=False).head(15).iloc[::-1]

    fig, ax = plt.subplots(figsize=(11.5, 6.4))
    y = np.arange(len(imp_df))
    mean_vals = imp_df["mean_imp"].to_numpy(dtype=float)
    std_vals = imp_df["std_imp"].to_numpy(dtype=float)
    colors = [HOME_COLOR if v > 0 else "#B0BEC5" for v in mean_vals]
    ax.barh(y, mean_vals, xerr=std_vals, color=colors, height=0.62,
            capsize=3, error_kw=dict(ecolor=CHARCOAL, lw=1.1, alpha=0.8))
    ax.axvline(0.0, color=CHARCOAL, linestyle="--", linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(imp_df["feature"].astype(str).tolist(), fontsize=9.5)
    ax.set_xlabel("Increase in Validation Log Loss When Feature Is Shuffled (± 1 SD)")
    ax.grid(axis="y", visible=False)

    add_header_and_footer(
        fig,
        f"Top 15 Predictive Pre-Match Features — {winner_name} (Validation 2024-25)",
        "Permutation importance measured on Validation neg_log_loss (20 repeats) | Positive = feature genuinely lowers log loss",
    )
    fig.subplots_adjust(top=0.83, bottom=0.13, left=0.26, right=0.97)
    return save_fig(fig, VISUALIZATIONS_DIR / "16_permutation_feature_importance.png", logger)


def main() -> None:
    started = time.monotonic()
    apply_pub_style()
    logger = get_file_logger("04_plot_model_comparison", "04_plot_model_comparison")
    print_banner(
        "04_plot_model_comparison — Leaderboards, Confusion Matrices & Calibration",
        [f"[cyan]Reading {LEADERBOARD_PATH} -> Exporting 4 charts at 300 DPI[/cyan]"],
        border_style="bright_blue",
    )

    val_lb = _latest_val_leaderboard()
    jobs = [
        ("Model Leaderboard (Val)", lambda: plot_model_leaderboard(val_lb, logger)),
        ("Confusion Matrices (Top 3)", lambda: plot_confusion_matrices(val_lb, logger)),
        ("Calibration Reliability Curves", lambda: plot_calibration_curves(val_lb, logger)),
        ("Permutation Feature Importance", lambda: plot_permutation_importance(val_lb, logger)),
    ]

    saved: list[tuple[str, str, str]] = []
    with make_progress() as progress:
        task = progress.add_task("[bold blue]Generating Comparison Charts[/bold blue]", total=len(jobs))
        for label, fn in jobs:
            path = fn()
            saved.append((label, path.name, f"{path.stat().st_size / 1024:.1f} KB"))
            progress.advance(task)

    table = make_table(
        f"Model Comparison Charts Exported ({time.monotonic() - started:.2f}s)",
        [("Chart", "left", "bold"), ("File", "left", "blue"), ("Size", "right", "green")],
    )
    for row in saved:
        table.add_row(*row)
    console.print()
    console.print(table)
    console.print(f"[dim]Full log -> {LOGS_DIR / '04_plot_model_comparison.log'}[/dim]\n")


if __name__ == "__main__":
    main()
